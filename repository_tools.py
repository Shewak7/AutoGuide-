"""
tools/repository_tools.py
──────────────────────────
All eight CrewAI tools used by RepositoryAgent and ProposalAgent.

Tool 1 — Repository Registration Tool
    Register a GitHub repo + create push webhook.

Tool 2 — Webhook Commit Processor Tool
    Receive a push payload, analyze each commit, persist to disk.

Tool 3 — Commit Evolution Analyzer Tool
    Generate a full evolution report (bulk vs gradual, event distribution,
    per-file change analysis, storage efficiency).

Tool 4 — File Reconstruction Tool
    Reconstruct full file content at any commit SHA following the
    incremental parent chain. Supports content and comparison modes.

Tool 5 — Code Structure & Dependency Graph Tool
    Walk every code file in the repo, extract all functions and
    cross-file call relationships (tree-sitter → Python AST → regex),
    build the ACTUAL dependency graph, validate detected modules
    against expected_modules, score coverage vs architecture_graph.
    Writes → SharedMemory.repository_modules, SharedMemory.dependency_graph

    FIX (Windows): shutil.rmtree now uses an onerror handler that
    chmod's read-only .git files before deleting them, fixing the
    [WinError 5] Access is denied error that occurred because git
    marks pack files as read-only on Windows.

    Module Mapping Strategy (Hybrid 4-signal + LLM):
    ─────────────────────────────────────────────────
    Pass 3 of _walk_repo uses a two-stage approach:
      Stage A — 4-signal static scorer runs for every file:
                  Signal 1: filename/folder match   (max 100)
                  Signal 2: function names match    (max  80)
                  Signal 3: route paths match       (max  60)
                  Signal 4: import keywords match   (max  40)
      Stage B — Any file whose best score < AMBIGUITY_THRESHOLD (80)
                OR whose top-2 scores are within 15 points of each other
                is marked "ambiguous" and batched into a single async
                Groq/LLaMA call. The LLM receives file path, function
                names, imports, and routes and returns the best module
                label. If the LLM call fails or times out, Stage A
                result is used as fallback — no silent breakage.

Tool 6 — Module Evaluation Tool
    Take the per-file function data produced by Tool 5, compute
    per-module AST metrics (cyclomatic complexity, LOC, function count,
    imports) and classify each module as fully_implemented /
    partially_implemented / stub_or_empty.
    Writes → SharedMemory.ast_features  (exact shape ProgressAgent expects)

Tool 7 — Proposal Extraction Tool
    Reads PDF / DOCX / PPTX proposal documents and returns a
    structured JSON with:
      - project_title
      - objectives      (list of strings)
      - modules         (list of raw module names / descriptions)
      - methodology     (free text)
      - technology_stack (list)
      - raw_text        (full cleaned text, ≤ 6 000 chars)
      - sections        (dict: heading → paragraph text)

Tool 8 — Architecture Graph Builder Tool
    Takes the structured proposal JSON produced by Tool 7 and
    calls the Groq LLM to:
      1. Identify canonical module labels  (e.g. auth_module)
      2. Identify directed dependency edges between modules
    Returns:
      - expected_modules  (list[str])
      - architecture_graph (dict: module → [module, …])
      - module_descriptions (dict: module → one-sentence description)
"""

import ast as _ast
import asyncio
import base64
import difflib
import hashlib
import hmac
import json
import os
import re as _re
import requests
import shutil as _shutil
import stat as _stat
import subprocess as _subprocess
from collections import defaultdict as _defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from crewai.tools import tool


# ═══════════════════════════════════════════════════════════════
#  WINDOWS-SAFE RMTREE
# ═══════════════════════════════════════════════════════════════

def _force_rmtree(path: str):
    """
    Remove a directory tree safely on Windows AND Linux/macOS.

    Git marks .git/objects/pack/*.idx and *.pack files as read-only
    on Windows. Plain shutil.rmtree() raises [WinError 5] Access is
    denied on those files. The onerror handler below chmod's each
    offending path to writable before retrying — so rmtree always
    succeeds regardless of OS.
    """
    def _handle_readonly(func, fpath, exc_info):
        try:
            os.chmod(fpath, _stat.S_IWRITE)
            func(fpath)
        except Exception:
            pass  # give up on this individual file; never crash

    if os.path.exists(path):
        _shutil.rmtree(path, onerror=_handle_readonly)


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

# Files whose best 4-signal score is below this, OR whose top-2 scores
# are within AMBIGUITY_GAP of each other, get sent to the LLM.
AMBIGUITY_THRESHOLD = 80
AMBIGUITY_GAP       = 15

# Groq model used for LLM-based module mapping (same as the agent)
GROQ_MODEL   = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Max files per LLM batch call (to stay within token limits)
LLM_BATCH_SIZE = 20

# LLM call timeout in seconds
LLM_TIMEOUT = 30


# ═══════════════════════════════════════════════════════════════
#  STORAGE HELPERS  (shared by Tools 1-4)
# ═══════════════════════════════════════════════════════════════

DATA_DIR   = Path("commit_history")
REPOS_FILE = DATA_DIR / "repositories.json"


def _parse(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"Tool received invalid JSON: {e}") from e
    raise ValueError(f"Unexpected input type: {type(raw)}")


def _parse_json_safe(raw: str) -> Optional[dict]:
    """Strip markdown fences and parse JSON; fallback to regex extraction."""
    try:
        clean = _re.sub(r"```(?:json)?|```", "", raw).strip()
        return json.loads(clean)
    except Exception:
        match = _re.search(r"\{[\s\S]*\}", raw)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return None


def _init_storage():
    DATA_DIR.mkdir(exist_ok=True)
    if not REPOS_FILE.exists():
        REPOS_FILE.write_text("{}")


def _load_repos() -> dict:
    _init_storage()
    return json.loads(REPOS_FILE.read_text())


def _save_repos(repos: dict):
    REPOS_FILE.write_text(json.dumps(repos, indent=2))


def _get_repo_dir(owner: str, repo_name: str) -> Path:
    repo_dir = DATA_DIR / f"{owner}_{repo_name}"
    repo_dir.mkdir(exist_ok=True)
    return repo_dir


def _save_commit_history(owner: str, repo_name: str, commit_data: dict):
    repo_dir = _get_repo_dir(owner, repo_name)
    sha = commit_data["commit_sha"]
    (repo_dir / f"{sha}.json").write_text(json.dumps(commit_data, indent=2))


def _load_commit_by_sha(owner: str, repo_name: str, sha: str) -> Optional[dict]:
    repo_dir    = _get_repo_dir(owner, repo_name)
    commit_file = repo_dir / f"{sha}.json"
    return json.loads(commit_file.read_text()) if commit_file.exists() else None


def _load_commit_history(owner: str, repo_name: str) -> List[dict]:
    repo_dir = _get_repo_dir(owner, repo_name)
    commits  = []
    for f in sorted(repo_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        commits.append(json.loads(f.read_text()))
    return commits


def _verify_signature(raw_body: bytes, signature: str, secret: str) -> bool:
    mac = hmac.new(secret.encode(), msg=raw_body, digestmod=hashlib.sha256)
    return hmac.compare_digest("sha256=" + mac.hexdigest(), signature)


# ═══════════════════════════════════════════════════════════════
#  GROQ LLM CALLER  (single shared implementation for all tools)
# ═══════════════════════════════════════════════════════════════

def _call_groq_llm(prompt: str, max_tokens: int = 1500) -> Optional[str]:
    """
    Call the Groq LLaMA API and return the raw response string.
    Returns None on any failure (missing key, timeout, non-200 status).
    Used by Tools 5, 6, 7, and 8.
    """
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return None
    try:
        resp = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model":       GROQ_MODEL,
                "messages":    [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens":  max_tokens,
            },
            timeout=LLM_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  [Groq LLM] Error: {e}")
    return None


# ═══════════════════════════════════════════════════════════════
#  GITHUB MONITOR  (used by Tools 1 & 2)
# ═══════════════════════════════════════════════════════════════

class _GitHubMonitor:
    def __init__(self):
        self.token   = os.getenv("GITHUB_TOKEN")
        self.headers = {"Authorization": f"token {self.token}"} if self.token else {}

    def get_commit_details(self, owner: str, repo: str, sha: str) -> dict:
        url = f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}"
        r   = requests.get(url, headers=self.headers, timeout=15)
        return r.json() if r.status_code == 200 else {}

    def get_file_content(self, owner: str, repo: str, path: str, ref: str) -> str:
        url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={ref}"
        r   = requests.get(url, headers=self.headers, timeout=15)
        if r.status_code == 200:
            try:
                return base64.b64decode(r.json().get("content", "")).decode("utf-8", errors="ignore")
            except Exception:
                return ""
        return ""

    def create_webhook(self, owner: str, repo: str, webhook_url: str):
        url     = f"https://api.github.com/repos/{owner}/{repo}/hooks"
        payload = {
            "name":   "web",
            "active": True,
            "events": ["push"],
            "config": {
                "url":          webhook_url,
                "content_type": "json",
                "secret":       os.getenv("WEBHOOK_SECRET"),
            },
        }
        requests.post(url, json=payload, headers=self.headers)

    def analyze_commit(self, owner: str, repo: str, sha: str, previous_commit_data: dict = None):
        commit = self.get_commit_details(owner, repo, sha)
        if not commit:
            return {}, [], None

        files      = commit.get("files", [])
        stats      = commit.get("stats", {})
        message    = commit.get("commit", {}).get("message", "")
        parent_sha = (commit.get("parents") or [{}])[0].get("sha")

        file_diffs = []
        for f in files:
            path      = f["filename"]
            status    = f["status"]
            patch     = f.get("patch", "")
            additions = f.get("additions", 0)
            deletions = f.get("deletions", 0)

            file_diff = {
                "filename":  path,
                "status":    status,
                "additions": additions,
                "deletions": deletions,
                "changes":   f.get("changes", 0),
                "patch":     patch,
            }

            needs_full = len(patch) > 800
            has_prev   = any(
                pf["filename"] == path and pf.get("after_code")
                for pf in (previous_commit_data or {}).get("files", [])
            )

            if status == "added":
                file_diff["after_code"]    = self.get_file_content(owner, repo, path, sha) if needs_full else None
                file_diff["before_code"]   = None
                file_diff["storage_type"]  = "full_new" if needs_full else "patch_new"

            elif status == "removed":
                file_diff["before_code"]   = None
                file_diff["after_code"]    = None
                file_diff["storage_type"]  = "deleted"

            elif status == "modified":
                if needs_full:
                    if has_prev:
                        file_diff["after_code"]       = self.get_file_content(owner, repo, path, sha)
                        file_diff["before_code"]      = None
                        file_diff["before_reference"] = parent_sha
                        file_diff["storage_type"]     = "incremental_update"
                    else:
                        file_diff["before_code"]  = self.get_file_content(owner, repo, path, parent_sha) if parent_sha else None
                        file_diff["after_code"]   = self.get_file_content(owner, repo, path, sha)
                        file_diff["storage_type"] = "full_initial"
                else:
                    file_diff["before_code"]  = None
                    file_diff["after_code"]   = None
                    file_diff["storage_type"] = "patch_only"

            elif status == "renamed":
                file_diff["after_code"]   = self.get_file_content(owner, repo, path, sha) if needs_full else None
                file_diff["before_code"]  = None
                file_diff["storage_type"] = "renamed_with_changes" if needs_full else "renamed_simple"

            file_diffs.append(file_diff)

        file_analysis            = self._analyze_files(files)
        event_type, description  = self._classify_work(
            file_analysis, len(files),
            stats.get("additions", 0), stats.get("deletions", 0), message,
        )

        event = {
            "type":            event_type,
            "description":     description,
            "files_changed":   len(files),
            "total_additions": stats.get("additions", 0),
            "total_deletions": stats.get("deletions", 0),
        }
        return event, file_diffs, parent_sha

    def _analyze_files(self, files: List[dict]) -> dict:
        dep_files = [
            "package.json", "requirements.txt", "pom.xml", "build.gradle",
            "Gemfile", "Cargo.toml", "go.mod", "composer.json",
            "package-lock.json", "yarn.lock",
        ]
        cfg_files = [
            ".env", "config.json", "config.yaml", "settings.py",
            "webpack.config.js", "tsconfig.json", ".gitignore",
        ]
        a = {
            "new_files": 0, "deleted_files": 0, "modified_files": 0,
            "extensions": {}, "directories": set(),
            "has_dependencies": False, "has_config": False,
            "has_docs": False, "has_tests": False, "large_changes": 0,
        }
        for f in files:
            fn = f["filename"]
            st = f["status"]
            if   st == "added":   a["new_files"]     += 1
            elif st == "removed": a["deleted_files"]  += 1
            else:                 a["modified_files"] += 1
            if "." in fn:
                ext = fn.split(".")[-1]
                a["extensions"][ext] = a["extensions"].get(ext, 0) + 1
            if "/" in fn:
                a["directories"].add(fn.split("/")[0])
            if any(d in fn.lower() for d in dep_files): a["has_dependencies"] = True
            if any(c in fn.lower() for c in cfg_files): a["has_config"]       = True
            if "readme" in fn.lower() or fn.endswith(".md"): a["has_docs"]    = True
            if "test" in fn.lower() or "spec" in fn.lower(): a["has_tests"]   = True
            if f.get("changes", 0) > 100: a["large_changes"] += 1
        return a

    def _classify_work(self, a: dict, files_changed: int, additions: int, deletions: int, message: str):
        if a["has_dependencies"]:
            return ("dependency_update", f"Dependency update ({files_changed} files)")
        if len(a["directories"]) > 1 and a["new_files"] > 3:
            return ("new_module", f"New module added ({a['new_files']} new files)")
        if a["has_config"] and files_changed <= 3:
            return ("config_change", "Configuration update")
        if a["has_docs"] and files_changed <= 2:
            return ("documentation", "Documentation update")
        if a["has_tests"]:
            return ("testing", f"Test files updated ({files_changed} files)")
        if deletions > additions and deletions > 200:
            return ("refactor", f"Code refactoring ({deletions} lines removed)")
        if additions > 300:
            return ("major_feature", f"Major feature update (+{additions} lines)")
        if a["new_files"] > 0:
            return ("files_added", f"{a['new_files']} new files added")
        if a["deleted_files"] > 0:
            return ("cleanup", f"{a['deleted_files']} files removed")
        msg = message.lower()
        if any(k in msg for k in ["fix", "bug", "patch"]):
            return ("bug_fix", f"Bug fix ({files_changed} files)")
        if any(k in msg for k in ["feat", "feature", "add"]):
            return ("feature", f"Feature implementation ({files_changed} files)")
        if files_changed <= 2 and additions < 50:
            return ("minor_update", f"Minor update ({files_changed} files)")
        return ("major_update", f"Major update ({files_changed} files)")


# ═══════════════════════════════════════════════════════════════
#  COMMIT EVOLUTION ANALYZER  (Tool 3)
# ═══════════════════════════════════════════════════════════════

class _CommitEvolutionAnalyzer:
    def load_repo_commits(self, owner: str, repo_name: str) -> List[dict]:
        repo_dir = DATA_DIR / f"{owner}_{repo_name}"
        if not repo_dir.exists():
            return []
        commits = [json.loads(f.read_text()) for f in repo_dir.glob("*.json")]
        commits.sort(key=lambda x: x["timestamp"])
        return commits

    def analyze_code_similarity(self, file_diff: dict) -> dict:
        status      = file_diff["status"]
        before_code = file_diff.get("before_code")
        after_code  = file_diff.get("after_code")
        patch       = file_diff.get("patch", "")

        if status == "added":
            return {"type": "new_file",     "similarity": 0.0, "has_full_code": after_code is not None}
        if status == "removed":
            return {"type": "deleted_file", "similarity": 0.0, "has_full_code": False}

        if before_code and after_code:
            sim  = difflib.SequenceMatcher(None, before_code, after_code).ratio()
            lsim = difflib.SequenceMatcher(None, "".join(before_code.split()), "".join(after_code.split())).ratio()
            if sim  > 0.95: return {"type": "minor_changes",   "similarity": sim, "has_full_code": True}
            if lsim > 0.95: return {"type": "formatting_only", "similarity": sim, "logic_similarity": lsim, "has_full_code": True}
            if lsim > 0.80: return {"type": "refactoring",     "similarity": sim, "logic_similarity": lsim, "has_full_code": True}
            return                  {"type": "major_rewrite",   "similarity": sim, "logic_similarity": lsim, "has_full_code": True}

        additions = file_diff.get("additions", 0)
        deletions = file_diff.get("deletions", 0)
        ps        = len(patch)
        if ps < 200:                return {"type": "small_change", "patch_size": ps,  "has_full_code": False}
        if additions > deletions*2: return {"type": "expansion",    "additions": additions, "deletions": deletions, "has_full_code": False}
        if deletions > additions*2: return {"type": "reduction",    "additions": additions, "deletions": deletions, "has_full_code": False}
        return                              {"type": "modification", "patch_size": ps,  "has_full_code": False}

    def detect_development_pattern(self, commits: List[dict]) -> dict:
        if not commits:
            return {"pattern": "no_commits"}
        total = sum(c["event"]["files_changed"] for c in commits)
        avg   = total / len(commits)
        first = commits[0]["event"]["files_changed"]
        ratio = first / total if total > 0 else 0
        if ratio > 0.7:
            return {"pattern": "bulk_upload",        "first_commit_percentage": f"{ratio*100:.1f}%", "total_commits": len(commits)}
        if avg < 5:
            return {"pattern": "gradual_development","avg_files_per_commit": f"{avg:.1f}",           "total_commits": len(commits)}
        return     {"pattern": "mixed_development",  "avg_files_per_commit": f"{avg:.1f}",           "total_commits": len(commits)}

    def generate_report(self, owner: str, repo_name: str) -> dict:
        commits = self.load_repo_commits(owner, repo_name)
        if not commits:
            return {"error": "No commits found"}

        dev_pattern = self.detect_development_pattern(commits)
        all_files   = {fd["filename"] for c in commits for fd in c.get("files", [])}
        event_types: dict = {}
        for c in commits:
            et = c["event"]["type"]
            event_types[et] = event_types.get(et, 0) + 1

        total_fa = files_fc = 0
        for c in commits:
            for fd in c.get("files", []):
                total_fa += 1
                if fd.get("before_code") or fd.get("after_code"):
                    files_fc += 1

        efficiency = f"{((total_fa - files_fc)/total_fa*100):.1f}%" if total_fa else "0%"

        return {
            "repository":          f"{owner}/{repo_name}",
            "total_commits":       len(commits),
            "development_pattern": dev_pattern,
            "event_distribution":  event_types,
            "total_files_touched": len(all_files),
            "storage_efficiency":  {
                "total_file_changes":    total_fa,
                "full_code_stored":      files_fc,
                "patch_only":            total_fa - files_fc,
                "efficiency_percentage": efficiency,
            },
            "timeline": [
                {
                    "sha":         c["commit_sha"][:7],
                    "parent_sha":  c["parent_sha"][:7] if c.get("parent_sha") else None,
                    "timestamp":   c["timestamp"],
                    "type":        c["event"]["type"],
                    "description": c["event"]["description"],
                }
                for c in commits
            ],
        }


# ═══════════════════════════════════════════════════════════════
#  INCREMENTAL FILE RECONSTRUCTOR  (Tool 4)
# ═══════════════════════════════════════════════════════════════

class _IncrementalFileReconstructor:
    def get_file_at_commit(self, owner: str, repo_name: str, commit_sha: str, filename: str) -> Optional[str]:
        commit = _load_commit_by_sha(owner, repo_name, commit_sha)
        if not commit:
            return None
        for fd in commit.get("files", []):
            if fd["filename"] == filename:
                if fd.get("after_code"):
                    return fd["after_code"]
                st = fd.get("storage_type", "")
                if st == "incremental_update" and fd.get("before_reference"):
                    parent = self.get_file_at_commit(owner, repo_name, fd["before_reference"], filename)
                    return parent
                if fd.get("patch"):
                    if st == "patch_new":
                        return "\n".join(
                            line[1:] for line in fd["patch"].split("\n")
                            if line.startswith("+") and not line.startswith("+++")
                        )
                    if st == "patch_only":
                        parent_sha = commit.get("parent_sha")
                        if parent_sha:
                            return self.get_file_at_commit(owner, repo_name, parent_sha, filename)
                return None
        parent_sha = commit.get("parent_sha")
        if parent_sha:
            return self.get_file_at_commit(owner, repo_name, parent_sha, filename)
        return None

    def get_file_comparison(self, owner: str, repo_name: str, commit_sha: str, filename: str) -> dict:
        commit = _load_commit_by_sha(owner, repo_name, commit_sha)
        if not commit:
            return {"error": "Commit not found"}
        after  = self.get_file_at_commit(owner, repo_name, commit_sha, filename)
        parent = commit.get("parent_sha")
        before = self.get_file_at_commit(owner, repo_name, parent, filename) if parent else None
        status = (
            "added"    if before is None and after is not None else
            "removed"  if before is not None and after is None else
            "modified" if before and after else "unknown"
        )
        return {"filename": filename, "commit_sha": commit_sha, "parent_sha": parent,
                "before": before, "after": after, "status": status}


# ═══════════════════════════════════════════════════════════════
#  CODE ANALYSIS HELPERS  (Tools 5 & 6)
# ═══════════════════════════════════════════════════════════════

_CODE_EXT_TO_LANG = {
    "py":  "python", "js":  "javascript", "jsx": "javascript",
    "ts":  "javascript", "tsx": "javascript", "mjs": "javascript", "cjs": "javascript",
    "java": "java", "kt": "java", "kts": "java",
    "c": "c", "h": "cpp", "hpp": "cpp", "cpp": "cpp", "cc": "cpp", "cxx": "cpp",
    "go": "go",
}

_SKIP_DIRS = {
    ".git", "node_modules", "venv", "__pycache__", ".vscode", "build", "dist",
    ".idea", ".eggs", ".pytest_cache", "target", "out", "bin", "obj", ".next",
    ".mypy_cache", ".ruff_cache", ".gradle",
}

_CALL_IGNORE = frozenset([
    "if", "for", "while", "switch", "return", "catch", "sizeof",
    "new", "with", "class", "lambda", "yield", "async",
])

# Decision-point keywords for cyclomatic complexity
_CC_KEYWORDS = _re.compile(
    r'\b(if|elif|else|for|while|except|with|and|or|case)\b', _re.MULTILINE
)


# ═══════════════════════════════════════════════════════════════
#  MODULE KEYWORD DICTIONARY
# ═══════════════════════════════════════════════════════════════

_MODULE_KEYWORDS: Dict[str, Dict[str, List[str]]] = {
    "auth": {
        "func":   ["login","logout","authenticate","authorize","register","signup",
                   "signin","verify","token","refresh","password","credential",
                   "session","permission","role","hash_password","check_password"],
        "route":  ["/auth","/login","/logout","/register","/signup","/token",
                   "/verify","/refresh","/signin"],
        "import": ["jwt","bcrypt","flask_login","passport","oauth","authlib",
                   "cryptography","werkzeug.security","flask_jwt","jsonwebtoken",
                   "argon2","itsdangerous"],
    },
    "task": {
        "func":   ["create_task","get_task","update_task","delete_task","list_task",
                   "assign","complete","todo","task","ticket","issue","work_item",
                   "get_tasks","add_task"],
        "route":  ["/task","/tasks","/todo","/ticket","/issue"],
        "import": ["task","todo","ticket"],
    },
    "notification": {
        "func":   ["notify","send_notification","push","alert","email","sms",
                   "message","subscribe","unsubscribe","broadcast","notification",
                   "send_email","send_sms","send_push"],
        "route":  ["/notify","/notification","/alert","/push","/subscribe"],
        "import": ["smtplib","sendgrid","twilio","firebase","celery","redis",
                   "pusher","flask_mail","nodemailer","socket"],
    },
    "database": {
        "func":   ["connect","disconnect","query","execute","migrate","seed",
                   "schema","model","table","column","index","transaction",
                   "commit","rollback","init_db","get_db","create_tables"],
        "route":  [],
        "import": ["sqlalchemy","pymongo","psycopg2","mysql","sqlite3","mongoose",
                   "sequelize","alembic","peewee","tortoise","django.db",
                   "flask_sqlalchemy","motor"],
    },
    "api": {
        "func":   ["route","endpoint","handler","controller","middleware","request",
                   "response","api","rest","graphql","serialize","deserialize",
                   "create_app","register_blueprint"],
        "route":  ["/api","/v1","/v2","/graphql"],
        "import": ["flask","fastapi","django","express","gin","fiber","spring",
                   "hapi","restify","koa","tornado","aiohttp","blueprint"],
    },
    "frontend": {
        "func":   ["render","component","view","page","template","state","props",
                   "hook","effect","dispatch","reducer","selector","mount",
                   "unmount","use_state","use_effect","handle_submit"],
        "route":  [],
        "import": ["react","vue","angular","svelte","next","nuxt","redux","mobx",
                   "styled","tailwind","chakra","material"],
    },
    "websocket": {
        "func":   ["connect","disconnect","emit","on","broadcast","socket","ws",
                   "channel","room","join","leave","websocket","realtime",
                   "handle_connect","handle_disconnect","handle_message"],
        "route":  ["/ws","/socket","/realtime"],
        "import": ["socketio","websocket","ws","socket.io","flask_socketio",
                   "channels","asyncio","tornado.websocket"],
    },
    "user": {
        "func":   ["get_user","create_user","update_user","delete_user","profile",
                   "account","user","member","avatar","settings","preference",
                   "get_profile","update_profile"],
        "route":  ["/user","/users","/profile","/account","/member"],
        "import": ["user","profile","account"],
    },
    "payment": {
        "func":   ["charge","pay","refund","invoice","billing","subscription",
                   "checkout","payment","order","cart","price","discount",
                   "process_payment","create_order"],
        "route":  ["/pay","/payment","/charge","/invoice","/billing","/checkout"],
        "import": ["stripe","paypal","braintree","razorpay","square","paddle"],
    },
    "attendance": {
        "func":   ["mark_attendance","get_attendance","check_in","check_out",
                   "attendance","present","absent","leave","record",
                   "calculate_percentage","get_leave","apply_leave"],
        "route":  ["/attendance","/checkin","/checkout","/leave"],
        "import": ["attendance","leave"],
    },
    "report": {
        "func":   ["generate_report","export","download","pdf","csv","chart",
                   "analytics","statistics","summary","report","dashboard",
                   "get_report","create_report"],
        "route":  ["/report","/export","/analytics","/dashboard"],
        "import": ["reportlab","weasyprint","pandas","matplotlib","plotly","openpyxl"],
    },
    "file": {
        "func":   ["upload","download","read_file","write_file","delete_file",
                   "storage","bucket","object","media","attachment","compress",
                   "save_file","get_file"],
        "route":  ["/upload","/download","/media","/file","/attachment"],
        "import": ["boto3","s3","gcs","azure.storage","multer","cloudinary",
                   "werkzeug.utils","fastapi"],
    },
    "search": {
        "func":   ["search","query","filter","index","full_text","fuzzy","rank",
                   "score","find","lookup","do_search","get_results"],
        "route":  ["/search","/find","/query"],
        "import": ["elasticsearch","whoosh","solr","meilisearch","algolia"],
    },
    "cache": {
        "func":   ["cache","get_cache","set_cache","invalidate","ttl","expire",
                   "memoize","redis","memcache","clear_cache"],
        "route":  [],
        "import": ["redis","memcache","cachetools","flask_caching","django_cache"],
    },
    "test": {
        "func":   ["test","assert","mock","fixture","setUp","tearDown",
                   "describe","it","expect","should","spec","test_"],
        "route":  [],
        "import": ["pytest","unittest","jest","mocha","chai","jasmine","sinon"],
    },
}


# ═══════════════════════════════════════════════════════════════
#  ROUTE DETECTION
# ═══════════════════════════════════════════════════════════════

def _detect_routes(code: str, language: str) -> List[str]:
    routes: List[str] = []
    if language == "python":
        for m in _re.finditer(
            r'@\s*\w+\.(?:route|get|post|put|delete|patch)\(\s*["\']([^"\']+)["\']', code
        ):
            routes.append(m.group(1))
        for m in _re.finditer(r'\bpath\(\s*["\']([^"\']+)["\']', code):
            routes.append(m.group(1))
    elif language == "javascript":
        for m in _re.finditer(
            r'\b(?:router|app)\.(?:get|post|put|delete|patch)\(\s*["\']([^"\']+)["\']',
            code, _re.IGNORECASE
        ):
            routes.append(m.group(1))
    elif language == "java":
        for m in _re.finditer(
            r'@(?:Get|Post|Put|Delete|Patch|Request)Mapping\(\s*["\']([^"\']+)["\']', code
        ):
            routes.append(m.group(1))
    return routes


# ═══════════════════════════════════════════════════════════════
#  HYBRID MODULE MAPPER — Stage A: 4-signal static scorer
# ═══════════════════════════════════════════════════════════════

def _normalise(name: str) -> str:
    name = os.path.splitext(os.path.basename(name))[0]
    return _re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _score_file_against_module(
    file_rel:  str,
    functions: List[dict],
    routes:    List[str],
    imports:   dict,
    em:        str,
) -> int:
    """
    4-signal static scorer.

    Signal 1 — Filename / folder name match   (max 100)
    Signal 2 — Function names match           (max  80, +8 per match)
    Signal 3 — Route paths match              (max  60, +20 per match)
    Signal 4 — Import keywords match          (max  40, +10 per match)
    """
    score   = 0
    em_norm = _normalise(em)
    em_core = _re.sub(r"_(module|handler|agent|service|controller|manager)$", "", em_norm)
    stem    = _normalise(file_rel)
    parts   = [_normalise(p) for p in file_rel.replace("\\", "/").split("/")]

    # Signal 1 — filename / folder
    if stem in (em_norm, em_core):
        score += 100
    elif em_core and em_core in stem:
        score += 80
    elif any(em_core and em_core in p for p in parts):
        score += 60
    elif any(em_core and em_core in p for p in parts[:-1]):
        score += 40

    # Find matching domain
    domain_kws: Optional[dict] = None
    for domain_key, kws in _MODULE_KEYWORDS.items():
        if domain_key in em_core or em_core in domain_key:
            domain_kws = kws
            break

    if domain_kws is None:
        return score

    # Signal 2 — function names
    func_names = [f["name"].lower() for f in functions]
    score += min(sum(8 for fn in func_names if any(kw in fn for kw in domain_kws["func"])), 80)

    # Signal 3 — route paths
    score += min(sum(20 for r in routes if any(kw in r.lower() for kw in domain_kws["route"])), 60)

    # Signal 4 — imports
    import_vals = " ".join(imports.values()).lower()
    score += min(sum(10 for kw in domain_kws["import"] if kw.lower() in import_vals), 40)

    return score


def _stage_a_scores(
    file_rel:         str,
    functions:        List[dict],
    routes:           List[str],
    imports:          dict,
    expected_modules: List[str],
) -> List[Tuple[str, int]]:
    """Return sorted list of (module_label, score) for all expected modules."""
    scores = [
        (em, _score_file_against_module(file_rel, functions, routes, imports, em))
        for em in expected_modules
    ]
    return sorted(scores, key=lambda x: x[1], reverse=True)


def _is_ambiguous(scores: List[Tuple[str, int]]) -> bool:
    """
    A file is ambiguous if:
      - Its best score is below AMBIGUITY_THRESHOLD, OR
      - The top-2 scores are within AMBIGUITY_GAP of each other.
    """
    if not scores:
        return True
    best = scores[0][1]
    if best < AMBIGUITY_THRESHOLD:
        return True
    if len(scores) >= 2 and (best - scores[1][1]) < AMBIGUITY_GAP:
        return True
    return False


# ═══════════════════════════════════════════════════════════════
#  HYBRID MODULE MAPPER — Stage B: LLM batch resolver
# ═══════════════════════════════════════════════════════════════

def _build_llm_prompt(batch: List[dict], expected_modules: List[str]) -> str:
    modules_str = json.dumps(expected_modules)
    items_str   = ""
    for item in batch:
        candidates_str = ", ".join(
            f"{m}(score={s})" for m, s in item["candidates"]
        )
        items_str += (
            f'\n---\n'
            f'IDX: {item["idx"]}\n'
            f'FILE: {item["file_rel"]}\n'
            f'FUNCTIONS: {", ".join(item["functions"][:15]) or "none"}\n'
            f'IMPORTS: {", ".join(item["imports"][:15]) or "none"}\n'
            f'ROUTES: {", ".join(item["routes"][:10]) or "none"}\n'
            f'STAGE_A_CANDIDATES: {candidates_str}\n'
        )

    return (
        f"You are a software architecture classifier. Given a list of source files "
        f"with their function names, import statements, and route paths, assign each "
        f"file to the single best-matching module from this list:\n"
        f"{modules_str}\n\n"
        f"Rules:\n"
        f"- Consider what the file DOES (functions + routes + imports), not just its name.\n"
        f"- A file named login.py with jwt imports and authenticate() should map to auth_module.\n"
        f"- A file named checkin.py with mark_attendance() should map to attendance_module.\n"
        f"- Use Stage A candidates as hints, but override them if semantics clearly point elsewhere.\n"
        f"- If none fit well, pick the closest one anyway.\n\n"
        f"Files to classify:{items_str}\n\n"
        f"Respond ONLY with a JSON object mapping each IDX (as string key) to the chosen module label.\n"
        f'Example: {{"0": "auth_module", "1": "task_module"}}\n'
        f"No explanation, no markdown, only the JSON object."
    )


def _llm_batch_resolve(
    ambiguous_entries: List[dict],
    expected_modules:  List[str],
) -> Dict[int, str]:
    results: Dict[int, str] = {}

    for batch_start in range(0, len(ambiguous_entries), LLM_BATCH_SIZE):
        batch  = ambiguous_entries[batch_start: batch_start + LLM_BATCH_SIZE]
        prompt = _build_llm_prompt(batch, expected_modules)

        raw = _call_groq_llm(prompt, max_tokens=512)
        if raw is None:
            for item in batch:
                results[item["idx"]] = item["fallback"]
            continue

        parsed = _parse_json_safe(raw)
        if parsed:
            for item in batch:
                key   = str(item["idx"])
                label = parsed.get(key, item["fallback"])
                if label not in expected_modules:
                    label = item["fallback"]
                results[item["idx"]] = label
        else:
            for item in batch:
                results[item["idx"]] = item["fallback"]

    return results


# ═══════════════════════════════════════════════════════════════
#  HYBRID MODULE MAPPER — Public entry point
# ═══════════════════════════════════════════════════════════════

def _map_files_to_modules(
    entries:          List[dict],
    expected_modules: List[str],
) -> None:
    if not expected_modules:
        for entry in entries:
            entry["module"] = _normalise(entry["file"])
        return

    # ── Stage A ──────────────────────────────────────────────
    stage_a_results: List[List[Tuple[str, int]]] = []
    ambiguous_entries: List[dict]                 = []

    for idx, entry in enumerate(entries):
        scores = _stage_a_scores(
            entry["file"],
            entry["functions"],
            entry["routes"],
            entry["imports"],
            expected_modules,
        )
        stage_a_results.append(scores)

        best_label = scores[0][0] if scores else _normalise(entry["file"])
        entry["module"] = best_label

        if _is_ambiguous(scores):
            ambiguous_entries.append({
                "idx":      idx,
                "file_rel": entry["file"],
                "functions":[f["name"] for f in entry["functions"]],
                "imports":  list(entry["imports"].values()),
                "routes":   entry["routes"],
                "candidates": scores[:3],
                "fallback": best_label,
            })

    if not ambiguous_entries:
        return

    # ── Stage B — async with fallback ───────────────────────
    llm_results: Dict[int, str] = {}
    completed    = [False]
    exception    = [None]

    def _run_llm():
        try:
            r = _llm_batch_resolve(ambiguous_entries, expected_modules)
            llm_results.update(r)
            completed[0] = True
        except Exception as exc:
            exception[0] = exc

    thread = __import__("threading").Thread(target=_run_llm, daemon=True)
    thread.start()
    thread.join(timeout=LLM_TIMEOUT + 5)

    if completed[0]:
        for idx, label in llm_results.items():
            entries[idx]["module"] = label


# ═══════════════════════════════════════════════════════════════
#  IMPORT INDEXERS
# ═══════════════════════════════════════════════════════════════

def _get_lang(filename: str) -> Optional[str]:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return _CODE_EXT_TO_LANG.get(ext)


def _fread(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


def _relpath(root: str, path: str) -> str:
    try:
        return os.path.relpath(path, root).replace("\\", "/")
    except Exception:
        return path.replace("\\", "/")


def _index_python_imports(file_path: str, repo_root: str) -> dict:
    code = _fread(file_path)
    if not code:
        return {}
    try:
        tree = _ast.parse(code)
    except Exception:
        return {}
    rp = _relpath(repo_root, file_path)
    if rp.endswith(".py"):
        rp = rp[:-3]
    module_name = ".".join(p for p in rp.split("/") if p).replace(".__init__", "")
    local: dict = {}
    for node in _ast.iter_child_nodes(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                local[alias.asname or alias.name] = alias.name
        elif isinstance(node, _ast.ImportFrom):
            mod  = node.module or ""
            dots = node.level or 0
            if dots:
                parent = module_name.split(".")[:-1]
                while dots > 0 and parent:
                    parent = parent[:-1]; dots -= 1
                base = ".".join(parent)
                sep  = "." if base and node.module else ""
                mod  = (base + sep + (node.module or "")).strip(".")
            for alias in node.names:
                local[alias.asname or alias.name] = (mod + "." if mod else "") + alias.name
    return local


_RE_JS_REQ_NS  = _re.compile(r"""const\s+([A-Za-z_$][\w$]*)\s*=\s*require\(['"]([^'"]+)['"]\)""")
_RE_JS_REQ_D   = _re.compile(r"""const\s*\{([^}]+)\}\s*=\s*require\(['"]([^'"]+)['"]\)""")
_RE_JS_IMP_DEF = _re.compile(r"""import\s+([A-Za-z_$][\w$]*)\s+from\s+['"]([^'"]+)['"]""")
_RE_JS_IMP_NS  = _re.compile(r"""import\s+\*\s+as\s+([A-Za-z_$][\w$]*)\s+from\s+['"]([^'"]+)['"]""")
_RE_JS_IMP_NAM = _re.compile(r"""import\s*\{([^}]+)\}\s*from\s+['"]([^'"]+)['"]""")


def _index_js_imports(file_path: str) -> dict:
    code = _fread(file_path)
    m: dict = {}
    for local, mod in _RE_JS_REQ_NS.findall(code):
        m[local] = mod
    for block, mod in _RE_JS_REQ_D.findall(code):
        for part in (p.strip() for p in block.split(",") if p.strip()):
            src, loc = [x.strip() for x in (part.split(" as ", 1) if " as " in part else (part, part))]
            m[loc] = f"{mod}.{src}"
    for local, mod in _RE_JS_IMP_DEF.findall(code): m[local] = f"{mod}.default"
    for ns,    mod in _RE_JS_IMP_NS.findall(code):  m[ns]    = mod
    for block, mod in _RE_JS_IMP_NAM.findall(code):
        for part in (p.strip() for p in block.split(",") if p.strip()):
            src, loc = [x.strip() for x in (part.split(" as ", 1) if " as " in part else (part, part))]
            m[loc] = f"{mod}.{src}"
    return m


# ═══════════════════════════════════════════════════════════════
#  FUNCTION EXTRACTION  (tree-sitter → Python AST → regex)
# ═══════════════════════════════════════════════════════════════

def _py_extract(code: str) -> List[dict]:
    out = []
    try:
        tree = _ast.parse(code)
    except Exception:
        return out

    class _CC(_ast.NodeVisitor):
        def __init__(self): self.calls: List[dict] = []
        def visit_Call(self, node):
            name = full = "unknown"
            if isinstance(node.func, _ast.Name):
                name = full = node.func.id
            elif isinstance(node.func, _ast.Attribute):
                parts, cur = [], node.func
                while isinstance(cur, _ast.Attribute):
                    parts.append(cur.attr); cur = cur.value
                if isinstance(cur, _ast.Name): parts.append(cur.id)
                parts = list(reversed(parts))
                full  = ".".join(parts); name = parts[-1] if parts else name
            self.calls.append({"name": name, "line": getattr(node, "lineno", -1), "full": full})
            self.generic_visit(node)

    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            cc = _CC(); cc.visit(node)
            sl, el = node.lineno, getattr(node, "end_lineno", node.lineno)
            out.append({"name": node.name, "line": sl, "end_line": el, "calls": cc.calls})
    return out


_RE_FUNC: dict = {
    "python":     _re.compile(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", _re.MULTILINE),
    "javascript": _re.compile(
        r"^\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\("
        r"|^\s*([A-Za-z_$][\w$]*)\s*=\s*\([^)]*\)\s*=>"
        r"|^\s*([A-Za-z_$][\w$]*):\s*function\s*\(", _re.MULTILINE),
    "java":  _re.compile(r"(?:public|protected|private|static|\s)+[\w<>\[\],\s]+\s+([A-Za-z_]\w*)\s*\(", _re.MULTILINE),
    "cpp":   _re.compile(r"^[\w<>\*\&\s~]+\s+([A-Za-z_]\w*)\s*\([^;{)]*\)\s*\{", _re.MULTILINE),
    "c":     _re.compile(r"^[\w<>\*\&\s]+\s+([A-Za-z_]\w*)\s*\([^;{)]*\)\s*\{",  _re.MULTILINE),
    "go":    _re.compile(r"^\s*func\s+(?:\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\(",      _re.MULTILINE),
}


def _regex_extract(code: str, language: str) -> List[dict]:
    functions: List[dict] = []
    lines = code.splitlines()
    n     = len(lines)
    pat   = _RE_FUNC.get(language)
    if not pat:
        return []

    def _calls(fi: int, ei: int) -> List[dict]:
        seg = "\n".join(lines[fi:ei + 1])
        out = []
        for m in _re.finditer(r"([A-Za-z_]\w*)\s*\(", seg):
            nm = m.group(1)
            if nm in _CALL_IGNORE: continue
            out.append({"name": nm, "line": fi + 1 + seg[:m.start()].count("\n"), "full": nm})
        return out

    if language in ("javascript", "java", "cpp", "c", "go"):
        for m in pat.finditer(code):
            name  = next((g for g in m.groups() if g), None) or "anonymous"
            sline = code[:m.start()].count("\n")
            srch  = "\n".join(lines[sline:])
            off   = srch.find("{")
            if off == -1: continue
            s_abs  = sline + srch[:off].count("\n")
            depth  = 0; opened = False; el = None; i = s_abs
            while i < n:
                for ch in lines[i]:
                    if   ch == "{": depth += 1; opened = True
                    elif ch == "}" and opened:
                        depth -= 1
                        if depth == 0: el = i; break
                if el is not None: break
                i += 1
            el = el if el is not None else n - 1
            functions.append({"name": name, "line": s_abs + 1, "end_line": el + 1, "calls": _calls(s_abs, el)})

    elif language == "python":
        def_iter  = list(pat.finditer(code))
        def_lines = [code[:m.start()].count("\n") for m in def_iter]
        for idx, sline in enumerate(def_lines):
            name      = def_iter[idx].group(1)
            start_ind = len(lines[sline]) - len(lines[sline].lstrip(" \t"))
            j = sline + 1; el = n - 1
            while j < n:
                stripped = lines[j].lstrip(" \t")
                if stripped and not stripped.startswith(("#", "'''", '"""')):
                    if len(lines[j]) - len(stripped) <= start_ind and lines[j][0] not in (" ", "\t"):
                        el = j - 1; break
                j += 1
            functions.append({"name": name, "line": sline + 1, "end_line": el + 1, "calls": _calls(sline, el)})

    return functions


def _extract_functions(file_path: str, language: str, parsers: dict) -> List[dict]:
    """tree-sitter → Python AST → regex."""
    code       = _fread(file_path)
    code_bytes = code.encode("utf-8", errors="ignore")
    functions  = []

    if language in parsers:
        try:
            lang_p = parsers[language]
            tree   = lang_p.parse(code_bytes)
            _TS_FUNC_TYPES = {
                "python":     ["function_definition"],
                "javascript": ["function_declaration","function_expression","method_definition","arrow_function"],
                "java":       ["method_declaration","constructor_declaration"],
                "cpp":        ["function_definition"],
                "c":          ["function_definition"],
                "go":         ["function_declaration","method_declaration"],
            }
            _TS_CALL_TYPE = {
                "python": "call", "javascript": "call_expression",
                "java": "method_invocation", "cpp": "call_expression",
                "c": "call_expression", "go": "call_expression",
            }
            func_types = _TS_FUNC_TYPES.get(language, [])
            call_type  = _TS_CALL_TYPE.get(language, "")

            def _ts_calls(node, col):
                if node.type == call_type:
                    cname = "unknown"
                    for ch in node.children:
                        if ch.type in ("identifier","field_expression","member_expression","attribute"):
                            txt   = code_bytes[ch.start_byte:ch.end_byte].decode("utf-8", errors="ignore")
                            cname = txt.split(".")[-1]
                            break
                    col.append({"name": cname, "line": node.start_point[0]+1, "full": cname})
                for ch in node.children: _ts_calls(ch, col)

            def _ts_walk(node, acc):
                if node.type in func_types:
                    fname = "anonymous"
                    for ch in node.children:
                        if ch.type == "identifier":
                            fname = code_bytes[ch.start_byte:ch.end_byte].decode("utf-8", errors="ignore"); break
                    calls: list = []; _ts_calls(node, calls)
                    sl, el = node.start_point[0]+1, node.end_point[0]+1
                    acc.append({"name": fname, "line": sl, "end_line": el, "calls": calls})
                for ch in node.children: _ts_walk(ch, acc)

            _ts_walk(tree.root_node, functions)
        except Exception:
            functions = []

    if not functions and language == "python":
        functions = _py_extract(code)

    if not functions:
        functions = _regex_extract(code, language)

    return functions


# ═══════════════════════════════════════════════════════════════
#  DEPENDENCY GRAPH BUILDER
# ═══════════════════════════════════════════════════════════════

def _build_actual_graph(
    entries:          List[dict],
    file_imports:     Dict[str, dict],
    expected_modules: List[str],
    repo_root:        str,
) -> dict:
    global_idx: Dict[str, List[dict]] = _defaultdict(list)
    for entry in entries:
        for f in entry["functions"]:
            global_idx[f["name"]].append({"file": entry["file"], "line": f["line"]})

    file_to_mod = {e["file"]: e.get("module", _normalise(e["file"])) for e in entries}
    graph: Dict[str, set] = _defaultdict(set)

    for entry in entries:
        src_mod = file_to_mod[entry["file"]]
        if src_mod not in expected_modules:
            continue
        imports = file_imports.get(os.path.join(repo_root, entry["file"]), {})
        for func in entry["functions"]:
            for call in func.get("calls", []):
                full = call.get("full") or call.get("name", "")
                if "." in full:
                    head, tail = full.split(".", 1)
                    qualified  = imports.get(head, head) + "." + tail
                else:
                    qualified = imports.get(full, full)
                last       = (qualified or "").split(".")[-1]
                candidates = global_idx.get(qualified, []) or global_idx.get(last, [])
                for loc in candidates:
                    tgt = file_to_mod.get(loc["file"])
                    if tgt and tgt != src_mod and tgt in expected_modules:
                        graph[src_mod].add(tgt)

    return {k: sorted(v) for k, v in graph.items() if k in expected_modules}


def _score_coverage(actual: dict, expected_arch: dict) -> dict:
    exp_edges = {(s, t) for s, ts in expected_arch.items() for t in ts}
    act_edges = {(s, t) for s, ts in actual.items()        for t in ts}
    matched   = exp_edges & act_edges
    missing   = exp_edges - act_edges
    coverage  = round(len(matched) / len(exp_edges), 4) if exp_edges else 0.0
    miss_by_mod: dict = {}
    for s, t in sorted(missing):
        miss_by_mod.setdefault(s, []).append(t)
    return {
        "dependency_coverage":  coverage,
        "expected_edge_count":  len(exp_edges),
        "matched_edge_count":   len(matched),
        "missing_edge_count":   len(missing),
        "missing_connections":  miss_by_mod,
        "matched_edges":        sorted([list(e) for e in matched]),
        "missing_edges":        sorted([list(e) for e in missing]),
    }


# ═══════════════════════════════════════════════════════════════
#  LAZY PARSER CACHE
# ═══════════════════════════════════════════════════════════════

_PARSERS_CACHE: Optional[dict] = None

def _get_parsers() -> dict:
    global _PARSERS_CACHE
    if _PARSERS_CACHE is None:
        _PARSERS_CACHE = {}
        try:
            import tree_sitter_languages as tsl  # type: ignore
            for lang in ["python", "javascript", "java", "cpp", "c", "go"]:
                try:
                    _PARSERS_CACHE[lang] = tsl.get_parser(lang)
                except Exception:
                    pass
        except Exception:
            pass
        if not _PARSERS_CACHE:
            try:
                from tree_sitter import Parser  # type: ignore
                for lang, modname in [
                    ("python","tree_sitter_python"), ("javascript","tree_sitter_javascript"),
                    ("java","tree_sitter_java"),     ("cpp","tree_sitter_cpp"),
                    ("c","tree_sitter_c"),           ("go","tree_sitter_go"),
                ]:
                    try:
                        mod     = __import__(modname)
                        p       = Parser()
                        p.set_language(mod.language())
                        _PARSERS_CACHE[lang] = p
                    except Exception:
                        pass
            except Exception:
                pass
    return _PARSERS_CACHE


# ═══════════════════════════════════════════════════════════════
#  CYCLOMATIC COMPLEXITY & LOC
# ═══════════════════════════════════════════════════════════════

def _calc_cyclomatic_complexity(code: str, language: str) -> int:
    if language == "python":
        try:
            tree = _ast.parse(code)
            cc   = 1
            for node in _ast.walk(tree):
                if isinstance(node, (
                    _ast.If, _ast.For, _ast.While, _ast.ExceptHandler,
                    _ast.With, _ast.Assert, _ast.comprehension,
                )):
                    cc += 1
                elif isinstance(node, _ast.BoolOp):
                    cc += len(node.values) - 1
            return cc
        except Exception:
            pass
    return 1 + len(_CC_KEYWORDS.findall(code))


def _calc_loc(code: str) -> int:
    count = 0
    for line in code.splitlines():
        s = line.strip()
        if s and not s.startswith(("#", "//", "*", "/*", "*/", "'")):
            count += 1
    return count


# ═══════════════════════════════════════════════════════════════
#  REPO WALKER  (3-pass + hybrid mapping)
# ═══════════════════════════════════════════════════════════════

def _walk_repo(repo_root: str, expected_modules: List[str]) -> dict:
    parsers: dict = _get_parsers()

    # Pass 1: index imports
    file_imports: Dict[str, dict] = {}
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            fpath = os.path.join(root, fname)
            lang  = _get_lang(fname)
            if   lang == "python":     file_imports[fpath] = _index_python_imports(fpath, repo_root)
            elif lang == "javascript": file_imports[fpath] = _index_js_imports(fpath)

    # Pass 2: function + route extraction
    entries:        List[dict]     = []
    files_by_lang:  Dict[str, int] = {}
    total_functions = 0

    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            fpath = os.path.join(root, fname)
            lang  = _get_lang(fname)
            if not lang:
                continue
            rel       = _relpath(repo_root, fpath)
            code      = _fread(fpath)
            functions = _extract_functions(fpath, lang, parsers)
            routes    = _detect_routes(code, lang)
            imports   = file_imports.get(fpath, {})
            entries.append({
                "file":      rel,
                "language":  lang,
                "functions": functions,
                "routes":    routes,
                "imports":   imports,
                "module":    "",    # filled in Pass 3
            })
            files_by_lang[lang]  = files_by_lang.get(lang, 0) + 1
            total_functions     += len(functions)

    # Pass 3: hybrid mapping (Stage A + Stage B LLM)
    _map_files_to_modules(entries, expected_modules)

    file_to_mod = {e["file"]: e["module"] for e in entries}
    return {
        "entries":         entries,
        "file_imports":    file_imports,
        "file_to_mod":     file_to_mod,
        "files_by_lang":   files_by_lang,
        "total_functions": total_functions,
    }


# ── Walk cache (Tool 5 → Tool 6) ─────────────────────────────
_WALK_CACHE: Dict[str, dict] = {}

# ── Singletons ───────────────────────────────────────────────
_monitor       = _GitHubMonitor()
_evo_analyzer  = _CommitEvolutionAnalyzer()
_reconstructor = _IncrementalFileReconstructor()


# ═══════════════════════════════════════════════════════════════
#  TOOL 1 — Repository Registration Tool
# ═══════════════════════════════════════════════════════════════

@tool("Repository Registration Tool")
def repository_registration_tool(input_json: str) -> str:
    """
    Registers a GitHub repository and creates a push webhook for it.

    Input JSON keys:
      - repo_url         (str) : Full GitHub URL e.g. "https://github.com/owner/repo"
      - webhook_base_url (str) : Public base URL where /webhook is reachable
    """
    try:
        data             = _parse(input_json)
        repo_url         = data["repo_url"].strip().rstrip("/")
        webhook_base_url = data.get("webhook_base_url", "http://localhost:5001")

        parts     = repo_url.split("/")
        owner     = parts[-2]
        repo_name = parts[-1]
        repo_key  = f"{owner}/{repo_name}"
        repos     = _load_repos()

        if repo_key in repos:
            return json.dumps({"status": "already_registered", "repo_key": repo_key})

        webhook_url = webhook_base_url.rstrip("/") + "/webhook"
        _monitor.create_webhook(owner, repo_name, webhook_url)

        repos[repo_key] = {
            "repo_url":    repo_url,
            "owner":       owner,
            "repo_name":   repo_name,
            "webhook_url": webhook_url,
            "created_at":  datetime.now().isoformat(),
        }
        _save_repos(repos)
        _get_repo_dir(owner, repo_name)

        return json.dumps({
            "status":      "registered",
            "repo_key":    repo_key,
            "owner":       owner,
            "repo_name":   repo_name,
            "webhook_url": webhook_url,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  TOOL 2 — Webhook Commit Processor Tool
# ═══════════════════════════════════════════════════════════════

@tool("Webhook Commit Processor Tool")
def webhook_commit_processor_tool(input_json: str) -> str:
    """
    Processes a GitHub push webhook payload: validates the repo is registered,
    analyzes each commit via GitHub API, and persists commit data to disk.

    Input JSON keys:
      - owner      (str)  : Repository owner
      - repo_name  (str)  : Repository name
      - commits    (list) : Commit objects from the push payload (each needs "id")
    """
    try:
        data      = _parse(input_json)
        owner     = data["owner"]
        repo_name = data["repo_name"]
        commits   = data.get("commits", [])
        repos     = _load_repos()
        repo_key  = f"{owner}/{repo_name}"

        if repo_key not in repos:
            return json.dumps({"error": f"Repository '{repo_key}' is not registered."})

        processed: list = []
        skipped:   list = []

        for commit in commits:
            sha = commit.get("id")
            if not sha:
                skipped.append({"reason": "missing_sha"}); continue
            try:
                prev = _load_commit_by_sha(owner, repo_name, commit.get("parent", "")) if commit.get("parent") else None
                event, file_diffs, parent_sha = _monitor.analyze_commit(owner, repo_name, sha, prev)
                if not event:
                    skipped.append({"sha": sha, "reason": "no_event_returned"}); continue

                commit_data = {
                    "commit_sha": sha,
                    "parent_sha": parent_sha,
                    "timestamp":  datetime.now().isoformat(),
                    "message":    commit.get("message", ""),
                    "author":     commit.get("author", {}),
                    "event": {
                        "type":            event["type"],
                        "description":     event["description"],
                        "files_changed":   event["files_changed"],
                        "total_additions": event.get("total_additions", 0),
                        "total_deletions": event.get("total_deletions", 0),
                    },
                    "files": file_diffs,
                }
                _save_commit_history(owner, repo_name, commit_data)
                processed.append({"sha": sha[:7], "event_type": event["type"],
                                   "files_changed": event["files_changed"]})
            except Exception as e:
                skipped.append({"sha": sha, "reason": str(e)})

        return json.dumps({
            "status":          "processed",
            "total_commits":   len(commits),
            "processed_count": len(processed),
            "skipped_count":   len(skipped),
            "processed":       processed,
            "skipped":         skipped,
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  TOOL 3 — Commit Evolution Analyzer Tool
# ═══════════════════════════════════════════════════════════════

@tool("Commit Evolution Analyzer Tool")
def commit_evolution_analyzer_tool(input_json: str) -> str:
    """
    Generates a comprehensive evolution report for a repository:
    development pattern (bulk vs gradual), event type distribution,
    per-file change analysis, and storage efficiency stats.

    Input JSON keys:
      - owner      (str) : Repository owner
      - repo_name  (str) : Repository name
    """
    try:
        data   = _parse(input_json)
        report = _evo_analyzer.generate_report(data["owner"], data["repo_name"])
        return json.dumps(report, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  TOOL 4 — File Reconstruction Tool
# ═══════════════════════════════════════════════════════════════

@tool("File Reconstruction Tool")
def file_reconstruction_tool(input_json: str) -> str:
    """
    Reconstructs the full content of a file at a specific commit SHA,
    following the parent chain for incremental updates.

    Input JSON keys:
      - owner       (str)  : Repository owner
      - repo_name   (str)  : Repository name
      - commit_sha  (str)  : Target commit SHA
      - filename    (str)  : File path relative to repo root
      - mode        (str)  : "content" (default) | "comparison"
    """
    try:
        data       = _parse(input_json)
        owner      = data["owner"]
        repo_name  = data["repo_name"]
        commit_sha = data["commit_sha"]
        filename   = data["filename"]
        mode       = data.get("mode", "content")

        if mode == "comparison":
            result = _reconstructor.get_file_comparison(owner, repo_name, commit_sha, filename)
        else:
            content = _reconstructor.get_file_at_commit(owner, repo_name, commit_sha, filename)
            result  = {
                "filename":   filename,
                "commit_sha": commit_sha,
                "content":    content,
                "found":      content is not None,
                "char_count": len(content) if content else 0,
                "line_count": len(content.splitlines()) if content else 0,
            }
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  TOOL 5 — Code Structure & Dependency Graph Tool
# ═══════════════════════════════════════════════════════════════

@tool("Code Structure & Dependency Graph Tool")
def code_structure_dependency_graph_tool(input_json: str) -> str:
    """
    Walk every code file in the student's repository, extract all functions
    and cross-file call relationships (tree-sitter → Python AST → regex),
    build the ACTUAL dependency graph from resolved calls, validate detected
    modules against expected_modules, and score coverage vs architecture_graph.

    FIX (Windows): Uses _force_rmtree() instead of plain shutil.rmtree()
    to handle read-only .git files that cause [WinError 5] on Windows.

    Input JSON keys:
      - repo_url           (str)  : GitHub URL or local path
      - expected_modules   (list) : Module labels from SharedMemory
      - architecture_graph (dict) : Proposal graph { module -> [module,...] }
      - output_path        (str, optional) : Where to save full analysis JSON
    """
    try:
        data             = _parse(input_json)
        repo_url         = data["repo_url"]
        expected_modules = data.get("expected_modules", [])
        arch_graph       = data.get("architecture_graph", {})
        output_path      = data.get("output_path", "")

        # Clone or validate local path
        if _re.match(r"^https?://|^git@", repo_url):
            target = os.path.abspath("_repo_analysis_clone")
            # Windows-safe delete: handles read-only .git pack files
            _force_rmtree(target)
            result = _subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, target],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                return json.dumps({"error": f"git clone failed: {result.stderr.strip()}"})
            repo_root = target
        else:
            repo_root = os.path.abspath(repo_url)
            if not os.path.isdir(repo_root):
                return json.dumps({"error": f"Not a directory: {repo_root}"})

        # Walk + hybrid mapping
        walk = _walk_repo(repo_root, expected_modules)
        _WALK_CACHE[repo_root] = walk

        entries         = walk["entries"]
        file_imports    = walk["file_imports"]
        file_to_mod     = walk["file_to_mod"]
        files_by_lang   = walk["files_by_lang"]
        total_functions = walk["total_functions"]

        # Dependency graph
        actual_graph = _build_actual_graph(entries, file_imports, expected_modules, repo_root)
        coverage     = _score_coverage(actual_graph, arch_graph)

        # Module validation
        detected_set  = {mod for mod in file_to_mod.values() if mod in expected_modules}
        missing_mods  = sorted(set(expected_modules) - detected_set)
        unexpected    = sorted({mod for mod in file_to_mod.values() if mod not in expected_modules})
        detected_list = sorted(detected_set)

        # Module → files map
        module_file_map: dict = {}
        for file_rel, mod_label in file_to_mod.items():
            module_file_map.setdefault(mod_label, []).append(file_rel)

        # LLM usage stats (for diagnostics)
        llm_key_present = bool(os.getenv("GROQ_API_KEY", ""))
        ambiguous_count = sum(
            1 for e in entries
            if _is_ambiguous(
                _stage_a_scores(e["file"], e["functions"], e["routes"], e["imports"], expected_modules)
            )
        )

        # Optionally save
        saved_path = ""
        if output_path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump({"backend_analysis": entries}, f, indent=2)
                saved_path = output_path
            except Exception as e:
                saved_path = f"save_failed: {e}"

        return json.dumps({
            # → SharedMemory.repository_modules
            "detected_modules":        detected_list,
            "missing_modules":         missing_mods,
            "unexpected_modules":      unexpected,
            # → SharedMemory.dependency_graph
            "actual_dependency_graph": actual_graph,
            # Coverage scores for ProgressAgent
            "dependency_coverage":     coverage["dependency_coverage"],
            "expected_edge_count":     coverage["expected_edge_count"],
            "matched_edge_count":      coverage["matched_edge_count"],
            "missing_edge_count":      coverage["missing_edge_count"],
            "missing_connections":     coverage["missing_connections"],
            "matched_edges":           coverage["matched_edges"],
            "missing_edges":           coverage["missing_edges"],
            # Diagnostics
            "files_analyzed":          len(entries),
            "total_functions":         total_functions,
            "files_by_language":       files_by_lang,
            "module_file_map":         module_file_map,
            "repo_root":               repo_root,
            "output_path":             saved_path,
            # Mapping diagnostics
            "mapping_stats": {
                "total_files":         len(entries),
                "ambiguous_files":     ambiguous_count,
                "clear_files":         len(entries) - ambiguous_count,
                "llm_available":       llm_key_present,
                "llm_model":           GROQ_MODEL,
                "ambiguity_threshold": AMBIGUITY_THRESHOLD,
                "ambiguity_gap":       AMBIGUITY_GAP,
            },
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  TOOL 6 — Module Evaluation Tool
# ═══════════════════════════════════════════════════════════════

@tool("Module Evaluation Tool")
def module_evaluation_tool(input_json: str) -> str:
    """
    Evaluates each detected module by computing per-module AST metrics
    from the function data already extracted by Tool 5.

    For each module computes:
      - cyclomatic_complexity : sum of decision points across all functions
      - loc                   : non-blank, non-comment lines across module files
      - functions             : total function count
      - imports               : unique import names used in module files
      - file                  : primary file (largest by LOC)
      - status                : fully_implemented | partially_implemented | stub_or_empty

    Input JSON keys:
      - repo_root            (str)  : Same repo_root used in Tool 5
      - expected_modules     (list) : Module labels from SharedMemory
      - complexity_threshold (int)  : CC threshold for status classification (default 4)
    """
    try:
        data             = _parse(input_json)
        repo_root        = data["repo_root"]
        expected_modules = data.get("expected_modules", [])
        threshold        = data.get("complexity_threshold", 4)

        # Use cached walk from Tool 5 if available, else re-walk
        if repo_root in _WALK_CACHE:
            walk = _WALK_CACHE[repo_root]
        else:
            repo_root = os.path.abspath(repo_root)
            if not os.path.isdir(repo_root):
                return json.dumps({"error": f"Not a directory: {repo_root}"})
            walk = _walk_repo(repo_root, expected_modules)

        entries     = walk["entries"]
        file_to_mod = walk["file_to_mod"]

        # Group files by module
        module_files: Dict[str, List[dict]] = {}
        for entry in entries:
            mod = file_to_mod.get(entry["file"], "")
            if mod in expected_modules:
                module_files.setdefault(mod, []).append(entry)

        ast_features:  dict = {}
        module_scores: dict = {}

        for mod in expected_modules:
            entries_for_mod = module_files.get(mod, [])

            if not entries_for_mod:
                ast_features[mod] = {
                    "cyclomatic_complexity": 0,
                    "loc":                   0,
                    "functions":             0,
                    "imports":               [],
                    "file":                  "",
                    "status":                "stub_or_empty",
                }
                continue

            total_cc   = 0
            total_loc  = 0
            total_fn   = 0
            all_imports: set = set()
            primary_file = ""
            primary_loc  = 0

            for entry in entries_for_mod:
                file_path = os.path.join(repo_root, entry["file"])
                code      = _fread(file_path)
                language  = entry["language"]

                # LOC
                file_loc  = _calc_loc(code)
                total_loc += file_loc

                if file_loc > primary_loc:
                    primary_loc  = file_loc
                    primary_file = entry["file"]

                # Cyclomatic complexity — per function then sum
                for func in entry["functions"]:
                    sl    = func.get("line", 1)
                    el    = func.get("end_line", sl)
                    lines = code.splitlines()
                    body  = "\n".join(lines[sl - 1: el]) if lines else ""
                    total_cc += _calc_cyclomatic_complexity(body, language)

                total_fn += len(entry["functions"])

                # Collect imports
                fpath = os.path.join(repo_root, entry["file"])
                if language == "python":
                    imp_map = _index_python_imports(fpath, repo_root)
                    all_imports.update(imp_map.values())
                elif language == "javascript":
                    imp_map = _index_js_imports(fpath)
                    all_imports.update(imp_map.values())

            # Classify status
            if total_cc >= threshold + 2:
                status = "fully_implemented"
            elif total_cc >= threshold:
                status = "partially_implemented"
            else:
                status = "stub_or_empty"

            ast_features[mod] = {
                "cyclomatic_complexity": total_cc,
                "loc":                   total_loc,
                "functions":             total_fn,
                "imports":               sorted(all_imports)[:20],
                "file":                  primary_file,
                "status":                status,
            }

            import math
            cc_score  = 1.0 - math.exp(-total_cc / 8.0)
            loc_score = min(total_loc / 200.0, 1.0)
            fn_score  = min(total_fn  / 8.0,   1.0)
            combined  = round(0.5 * cc_score + 0.3 * loc_score + 0.2 * fn_score, 4)
            module_scores[mod] = {
                "combined_score":        combined,
                "status":                status,
                "cyclomatic_complexity": total_cc,
                "loc":                   total_loc,
                "functions":             total_fn,
                "file":                  primary_file,
            }

        import math as _math
        overall_scores = [v["combined_score"] for v in module_scores.values()]
        overall = round(sum(overall_scores) / len(overall_scores), 4) if overall_scores else 0.0

        return json.dumps({
            # → SharedMemory.ast_features
            "ast_features":                 ast_features,
            # Extra diagnostics
            "module_scores":                module_scores,
            "overall_code_structure_score": overall,
            "modules_evaluated":            len(ast_features),
            "fully_implemented":            sum(1 for v in ast_features.values() if v["status"] == "fully_implemented"),
            "partially_implemented":        sum(1 for v in ast_features.values() if v["status"] == "partially_implemented"),
            "stub_or_empty":                sum(1 for v in ast_features.values() if v["status"] == "stub_or_empty"),
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  PROPOSAL HELPERS  (Tools 7 & 8)
# ═══════════════════════════════════════════════════════════════

# Section heading patterns
_HEADING_RE = _re.compile(
    r"(?im)^(?:"
    r"(?:chapter|section)\s+\d+[\.\s]+"        # Chapter 1 / Section 2.
    r"|(?:\d+\.)+\s+"                           # 1.1  /  2.3.1
    r"|[A-Z][A-Z\s]{3,}$"                      # ALL CAPS HEADING
    r")"
)

_SECTION_KEYWORDS = {
    "objective":   ["objective", "aim", "goal", "purpose"],
    "module":      ["module", "component", "feature", "subsystem", "system design",
                    "architecture", "functionality", "function"],
    "methodology": ["methodology", "approach", "method", "implementation", "design",
                    "workflow", "process", "procedure", "algorithm"],
    "tech_stack":  ["technology", "tech stack", "tools", "framework", "library",
                    "language", "platform", "stack", "requirement"],
    "abstract":    ["abstract", "summary", "overview", "introduction"],
}

# Known module keywords → canonical label
_MODULE_KEYWORD_MAP: Dict[str, str] = {
    "auth": "auth_module", "login": "auth_module", "register": "auth_module",
    "jwt": "auth_module", "token": "auth_module", "session": "auth_module",
    "face": "face_module", "facial": "face_module", "recognition": "face_module",
    "biometric": "face_module", "liveness": "face_module", "embedding": "face_module",
    "attendance": "attendance_module", "checkin": "attendance_module",
    "leave": "attendance_module", "timesheet": "attendance_module",
    "user": "user_module", "profile": "user_module", "employee": "user_module",
    "student": "user_module", "admin": "user_module",
    "db": "database_module", "database": "database_module", "model": "database_module",
    "schema": "database_module", "orm": "database_module",
    "api": "api_module", "route": "api_module", "endpoint": "api_module",
    "controller": "api_module", "blueprint": "api_module",
    "frontend": "frontend_module", "ui": "frontend_module", "view": "frontend_module",
    "component": "frontend_module", "page": "frontend_module",
    "notification": "notification_module", "email": "notification_module",
    "sms": "notification_module", "alert": "notification_module",
    "socket": "websocket_module", "websocket": "websocket_module",
    "realtime": "websocket_module", "chat": "websocket_module",
    "payment": "payment_module", "billing": "payment_module",
    "invoice": "payment_module", "stripe": "payment_module",
    "task": "task_module", "todo": "task_module", "ticket": "task_module",
    "report": "report_module", "analytics": "report_module",
    "dashboard": "report_module", "export": "report_module",
    "upload": "file_module", "storage": "file_module", "media": "file_module",
    "camera": "camera_module", "webcam": "camera_module", "stream": "camera_module",
    "opencv": "camera_module", "cv2": "camera_module",
    "train": "ml_module", "predict": "ml_module", "inference": "ml_module",
    "tensorflow": "ml_module", "pytorch": "ml_module",
    "search": "search_module", "filter": "search_module",
    "cache": "cache_module", "redis": "cache_module",
    "test": "test_module", "spec": "test_module",
    "config": "config_module", "setting": "config_module", "env": "config_module",
    "log": "logging_module", "monitor": "logging_module", "audit": "logging_module",
    "scheduler": "scheduler_module", "cron": "scheduler_module",
    "celery": "scheduler_module", "queue": "scheduler_module",
    "patient": "patient_module", "doctor": "doctor_module",
    "appointment": "appointment_module", "medical": "medical_module",
    "order": "order_module", "cart": "order_module",
    "inventory": "inventory_module", "product": "inventory_module",
    "location": "location_module", "gps": "location_module", "map": "location_module",
}


def _extract_pdf(path: str) -> str:
    """Extract text from PDF using PyPDF2 (fallback: pdfplumber)."""
    text = ""
    try:
        import PyPDF2  # type: ignore
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                try:
                    text += (page.extract_text() or "") + "\n"
                except Exception:
                    pass
        if text.strip():
            return text
    except ImportError:
        pass
    try:
        import pdfplumber  # type: ignore
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text += (page.extract_text() or "") + "\n"
        return text
    except ImportError:
        pass
    return text


def _extract_docx(path: str) -> str:
    """Extract text from DOCX using python-docx."""
    try:
        import docx  # type: ignore
        doc   = docx.Document(path)
        lines = []
        for para in doc.paragraphs:
            if para.text.strip():
                lines.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        lines.append(cell.text)
        return "\n".join(lines)
    except Exception as e:
        return f"[DOCX extraction error: {e}]"


def _extract_pptx(path: str) -> str:
    """Extract text from PPTX using python-pptx."""
    try:
        from pptx import Presentation  # type: ignore
        prs   = Presentation(path)
        lines = []
        for slide_num, slide in enumerate(prs.slides, 1):
            lines.append(f"\n--- Slide {slide_num} ---")
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    lines.append(shape.text.strip())
                if shape.has_table:
                    for row in shape.table.rows:
                        for cell in row.cells:
                            if cell.text.strip():
                                lines.append(cell.text.strip())
        return "\n".join(lines)
    except Exception as e:
        return f"[PPTX extraction error: {e}]"


def _extract_text_from_file(file_path: str) -> str:
    """Dispatch to the right extractor based on file extension."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(file_path)
    if ext in (".docx", ".doc"):
        return _extract_docx(file_path)
    if ext in (".pptx", ".ppt"):
        return _extract_pptx(file_path)
    try:
        return open(file_path, "r", encoding="utf-8", errors="ignore").read()
    except Exception as e:
        return f"[Text extraction error: {e}]"


def _clean_proposal_text(raw: str) -> str:
    """Remove excessive whitespace, page numbers, headers/footers noise."""
    lines   = raw.splitlines()
    cleaned = []
    for line in lines:
        s = line.strip()
        if _re.match(r"^\d+$", s):
            continue
        if len(s) < 3:
            continue
        cleaned.append(s)
    return "\n".join(cleaned)


def _segment_sections(text: str) -> Dict[str, str]:
    """
    Split text into labelled sections using heading detection.
    Returns dict: {section_label → paragraph_text}
    """
    lines   = text.splitlines()
    sections: Dict[str, str] = {}
    current_heading = "preamble"
    current_lines: List[str] = []

    for line in lines:
        stripped   = line.strip()
        is_heading = (
            _HEADING_RE.match(stripped)
            or (len(stripped) > 4 and stripped.isupper() and len(stripped) < 80)
            or _re.match(r"^\d+[\.\d]*\s+[A-Z]", stripped)
        )
        if is_heading and len(stripped) < 120:
            if current_lines:
                sections[current_heading] = " ".join(current_lines)
            current_heading = stripped.lower()[:60]
            current_lines   = []
        else:
            current_lines.append(stripped)

    if current_lines:
        sections[current_heading] = " ".join(current_lines)

    return sections


def _find_section(sections: Dict[str, str], keywords: List[str]) -> str:
    """Find the best matching section for a list of keywords."""
    best_heading = ""
    best_score   = 0
    for heading, content in sections.items():
        score = sum(kw in heading.lower() for kw in keywords)
        if score > best_score:
            best_score   = score
            best_heading = heading
    if best_heading:
        return sections[best_heading]

    # Fallback: keyword scan across all content
    combined = " ".join(sections.values()).lower()
    hits = []
    for kw in keywords:
        idx = 0
        while True:
            pos = combined.find(kw, idx)
            if pos == -1:
                break
            hits.append(combined[max(0, pos - 30): pos + 200])
            idx = pos + len(kw)
    return " ".join(hits)[:800]


def _detect_modules_from_text(text: str) -> List[str]:
    """Quick keyword scan to find module labels mentioned in the proposal."""
    text_low = text.lower()
    found: set = set()
    for kw, label in _MODULE_KEYWORD_MAP.items():
        if kw in text_low:
            found.add(label)
    return sorted(found)


def _build_fallback_graph(modules: List[str]) -> Dict[str, List[str]]:
    """Build a sensible default dependency graph from a list of module labels."""
    graph: Dict[str, List[str]] = {}
    mset  = set(modules)

    if "api_module" in mset:
        targets = [m for m in modules if m not in ("api_module", "database_module",
                                                    "config_module", "logging_module")]
        if targets:
            graph["api_module"] = targets[:6]

    data_consumers = {
        "auth_module", "user_module", "task_module", "attendance_module",
        "notification_module", "payment_module", "report_module", "file_module",
        "face_module", "patient_module", "order_module", "inventory_module",
    }
    for m in modules:
        if m in data_consumers and "database_module" in mset and m != "database_module":
            graph.setdefault(m, [])
            if "database_module" not in graph[m]:
                graph[m].append("database_module")

    if "face_module" in mset and "camera_module" in mset:
        graph.setdefault("face_module", [])
        if "camera_module" not in graph["face_module"]:
            graph["face_module"].append("camera_module")

    if "attendance_module" in mset and "face_module" in mset:
        graph.setdefault("attendance_module", [])
        if "face_module" not in graph["attendance_module"]:
            graph["attendance_module"].append("face_module")

    if "notification_module" in mset:
        for src in ["task_module", "payment_module", "auth_module", "attendance_module"]:
            if src in mset:
                graph.setdefault(src, [])
                if "notification_module" not in graph[src]:
                    graph[src].append("notification_module")

    return graph


# ═══════════════════════════════════════════════════════════════
#  TOOL 7 — Proposal Extraction Tool
# ═══════════════════════════════════════════════════════════════

@tool("Proposal Extraction Tool")
def proposal_extraction_tool(input_json: str) -> str:
    """
    Extracts structured information from a student project proposal document.
    Supports PDF, DOCX, PPTX, and plain text files.

    Input JSON keys:
      - file_path (str) : Absolute or relative path to the proposal document.

    Returns a JSON object with:
      - project_title    (str)
      - objectives       (list[str])
      - modules          (list[str])  — raw module names / descriptions found
      - methodology      (str)
      - technology_stack (list[str])
      - raw_text         (str)        — cleaned text (≤ 6 000 chars)
      - sections         (dict)       — heading → paragraph text
      - file_type        (str)
      - char_count       (int)
    """
    try:
        data      = _parse(input_json)
        file_path = data.get("file_path", "").strip()

        if not file_path:
            return json.dumps({"error": "file_path is required"})
        if not os.path.exists(file_path):
            return json.dumps({"error": f"File not found: {file_path}"})

        ext      = Path(file_path).suffix.lower()
        raw_text = _extract_text_from_file(file_path)

        if not raw_text.strip():
            return json.dumps({"error": "Could not extract any text from the document"})

        cleaned  = _clean_proposal_text(raw_text)
        sections = _segment_sections(cleaned)

        # ── Extract project title ────────────────────────────
        title = ""
        for line in cleaned.splitlines()[:10]:
            if len(line) > 10 and not line[0].isdigit():
                title = line.strip()
                break

        # ── Extract objectives ───────────────────────────────
        obj_text   = _find_section(sections, _SECTION_KEYWORDS["objective"])
        objectives = [
            s.strip().lstrip("•-*·").strip()
            for s in _re.split(r"[.;\n]|(?:\d+\.\s)", obj_text)
            if len(s.strip()) > 20
        ][:8]

        # ── Extract module mentions ──────────────────────────
        mod_text    = _find_section(sections, _SECTION_KEYWORDS["module"])
        raw_modules = list({
            s.strip().lstrip("•-*·").strip()
            for s in _re.split(r"[;\n]|(?:\d+\.\s)", mod_text)
            if 5 < len(s.strip()) < 100
        })[:12]

        # ── Extract methodology ──────────────────────────────
        methodology = _find_section(sections, _SECTION_KEYWORDS["methodology"])[:600]

        # ── Extract tech stack ───────────────────────────────
        tech_text  = _find_section(sections, _SECTION_KEYWORDS["tech_stack"])
        tech_stack = list({
            t.strip()
            for t in _re.split(r"[,;\n/]", tech_text)
            if 2 < len(t.strip()) < 40
        })[:15]

        return json.dumps({
            "project_title":    title,
            "objectives":       objectives,
            "modules":          raw_modules,
            "methodology":      methodology,
            "technology_stack": tech_stack,
            "raw_text":         cleaned[:6000],
            "sections":         {k: v[:300] for k, v in list(sections.items())[:20]},
            "file_type":        ext,
            "char_count":       len(cleaned),
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})


# ═══════════════════════════════════════════════════════════════
#  TOOL 8 — Architecture Graph Builder Tool
# ═══════════════════════════════════════════════════════════════

@tool("Architecture Graph Builder Tool")
def architecture_graph_builder_tool(input_json: str) -> str:
    """
    Builds a directed architecture graph from the structured proposal
    produced by Tool 7 (Proposal Extraction Tool).

    Uses a 2-stage approach:
      Stage A — keyword scan on raw_text + module list → fast baseline
      Stage B — LLM (Groq/LLaMA) call for accurate labelling + dependency edges
                (falls back to Stage A result if LLM is unavailable)

    Input JSON keys:
      - proposal_data (dict)          : Full output of Tool 7
      - repo_name     (str, optional) : Repository name for context

    Returns:
      - expected_modules    (list[str])   — canonical module labels
      - architecture_graph  (dict)        — { module: [module, ...] }
      - module_descriptions (dict)        — { module: one-sentence description }
      - source              (str)         — "llm" | "keyword_fallback"
    """
    try:
        data          = _parse(input_json)
        proposal_data = data.get("proposal_data", {})
        repo_name     = data.get("repo_name", "project")

        if not proposal_data:
            return json.dumps({"error": "proposal_data is required"})

        raw_text   = proposal_data.get("raw_text", "")
        modules    = proposal_data.get("modules", [])
        title      = proposal_data.get("project_title", repo_name)
        tech_stack = proposal_data.get("technology_stack", [])
        objectives = proposal_data.get("objectives", [])

        # ── Stage A — keyword baseline ───────────────────────
        keyword_modules = _detect_modules_from_text(raw_text)

        for raw_mod in modules:
            low = raw_mod.lower()
            for kw, label in _MODULE_KEYWORD_MAP.items():
                if kw in low and label not in keyword_modules:
                    keyword_modules.append(label)

        keyword_modules = sorted(set(keyword_modules))

        fallback_graph = _build_fallback_graph(keyword_modules)

        if not keyword_modules:
            keyword_modules = ["auth_module", "user_module", "api_module", "database_module"]
            fallback_graph  = _build_fallback_graph(keyword_modules)

        # ── Stage B — LLM ────────────────────────────────────
        modules_str  = "\n".join(f"- {m}" for m in modules[:15]) or "(none detected)"
        obj_str      = "\n".join(f"- {o}" for o in objectives[:5]) or "(none)"
        tech_str     = ", ".join(tech_stack[:10]) or "unknown"
        text_snippet = raw_text[:2500]

        prompt = f"""You are a software architecture expert analyzing a student project proposal.

Project: "{title}"
Technology stack: {tech_str}

Objectives:
{obj_str}

Modules mentioned in proposal:
{modules_str}

Proposal text excerpt:
{text_snippet}

Your task:
1. Identify ALL logical software modules this project should have.
   - Use snake_case labels ending with _module (e.g. auth_module, face_module)
   - Be specific to this project domain
   - Include infrastructure modules (database_module, api_module) if relevant
2. For each module, write a short 1-sentence description
3. Identify REAL dependency edges (which module calls/uses which)
   - Only include edges that make logical sense for this project
   - Base this on the proposal text and typical software architecture patterns

Return ONLY valid JSON in this exact format (no explanation, no markdown):
{{
  "modules": [
    {{"label": "auth_module",       "description": "Handles login, JWT tokens, and session management"}},
    {{"label": "face_module",       "description": "Face detection, encoding, and comparison"}},
    {{"label": "database_module",   "description": "SQLAlchemy models and database connection"}}
  ],
  "dependencies": [
    {{"from": "attendance_module", "to": "face_module"}},
    {{"from": "attendance_module", "to": "database_module"}},
    {{"from": "api_module",        "to": "auth_module"}}
  ]
}}

Rules:
- All labels must end with _module
- Only include dependencies that are logically justified
- Include 4-12 modules total (not too few, not too many)
"""

        llm_raw    = _call_groq_llm(prompt, max_tokens=1500)
        llm_result = _parse_json_safe(llm_raw) if llm_raw else None

        if llm_result and "modules" in llm_result:
            llm_labels = [
                m["label"] for m in llm_result["modules"]
                if isinstance(m.get("label"), str) and m["label"].endswith("_module")
            ]
            descriptions = {
                m["label"]: m.get("description", "")
                for m in llm_result["modules"]
                if isinstance(m.get("label"), str)
            }

            if llm_labels:
                all_modules = sorted(set(llm_labels) | set(keyword_modules))

                # Build graph from LLM dependencies
                arch_graph: Dict[str, List[str]] = {}
                for dep in llm_result.get("dependencies", []):
                    src = dep.get("from", "")
                    tgt = dep.get("to", "")
                    if src and tgt and src in all_modules and tgt in all_modules and src != tgt:
                        arch_graph.setdefault(src, [])
                        if tgt not in arch_graph[src]:
                            arch_graph[src].append(tgt)

                # If LLM gave no edges, use fallback graph
                if not arch_graph:
                    arch_graph = _build_fallback_graph(all_modules)

                return json.dumps({
                    "expected_modules":    all_modules,
                    "architecture_graph":  arch_graph,
                    "module_descriptions": descriptions,
                    "source":              "llm",
                }, indent=2)

        # ── Fallback: Stage A only ────────────────────────────
        return json.dumps({
            "expected_modules":    keyword_modules,
            "architecture_graph":  fallback_graph,
            "module_descriptions": {m: "" for m in keyword_modules},
            "source":              "keyword_fallback",
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})