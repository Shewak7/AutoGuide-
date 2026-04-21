"""
orchestrator.py  —  AutoEval360
────────────────────────────────
Single pipeline:
  1. Clone repo + detect modules  (3-tier: keywords → import graph → LLM)
  2. Run RepositoryAgent (Tools 1-6) → fills repository_modules,
     ast_features, dependency_graph, evolution_report
  3. Run ProgressAgent  (Tools 1-4) → fills progress_score,
     architecture_coverage, code_structure_score, etc.
  4. Run MentorAgent    (CrewAI)    → fills mentor_guidance, risk_score
  5. Single Flask server on port 5001 (repository_agent)

Module Discovery Tiers:
  Tier 1 — Expanded keyword scan (folders + filenames + imports)
  Tier 2 — Real AST import graph  (actual cross-file dependencies)
  Tier 3 — LLM-based discovery    (any project, any language)

Usage:
    python main.py
    python main.py --repo https://github.com/owner/repo
    python main.py --repo https://github.com/owner/repo --port 5001
"""

import ast as _ast
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests

from core.shared_memory import SharedMemory


# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

_SKIP_DIRS = {
    ".git", "node_modules", "venv", "__pycache__", ".vscode",
    "build", "dist", ".idea", ".eggs", ".pytest_cache",
    "target", "out", "bin", "obj", ".next", ".mypy_cache",
    ".ruff_cache", ".gradle", "migrations",
}

_CODE_EXT = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".java",
    ".go", ".kt", ".rb", ".php", ".cs", ".cpp", ".c",
}

# Groq LLM config (same as repository_tools.py)
GROQ_MODEL   = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
LLM_TIMEOUT  = 45


# ─────────────────────────────────────────────────────────────
# TIER 1 — Expanded Keyword Map
# ─────────────────────────────────────────────────────────────

_KEYWORD_MAP: Dict[str, str] = {
    # Auth / Security
    "auth":         "auth_module",
    "login":        "auth_module",
    "logout":       "auth_module",
    "register":     "auth_module",
    "signup":       "auth_module",
    "signin":       "auth_module",
    "jwt":          "auth_module",
    "token":        "auth_module",
    "oauth":        "auth_module",
    "password":     "auth_module",
    "credential":   "auth_module",
    "permission":   "auth_module",
    "role":         "auth_module",
    "session":      "auth_module",
    "2fa":          "auth_module",
    "mfa":          "auth_module",
    "otp":          "auth_module",

    # Face / Biometric
    "face":         "face_module",
    "facial":       "face_module",
    "biometric":    "face_module",
    "recognition":  "face_module",
    "embedding":    "face_module",
    "liveness":     "face_module",
    "deepface":     "face_module",
    "facenet":      "face_module",
    "dlib":         "face_module",
    "landmark":     "face_module",
    "detect_face":  "face_module",
    "encode_face":  "face_module",
    "compare_face": "face_module",
    "antispoofing": "face_module",

    # Attendance / Leave
    "attendance":   "attendance_module",
    "checkin":      "attendance_module",
    "checkout":     "attendance_module",
    "leave":        "attendance_module",
    "present":      "attendance_module",
    "absent":       "attendance_module",
    "punch":        "attendance_module",
    "timesheet":    "attendance_module",

    # User / Profile
    "user":         "user_module",
    "profile":      "user_module",
    "account":      "user_module",
    "member":       "user_module",
    "employee":     "user_module",
    "staff":        "user_module",
    "student":      "user_module",
    "admin":        "user_module",

    # Database / Models
    "db":           "database_module",
    "database":     "database_module",
    "model":        "database_module",
    "migration":    "database_module",
    "schema":       "database_module",
    "orm":          "database_module",
    "repository":   "database_module",

    # API / Routes
    "api":          "api_module",
    "route":        "api_module",
    "endpoint":     "api_module",
    "controller":   "api_module",
    "handler":      "api_module",
    "blueprint":    "api_module",
    "middleware":   "api_module",
    "app":          "api_module",
    "server":       "api_module",

    # Frontend / UI
    "view":         "frontend_module",
    "component":    "frontend_module",
    "frontend":     "frontend_module",
    "page":         "frontend_module",
    "template":     "frontend_module",
    "ui":           "frontend_module",
    "static":       "frontend_module",

    # Notification / Messaging
    "notif":        "notification_module",
    "email":        "notification_module",
    "sms":          "notification_module",
    "push":         "notification_module",
    "alert":        "notification_module",
    "mailer":       "notification_module",
    "mail":         "notification_module",
    "whatsapp":     "notification_module",
    "telegram":     "notification_module",

    # WebSocket / Realtime
    "socket":       "websocket_module",
    "websocket":    "websocket_module",
    "realtime":     "websocket_module",
    "ws":           "websocket_module",
    "chat":         "websocket_module",
    "broadcast":    "websocket_module",

    # Payment / Billing
    "pay":          "payment_module",
    "payment":      "payment_module",
    "billing":      "payment_module",
    "invoice":      "payment_module",
    "stripe":       "payment_module",
    "razorpay":     "payment_module",
    "transaction":  "payment_module",

    # Task / Project Management
    "task":         "task_module",
    "todo":         "task_module",
    "ticket":       "task_module",
    "issue":        "task_module",
    "board":        "task_module",
    "sprint":       "task_module",
    "kanban":       "task_module",
    "project":      "task_module",

    # Report / Analytics
    "report":       "report_module",
    "analytics":    "report_module",
    "dashboard":    "report_module",
    "export":       "report_module",
    "chart":        "report_module",
    "stats":        "report_module",
    "metric":       "report_module",
    "insight":      "report_module",

    # File / Media / Storage
    "upload":       "file_module",
    "download":     "file_module",
    "storage":      "file_module",
    "media":        "file_module",
    "document":     "file_module",
    "attachment":   "file_module",
    "image":        "file_module",
    "photo":        "file_module",
    "video":        "file_module",
    "bucket":       "file_module",
    "s3":           "file_module",

    # Search
    "search":       "search_module",
    "index":        "search_module",
    "elastic":      "search_module",
    "filter":       "search_module",
    "query":        "search_module",

    # Cache
    "cache":        "cache_module",
    "redis":        "cache_module",
    "memcache":     "cache_module",

    # Testing
    "test":         "test_module",
    "spec":         "test_module",
    "mock":         "test_module",
    "fixture":      "test_module",

    # Camera / Hardware (IoT, surveillance)
    "camera":       "camera_module",
    "stream":       "camera_module",
    "capture":      "camera_module",
    "webcam":       "camera_module",
    "video_stream": "camera_module",
    "opencv":       "camera_module",
    "cv2":          "camera_module",
    "frame":        "camera_module",

    # ML / AI
    "train":        "ml_module",
    "predict":      "ml_module",
    "inference":    "ml_module",
    "classify":     "ml_module",
    "detect":       "ml_module",
    "tensorflow":   "ml_module",
    "pytorch":      "ml_module",
    "sklearn":      "ml_module",
    "keras":        "ml_module",

    # Config / Settings
    "config":       "config_module",
    "setting":      "config_module",
    "env":          "config_module",
    "constant":     "config_module",

    # Logging / Monitoring
    "log":          "logging_module",
    "monitor":      "logging_module",
    "audit":        "logging_module",
    "trace":        "logging_module",

    # Scheduling / Jobs
    "scheduler":    "scheduler_module",
    "cron":         "scheduler_module",
    "job":          "scheduler_module",
    "queue":        "scheduler_module",
    "celery":       "scheduler_module",
    "worker":       "scheduler_module",

    # Location / Maps (delivery, logistics)
    "location":     "location_module",
    "geolocation":  "location_module",
    "map":          "location_module",
    "gps":          "location_module",
    "tracking":     "location_module",

    # Order / Inventory (e-commerce)
    "order":        "order_module",
    "cart":         "order_module",
    "inventory":    "inventory_module",
    "product":      "inventory_module",
    "catalog":      "inventory_module",
    "stock":        "inventory_module",
    "warehouse":    "inventory_module",

    # Health / Medical
    "patient":      "patient_module",
    "doctor":       "doctor_module",
    "appointment":  "appointment_module",
    "prescription": "prescription_module",
    "medical":      "medical_module",
    "diagnosis":    "medical_module",

    # Utility / Helpers
    "util":         "utils_module",
    "helper":       "utils_module",
    "common":       "utils_module",
    "shared":       "utils_module",
    "base":         "utils_module",
}

_NOISE_KEYWORDS = {
    "base", "common", "shared", "util", "helper",
    "app", "server", "main", "index",
}


# ─────────────────────────────────────────────────────────────
# TIER 1 — Keyword-Based Detection
# ─────────────────────────────────────────────────────────────

def _detect_modules_tier1(repo_path: str) -> Set[str]:
    detected: Set[str] = set()
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        rel_root = os.path.relpath(root, repo_path)

        for part in Path(rel_root).parts:
            low = part.lower()
            if low in _NOISE_KEYWORDS:
                continue
            for kw, mod in _KEYWORD_MAP.items():
                if kw in low:
                    detected.add(mod)

        for fname in files:
            ext  = Path(fname).suffix.lower()
            if ext not in _CODE_EXT:
                continue
            stem = Path(fname).stem.lower()
            if stem in _NOISE_KEYWORDS:
                continue
            for kw, mod in _KEYWORD_MAP.items():
                if kw in stem:
                    detected.add(mod)

    return detected


# ─────────────────────────────────────────────────────────────
# TIER 2 — Real AST Import Graph
# ─────────────────────────────────────────────────────────────

def _get_python_local_modules(repo_path: str) -> Dict[str, str]:
    local: Dict[str, str] = {}
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            if fname.endswith(".py"):
                fpath = os.path.join(root, fname)
                stem  = Path(fname).stem
                local[stem] = fpath
                rel = (
                    os.path.relpath(fpath, repo_path)
                    .replace("\\", "/")
                    .replace("/", ".")
                    .removesuffix(".py")
                )
                local[rel] = fpath
    return local


def _parse_python_imports(filepath: str) -> List[str]:
    try:
        code = open(filepath, "r", encoding="utf-8", errors="ignore").read()
        tree = _ast.parse(code)
    except Exception:
        return []

    imports = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, _ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    return imports


def _build_import_graph_tier2(repo_path: str) -> Tuple[Dict[str, List[str]], Set[str]]:
    local_map  = _get_python_local_modules(repo_path)
    file_graph: Dict[str, List[str]] = {}
    modules_discovered: Set[str] = set()

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath    = os.path.join(root, fname)
            rel_src  = os.path.relpath(fpath, repo_path).replace("\\", "/")
            raw_imps = _parse_python_imports(fpath)

            resolved_targets = []
            for imp in raw_imps:
                parts = imp.split(".")
                for length in range(len(parts), 0, -1):
                    key = ".".join(parts[:length])
                    if key in local_map:
                        rel_target = os.path.relpath(local_map[key], repo_path).replace("\\", "/")
                        if rel_target != rel_src:
                            resolved_targets.append(rel_target)
                        low = imp.lower()
                        for kw, mod in _KEYWORD_MAP.items():
                            if kw in low:
                                modules_discovered.add(mod)
                        break
                else:
                    low = imp.lower()
                    for kw, mod in _KEYWORD_MAP.items():
                        if kw in low:
                            modules_discovered.add(mod)

            file_graph[rel_src] = resolved_targets

    return file_graph, modules_discovered


def _infer_modules_from_import_graph(
    file_graph: Dict[str, List[str]],
    repo_path:  str,
) -> Set[str]:
    discovered: Set[str] = set()
    in_degree: Dict[str, int] = defaultdict(int)
    for targets in file_graph.values():
        for t in targets:
            in_degree[t] += 1

    for filepath, degree in in_degree.items():
        stem = Path(filepath).stem.lower()
        if stem in _NOISE_KEYWORDS:
            continue
        for kw, mod in _KEYWORD_MAP.items():
            if kw in stem:
                discovered.add(mod)

    return discovered


# ─────────────────────────────────────────────────────────────
# TIER 3 — LLM-Based Dynamic Module Discovery
# ─────────────────────────────────────────────────────────────

def _collect_code_samples(
    repo_path:  str,
    max_files:  int = 20,
    max_chars:  int = 300,
) -> List[Dict[str, str]]:
    samples = []
    skip_stems = {"__init__", "setup", "conftest", "manage", "wsgi", "asgi"}

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            ext  = Path(fname).suffix.lower()
            stem = Path(fname).stem.lower()
            if ext not in _CODE_EXT or stem in skip_stems:
                continue
            fpath = os.path.join(root, fname)
            try:
                code = open(fpath, "r", encoding="utf-8", errors="ignore").read(max_chars * 2)
                snippet = "\n".join(
                    line for line in code.splitlines()[:25]
                    if line.strip() and not line.strip().startswith(("#", "//", "*", "/*"))
                )[:max_chars]
                if snippet:
                    rel = os.path.relpath(fpath, repo_path).replace("\\", "/")
                    samples.append({"file": rel, "snippet": snippet})
            except Exception:
                pass
            if len(samples) >= max_files:
                break
        if len(samples) >= max_files:
            break

    return samples


def _collect_file_tree(repo_path: str) -> List[str]:
    files = []
    for root, dirs, _files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in _files:
            ext = Path(fname).suffix.lower()
            if ext in _CODE_EXT:
                fpath = os.path.join(root, fname)
                files.append(os.path.relpath(fpath, repo_path).replace("\\", "/"))
    return sorted(files)


def _call_groq_for_modules(
    file_tree:    List[str],
    code_samples: List[Dict[str, str]],
    repo_name:    str,
) -> Optional[Dict]:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return None

    samples_str = "\n".join(
        f"--- {s['file']} ---\n{s['snippet']}"
        for s in code_samples[:15]
    )
    files_str = "\n".join(file_tree[:60])

    prompt = f"""You are a senior software architect analyzing the repository: "{repo_name}".

Here is its file tree:
{files_str}

Here are code snippets from key files:
{samples_str}

Your task:
1. Identify all LOGICAL modules in this project (e.g., face_recognition_module, auth_module, attendance_module, camera_module, etc.)
   - Think about what the code DOES, not just folder names
   - Be specific to this project (face attendance → face_module, camera_module, embedding_module)
   - Generic modules (utils, helpers, config) only if they are significant
2. For each module, write a short description (1 sentence)
3. Identify REAL dependencies between modules (which module calls/imports which)

Return ONLY a valid JSON object in this exact format (no explanation, no markdown):
{{
  "modules": [
    {{"label": "auth_module",        "description": "Handles JWT login and registration"}},
    {{"label": "face_module",        "description": "Face encoding, comparison, liveness"}},
    {{"label": "camera_module",      "description": "Webcam streaming and frame capture"}},
    {{"label": "attendance_module",  "description": "Mark and retrieve attendance records"}},
    {{"label": "database_module",    "description": "SQLAlchemy models and DB connection"}}
  ],
  "dependencies": [
    {{"from": "attendance_module", "to": "face_module"}},
    {{"from": "attendance_module", "to": "database_module"}},
    {{"from": "face_module",       "to": "camera_module"}},
    {{"from": "api_module",        "to": "auth_module"}}
  ]
}}

Only include dependencies that are REAL (one module calls or imports another).
Module labels must end with _module.
"""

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
                "max_tokens":  1024,
            },
            timeout=LLM_TIMEOUT,
        )
        if resp.status_code == 200:
            raw   = resp.json()["choices"][0]["message"]["content"].strip()
            clean = re.sub(r"```(?:json)?|```", "", raw).strip()
            return json.loads(clean)
    except Exception as e:
        print(f"  [Tier 3 LLM] Error: {e}")
    return None


# ─────────────────────────────────────────────────────────────
# MAIN: Unified 3-Tier Module Discovery
# ─────────────────────────────────────────────────────────────

def _detect_modules_from_repo(repo_path: str, repo_name: str = "repo") -> Tuple[List[str], Dict]:
    print("  [Tier 1] Keyword scan …")
    t1_modules = _detect_modules_tier1(repo_path)
    print(f"           Found: {sorted(t1_modules)}")

    print("  [Tier 2] AST import graph …")
    file_graph, t2_import_modules = _build_import_graph_tier2(repo_path)
    t2_topo_modules = _infer_modules_from_import_graph(file_graph, repo_path)
    t2_modules      = t2_import_modules | t2_topo_modules
    print(f"           Found: {sorted(t2_modules)}")

    all_modules = t1_modules | t2_modules
    arch_graph  = _build_default_arch_graph(list(all_modules))

    print("  [Tier 3] LLM-based discovery …")
    file_tree    = _collect_file_tree(repo_path)
    code_samples = _collect_code_samples(repo_path)
    llm_result   = _call_groq_for_modules(file_tree, code_samples, repo_name)

    if llm_result and "modules" in llm_result:
        llm_labels = [
            m["label"] for m in llm_result["modules"]
            if isinstance(m.get("label"), str) and m["label"].endswith("_module")
        ]
        if llm_labels:
            print(f"           Found: {llm_labels}")
            all_modules = set(llm_labels) | all_modules

        if "dependencies" in llm_result:
            llm_graph: Dict[str, List[str]] = {}
            for dep in llm_result["dependencies"]:
                src = dep.get("from", "")
                tgt = dep.get("to", "")
                if src and tgt and src in all_modules and tgt in all_modules:
                    llm_graph.setdefault(src, [])
                    if tgt not in llm_graph[src]:
                        llm_graph[src].append(tgt)
            if llm_graph:
                arch_graph = llm_graph
                print(f"           Arch edges: {sum(len(v) for v in arch_graph.values())}")
    else:
        print("           LLM unavailable — using Tier 1+2 results")

    if not all_modules:
        print("  [Fallback] No modules detected — using defaults")
        all_modules = {"auth_module", "user_module", "api_module", "database_module"}
        arch_graph  = _build_default_arch_graph(list(all_modules))

    final_modules = sorted(all_modules)
    print(f"  ✓ Final modules ({len(final_modules)}): {final_modules}")
    return final_modules, arch_graph


# ─────────────────────────────────────────────────────────────
# Arch Graph Builder (Tier 1+2 fallback)
# ─────────────────────────────────────────────────────────────

def _build_default_arch_graph(modules: List[str]) -> Dict[str, List[str]]:
    graph: Dict[str, List[str]] = {}
    mset = set(modules)

    if "api_module" in mset:
        targets = [m for m in modules if m != "api_module"]
        if targets:
            graph["api_module"] = targets

    data_consumers = {
        "auth_module", "user_module", "task_module", "attendance_module",
        "notification_module", "payment_module", "report_module", "file_module",
        "face_module", "patient_module", "order_module", "inventory_module",
        "appointment_module",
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

    if "ml_module" in mset and "database_module" in mset:
        graph.setdefault("ml_module", [])
        if "database_module" not in graph["ml_module"]:
            graph["ml_module"].append("database_module")

    return graph


# ─────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────

def _clone_repo(repo_url: str) -> Optional[str]:
    tmp    = tempfile.mkdtemp(prefix="autoeval360_detect_")
    print(f"  Cloning {repo_url} → {tmp} …")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, tmp],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"  ✗ Clone failed: {result.stderr.strip()}")
        return None
    return tmp


def _parse_repo_url(repo_url: str) -> Tuple[str, str]:
    repo_url = repo_url.strip().rstrip("/")
    parts    = repo_url.rstrip(".git").split("/")
    if len(parts) >= 2:
        return parts[-2], parts[-1]
    return "unknown", "repo"


def _detect_tech_stack(repo_path: str) -> List[str]:
    tech = set()
    config_tech_map = {
        "requirements.txt":   "python",
        "setup.py":           "python",
        "pyproject.toml":     "python",
        "package.json":       "javascript",
        "tsconfig.json":      "typescript",
        "pom.xml":            "java",
        "build.gradle":       "java",
        "go.mod":             "go",
        "Cargo.toml":         "rust",
        "composer.json":      "php",
        "Gemfile":            "ruby",
        "docker-compose.yml": "docker",
        "Dockerfile":         "docker",
    }
    ext_tech_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "javascript", ".tsx": "typescript", ".java": "java",
        ".go": "go", ".rs": "rust", ".php": "php", ".rb": "ruby",
        ".cs": "csharp", ".cpp": "cpp", ".c": "c", ".kt": "kotlin",
    }
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            for cfg, t in config_tech_map.items():
                if fname.lower() == cfg.lower():
                    tech.add(t)
            ext = Path(fname).suffix.lower()
            if ext in ext_tech_map:
                tech.add(ext_tech_map[ext])
    return sorted(tech) if tech else ["python"]


def _derive_domain(modules: List[str], repo_name: str) -> str:
    module_set = set(modules)
    repo_low   = repo_name.lower()
    if "face_module" in module_set or "face" in repo_low:
        return "face_attendance_system"
    if "attendance_module" in module_set or "leave" in repo_low:
        return "attendance_management"
    if "payment_module" in module_set or "billing" in repo_low:
        return "fintech"
    if "websocket_module" in module_set or "chat" in repo_low:
        return "real_time_communication"
    if "report_module" in module_set or "analytics" in repo_low:
        return "analytics"
    if "file_module" in module_set or "storage" in repo_low:
        return "file_management"
    if "task_module" in module_set or "todo" in repo_low or "task" in repo_low:
        return "task_management"
    if "patient_module" in module_set or "doctor_module" in module_set:
        return "healthcare_system"
    if "inventory_module" in module_set or "order_module" in module_set:
        return "e_commerce"
    if "notification_module" in module_set:
        return "notification_service"
    if "auth_module" in module_set and "user_module" in module_set:
        return "web_application"
    return "software_project"


def _derive_objective(repo_name: str, domain: str, modules: List[str]) -> str:
    mod_str = ", ".join(m.replace("_module", "") for m in modules[:5])
    return (
        f"Evaluate the {repo_name} repository — a {domain.replace('_', ' ')} "
        f"project implementing: {mod_str}."
    )


# ─────────────────────────────────────────────────────────────
# CoordinatorAgent
# ─────────────────────────────────────────────────────────────

class CoordinatorAgent:
    def __init__(self, memory: SharedMemory):
        self.memory      = memory
        self.agents:     list = []
        self.wait_times: dict = {}
        self.ran:        set  = set()

    def register(self, *names):
        for n in names:
            self.agents.append(n)
            self.wait_times[n] = 0

    def select_next(self) -> Optional[str]:
        candidates = [a for a in self.agents if a not in self.ran]
        ready      = {a: self._score(a) for a in candidates if self._ready(a)}
        return max(ready, key=ready.get) if ready else None

    def mark_done(self, name: str):
        self.ran.add(name)

    def tick(self, running: str):
        for a in self.agents:
            if a != running:
                self.wait_times[a] = self.wait_times.get(a, 0) + 1

    def get_scores(self) -> dict:
        return {a: round(self._score(a), 4) for a in self.agents}

    def _score(self, name: str) -> float:
        dep     = 1.0 if self._ready(name) else 0.0
        wait    = min(self.wait_times.get(name, 0) / 60.0, 1.0)
        anomaly = self._anomaly_priority(name)
        return dep + wait + anomaly

    def _anomaly_priority(self, name: str) -> float:
        # Boost MentorAgent if progress is critically low
        if name == "MentorAgent" and 0 < self.memory.progress_score < 0.4:
            return 0.5
        return 0.0

    def _ready(self, name: str) -> bool:
        m = self.memory
        rules = {
            # RepositoryAgent needs repo identity + expected modules
            "RepositoryAgent": bool(
                m.repo_url
                and m.repo_owner
                and m.repo_name
                and m.expected_modules
                and m.architecture_graph
            ),
            # ProgressAgent needs RepositoryAgent outputs
            "ProgressAgent": bool(
                m.expected_modules
                and m.repository_modules
                and m.ast_features
                and m.dependency_graph
            ),
            # MentorAgent needs ProgressAgent outputs.
            # Does NOT require diagnosis_report — DiagnosisAgent is not used.
            # It synthesises its own risk analysis internally via its tools.
            "MentorAgent": bool(
                m.progress_score > 0
                and m.expected_modules
                and m.completed_modules is not None
                and m.remaining_modules is not None
            ),
        }
        return rules.get(name, True)


# ─────────────────────────────────────────────────────────────
# Agent registry
# ─────────────────────────────────────────────────────────────

_AGENT_MAP = {
    "RepositoryAgent": ("agents.repository_agent", "RepositoryAgent"),
    "ProgressAgent":   ("agents.progress_agent",   "ProgressAgent"),
    "MentorAgent":     ("agents.mentor_agent",      "MentorAgent"),
    # "DiagnosisAgent": ("agents.diagnosis_agent", "DiagnosisAgent"),
}


# ─────────────────────────────────────────────────────────────
# AutoEval360Crew
# ─────────────────────────────────────────────────────────────

class AutoEval360Crew:

    def __init__(
        self,
        repo_url:         str = "",
        api_key:          str = "",
        port:             int = 5001,
        webhook_base_url: str = "",
    ):
        self.memory           = SharedMemory()
        self.coordinator      = CoordinatorAgent(self.memory)
        self.api_key          = api_key or os.getenv("GROQ_API_KEY", "")
        self.repo_url         = repo_url.strip()
        self.port             = port
        self.webhook_base_url = (
            webhook_base_url
            or os.getenv("WEBHOOK_BASE_URL", "")
            or f"http://localhost:{port}"
        )
        # Register only the agents that are active
        self.coordinator.register(
            "RepositoryAgent",
            "ProgressAgent",
            "MentorAgent",
        )

    def _prepare_memory(self) -> Optional[str]:
        m        = self.memory
        repo_url = self.repo_url

        owner, name = _parse_repo_url(repo_url)
        m.log("Orchestrator", f"Preparing memory for {owner}/{name} …")

        tmp_path = _clone_repo(repo_url)
        if tmp_path:
            print(f"\n  Running 3-tier module discovery for {name} …")
            modules, arch_graph = _detect_modules_from_repo(tmp_path, name)
            m.log("Orchestrator", f"Discovered modules ({len(modules)}): {modules}")
            m.log("Orchestrator", f"Arch graph edges: {sum(len(v) for v in arch_graph.values())}")
        else:
            modules    = ["auth_module", "user_module", "api_module", "database_module"]
            arch_graph = _build_default_arch_graph(modules)
            m.log("Orchestrator", "Clone failed — using fallback modules")
            tmp_path = None

        tech_stack = _detect_tech_stack(tmp_path) if tmp_path else ["python"]
        domain     = _derive_domain(modules, name)
        objective  = _derive_objective(name, domain, modules)

        m.update("repo_url",           repo_url)
        m.update("repo_owner",         owner)
        m.update("repo_name",          name)
        m.update("webhook_base_url",   self.webhook_base_url)
        m.update("expected_modules",   modules)
        m.update("module_weights",     {mod: round(1.0 / len(modules), 3) for mod in modules})
        m.update("architecture_graph", arch_graph)
        m.update("technology_stack",   tech_stack)
        m.update("domain",             domain)
        m.update("project_objective",  objective)
        m.update("proposal_text",      "")
        m.update("pending_commits",    [])
        m.update("target_commit_sha",  "")
        m.update("target_filename",    "")
        m.update("reconstruction_mode", "content")
        m.update("repository_modules", [])
        m.update("ast_features",       {})
        m.update("dependency_graph",   {})
        m.update("commit_history",     [])

        # Pre-seed empty diagnosis_report so MentorAgent tools don't crash
        # when they call _get(memory, "diagnosis_report", {})
        m.update("diagnosis_report", {
            "architecture_deviation": False,
            "development_anomaly":    False,
            "complexity_risk":        False,
            "risk_score":             0.0,
        })

        m.log(
            "Orchestrator",
            f"Ready — {len(modules)} modules | "
            f"arch edges: {sum(len(v) for v in arch_graph.values())} | "
            f"tech: {tech_stack} | domain: {domain}",
        )
        return tmp_path

    def _get_agent_class(self, name: str):
        if name not in _AGENT_MAP:
            return None
        module_path, class_name = _AGENT_MAP[name]
        try:
            mod = importlib.import_module(module_path)
            return getattr(mod, class_name)
        except ImportError as e:
            self.memory.log("Orchestrator", f"Import error for {name}: {e}")
            return None

    def run(self) -> dict:
        print("\n" + "═" * 60)
        print("  AutoEval360 — GitHub Analysis + Progress Evaluation")
        print("═" * 60)

        if not self.repo_url:
            self.repo_url = input("\nEnter GitHub repository URL: ").strip()
            if not self.repo_url:
                print("No URL provided. Exiting.")
                sys.exit(1)

        self._prepare_memory()

        from agents.repository_agent import start_flask_server
        start_flask_server(self.memory, port=self.port)

        results   = {}
        max_iters = len(self.coordinator.agents) + 2   # small buffer for retries

        for _ in range(max_iters):
            selected = self.coordinator.select_next()
            if selected is None:
                self.memory.log("Coordinator", "No eligible agents — stopping.")
                break

            scores = self.coordinator.get_scores()
            self.memory.log(
                "Coordinator",
                f"Selected: {selected} (score={scores.get(selected, 0):.2f})",
            )

            agent_class = self._get_agent_class(selected)
            if agent_class is None:
                self.memory.log(
                    "Coordinator",
                    f"Agent '{selected}' not yet implemented — skipping.",
                )
                self.coordinator.mark_done(selected)
                self.coordinator.tick(selected)
                continue

            agent = agent_class(self.memory, self.api_key)
            try:
                 results = agent.run()
            except Exception as e:
                self.memory.log("Coordinator", f"{selected} failed: {e} — continuing")
                self.coordinator.mark_done(selected)
                self.coordinator.tick(selected)
                continue
            self.coordinator.mark_done(selected)
            self.coordinator.tick(selected)

        self._print_report(results)
        return results

    def _print_report(self, r: dict):
        m     = self.memory
        score = r.get("progress_score", m.progress_score or 0)
        bar   = "█" * int(score * 40) + "░" * (40 - int(score * 40))

        print(f"\n{'═' * 60}")
        print(f"  Progress Report — {m.domain}")
        print(f"{'═' * 60}")
        print(f"\n  Completion : {score:.1%}  [{bar}]")
        print(f"\n  Architecture Coverage (weighted) : {r.get('architecture_coverage', 0):.1%}  (×0.40)")
        print(f"  Jaccard Similarity               : {r.get('jaccard_similarity', 0):.1%}")
        print(f"  Code Structure Score             : {r.get('code_structure_score', 0):.1%}  (×0.25)")
        print(f"  Dependency Score                 : {r.get('dependency_score', 0):.1%}  (×0.20)")
        print(f"  Activity Score                   : {r.get('activity_score', 0):.1%}  (×0.15)")
        print(f"\n  Completed : {r.get('completed_modules', m.completed_modules)}")
        print(f"  Remaining : {r.get('remaining_modules', m.remaining_modules)}")
        print(f"\n  Status  : {r.get('development_status', m.development_status or '').upper()}")
        print(f"  Trend   : {r.get('trend', m.trend or '').upper()}")
        print(f"  Summary : {r.get('summary', m.summary or '')}")

        # Show mentor guidance if generated
        if m.mentor_guidance and m.mentor_guidance not in ("", "REPORT_COMPLETE", []):
            guidance = m.mentor_guidance
            if isinstance(guidance, list):
                guidance = "\n".join(str(g) for g in guidance)
            print(f"\n{'─' * 60}")
            print("  Mentor Guidance Preview (first 400 chars):")
            print(f"  {str(guidance)[:400]} …")

        # Show risk score if available
        if m.risk_score:
            print(f"\n  Risk Score : {m.risk_score:.4f}")

        print(f"\n{'═' * 60}")
        print(f"\n  Dashboard  →  open dashboard.html in your browser")
        print(f"  Evaluate   →  http://localhost:{self.port}/api/evaluate")
        print(f"  Modules    →  http://localhost:{self.port}/api/modules")
        print(f"  Dep graph  →  http://localhost:{self.port}/api/dep-graph")
        print(f"  Repos      →  http://localhost:{self.port}/api/repos")
        print(
            f"  Evolution  →  http://localhost:{self.port}/api/evolution/"
            f"{m.repo_owner}/{m.repo_name}"
        )
        print(f"\n{'═' * 60}")
        print("\nPress Ctrl+C to stop.\n")

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopped.")