"""
agents/repository_agent.py  —  AutoEval360
────────────────────────────────────────────
Flask endpoints (port 5001) — single server for everything
────────────────────────────────────────────────────────────
  GET  /api/health
  GET  /api/repos
  GET  /api/events/<owner>/<repo_name>
  GET  /api/all-events
  GET  /api/evolution/<owner>/<repo_name>
  GET  /api/commit/<owner>/<repo_name>/<sha>
  GET  /api/modules
  GET  /api/dep-graph
  GET  /api/evaluate                         ← ProgressAgent results
  GET  /api/proposal                         ← Proposal extraction results
  POST /api/submit-repo
  POST /api/analyse/<owner>/<repo_name>
  POST /api/upload-proposal                  ← Upload proposal document
  POST /webhook

Tool execution order:
  Tool 7 — Proposal Extraction Tool          (if proposal_file_path set)
  Tool 8 — Architecture Graph Builder Tool   (if proposal_file_path set)
  Tool 1 — Repository Registration Tool
  Tool 2 — Webhook Commit Processor Tool
  Tool 3 — Commit Evolution Analyzer Tool
  Tool 4 — File Reconstruction Tool
  Tool 5 — Code Structure & Dependency Graph Tool
  Tool 6 — Module Evaluation Tool
"""

import json
import os
import re
import shutil
import stat
import threading

from crewai import Agent, Crew, LLM, Task

os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"
os.environ["OTEL_SDK_DISABLED"]        = "true"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = "groq/llama-3.3-70b-versatile"


def _force_rmtree(path: str):
    def _handle_readonly(func, fpath, exc_info):
        try:
            os.chmod(fpath, stat.S_IWRITE)
            func(fpath)
        except Exception:
            pass
    if os.path.exists(path):
        shutil.rmtree(path, onerror=_handle_readonly)


class RepositoryAgent:

    def __init__(self, memory, api_key: str = ""):
        self.memory = memory
        key = api_key or GROQ_API_KEY

        from tools.repository_tools import (
            repository_registration_tool,
            webhook_commit_processor_tool,
            commit_evolution_analyzer_tool,
            file_reconstruction_tool,
            code_structure_dependency_graph_tool,
            module_evaluation_tool,
        )
        from tools.proposal_tools import (
            proposal_extraction_tool,
            architecture_graph_builder_tool,
        )

        self.llm = LLM(model=GROQ_MODEL, api_key=key)
        self.agent = Agent(
            role="Repository Monitoring, Proposal Intelligence, Code Structure & Module Evaluation Agent",
            goal=(
                "If a proposal document is provided, extract its structured content "
                "and build the architecture graph from it (Tools 7 & 8). "
                "Then register the GitHub repository, process push webhooks, "
                "analyze commit evolution, reconstruct file history, "
                "walk every code file to build the actual dependency graph, "
                "and evaluate each module's implementation quality — so that "
                "ProgressAgent can compute accurate, real-data-based scores."
            ),
            backstory=(
                "You are part of AutoEval360, a multi-agent evaluation system. "
                "You are the code archaeologist — you first understand what the "
                "student PLANNED (from their proposal), then dig into every file "
                "to map what was ACTUALLY built, measure how well each module is "
                "implemented, and produce the dependency graph + module metrics "
                "that ProgressAgent depends on to score the project."
            ),
            tools=[
                proposal_extraction_tool,
                architecture_graph_builder_tool,
                repository_registration_tool,
                webhook_commit_processor_tool,
                commit_evolution_analyzer_tool,
                file_reconstruction_tool,
                code_structure_dependency_graph_tool,
                module_evaluation_tool,
            ],
            llm=self.llm,
            verbose=True,
        )

    def run(self) -> dict:
        self.memory.log("RepositoryAgent", "Running direct Python fallback (up to 8 steps)...")
        parsed = self._fallback()
        self._write_to_memory(parsed)

        csr = parsed.get("code_structure_result", {})
        mer = parsed.get("module_evaluation_result", {})
        pgr = parsed.get("proposal_graph_result", {})

        self.memory.log(
            "RepositoryAgent",
            f"Done — "
            f"proposal_source={pgr.get('source', 'none')} | "
            f"pattern={parsed.get('evolution_report', {}).get('development_pattern', {}).get('pattern', '?')} | "
            f"modules={csr.get('detected_modules', [])} | "
            f"dep_coverage={csr.get('dependency_coverage', 0):.1%} | "
            f"code_score={mer.get('overall_code_structure_score', 0):.1%}"
        )
        return parsed

    def _write_to_memory(self, parsed: dict):
        # ── Write proposal intelligence outputs first ─────────
        pgr = parsed.get("proposal_extraction_result", {})
        if pgr and not pgr.get("error"):
            self.memory.update("extracted_proposal", pgr)

        graph_result = parsed.get("proposal_graph_result", {})
        if graph_result and not graph_result.get("error"):
            # These become the ground truth for the whole pipeline
            if graph_result.get("expected_modules"):
                self.memory.update("proposal_modules",             graph_result["expected_modules"])
                self.memory.update("proposal_graph",               graph_result["architecture_graph"])
                self.memory.update("proposal_module_descriptions", graph_result.get("module_descriptions", {}))
                self.memory.update("proposal_source",              graph_result.get("source", ""))

                # ── Override expected_modules & architecture_graph ──
                # with the proposal-derived versions so Tools 5 & 6
                # compare actual code against what was planned.
                self.memory.update("expected_modules",   graph_result["expected_modules"])
                self.memory.update("architecture_graph", graph_result["architecture_graph"])
                self.memory.log(
                    "RepositoryAgent",
                    f"Proposal graph applied — "
                    f"{len(graph_result['expected_modules'])} modules, "
                    f"source={graph_result.get('source','?')}"
                )

        # ── Write standard repository agent outputs ───────────
        for field in [
            "repo_registration_status", "webhook_processing_result",
            "evolution_report", "file_reconstruction_result",
            "code_structure_result", "module_evaluation_result",
        ]:
            if field in parsed:
                self.memory.update(field, parsed[field])

        csr = parsed.get("code_structure_result", {})
        if csr.get("detected_modules"):
            self.memory.update("repository_modules", csr["detected_modules"])
        if csr.get("actual_dependency_graph"):
            self.memory.update("dependency_graph", csr["actual_dependency_graph"])

        mer = parsed.get("module_evaluation_result", {})
        if mer.get("ast_features"):
            self.memory.update("ast_features", mer["ast_features"])

    def _fallback(self) -> dict:
        from tools.repository_tools import (
            repository_registration_tool,
            webhook_commit_processor_tool,
            commit_evolution_analyzer_tool,
            file_reconstruction_tool,
            code_structure_dependency_graph_tool,
            module_evaluation_tool,
        )
        from tools.proposal_tools import (
            proposal_extraction_tool,
            architecture_graph_builder_tool,
        )

        m           = self.memory
        result: dict = {}

        # ── Tool 7 & 8: Proposal Intelligence (optional) ──────
        proposal_extraction_result = {}
        proposal_graph_result      = {}

        if m.proposal_file_path and os.path.exists(m.proposal_file_path):
            self.memory.log("RepositoryAgent", f"Tool 7 (proposal extraction) starting — {m.proposal_file_path}")
            try:
                extract_raw = proposal_extraction_tool.run(
                    json.dumps({"file_path": m.proposal_file_path})
                )
                proposal_extraction_result = json.loads(extract_raw)
                self.memory.log(
                    "RepositoryAgent",
                    f"Tool 7 complete — "
                    f"title='{proposal_extraction_result.get('project_title', '?')}' | "
                    f"raw_modules={len(proposal_extraction_result.get('modules', []))}"
                )
            except Exception as e:
                self.memory.log("RepositoryAgent", f"Tool 7 FAILED: {e}")
                proposal_extraction_result = {"error": str(e)}

            if not proposal_extraction_result.get("error"):
                self.memory.log("RepositoryAgent", "Tool 8 (architecture graph builder) starting...")
                try:
                    graph_raw = architecture_graph_builder_tool.run(
                        json.dumps({
                            "proposal_data": proposal_extraction_result,
                            "repo_name":     m.repo_name or "project",
                        })
                    )
                    proposal_graph_result = json.loads(graph_raw)
                    self.memory.log(
                        "RepositoryAgent",
                        f"Tool 8 complete — "
                        f"modules={proposal_graph_result.get('expected_modules', [])} | "
                        f"source={proposal_graph_result.get('source', '?')}"
                    )
                except Exception as e:
                    self.memory.log("RepositoryAgent", f"Tool 8 FAILED: {e}")
                    proposal_graph_result = {"error": str(e)}

            # ── Apply proposal graph to memory immediately ──
            # so that Tools 5 & 6 use proposal-derived modules
            if (
                proposal_graph_result
                and not proposal_graph_result.get("error")
                and proposal_graph_result.get("expected_modules")
            ):
                m.expected_modules   = proposal_graph_result["expected_modules"]
                m.architecture_graph = proposal_graph_result["architecture_graph"]
                self.memory.log(
                    "RepositoryAgent",
                    f"Memory updated with proposal graph — {len(m.expected_modules)} modules"
                )
        else:
            if m.proposal_file_path:
                self.memory.log(
                    "RepositoryAgent",
                    f"Tool 7 SKIPPED — file not found: {m.proposal_file_path}"
                )
            else:
                self.memory.log(
                    "RepositoryAgent",
                    "Tool 7 & 8 SKIPPED — no proposal_file_path set (using orchestrator-detected modules)"
                )

        result["proposal_extraction_result"] = proposal_extraction_result
        result["proposal_graph_result"]      = proposal_graph_result

        # ── Tool 1: Repository Registration ───────────────────
        reg_raw = repository_registration_tool.run(
            json.dumps({"repo_url": m.repo_url, "webhook_base_url": m.webhook_base_url})
        )
        self.memory.log("RepositoryAgent", "Tool 1 (registration) complete")
        result["repo_registration_status"] = json.loads(reg_raw)

        # ── Tool 2: Webhook Commit Processor ──────────────────
        proc_raw = webhook_commit_processor_tool.run(
            json.dumps({"owner": m.repo_owner, "repo_name": m.repo_name, "commits": m.pending_commits})
        )
        self.memory.log("RepositoryAgent", "Tool 2 (webhook processor) complete")
        result["webhook_processing_result"] = json.loads(proc_raw)

        # ── Tool 3: Commit Evolution Analyzer ─────────────────
        evo_raw = commit_evolution_analyzer_tool.run(
            json.dumps({"owner": m.repo_owner, "repo_name": m.repo_name})
        )
        self.memory.log("RepositoryAgent", "Tool 3 (evolution analyzer) complete")
        result["evolution_report"] = json.loads(evo_raw)

        # ── Tool 4: File Reconstruction ───────────────────────
        recon_raw = file_reconstruction_tool.run(
            json.dumps({
                "owner":      m.repo_owner,
                "repo_name":  m.repo_name,
                "commit_sha": m.target_commit_sha,
                "filename":   m.target_filename,
                "mode":       m.reconstruction_mode,
            })
        )
        self.memory.log("RepositoryAgent", "Tool 4 (file reconstruction) complete")
        result["file_reconstruction_result"] = json.loads(recon_raw)

        # ── Tool 5: Code Structure & Dependency Graph ──────────
        output_path = os.path.abspath(
            os.path.join("analysis_outputs", f"{m.repo_name or 'repo'}_analysis.json")
        )
        self.memory.log("RepositoryAgent", "Tool 5 (code structure + dep graph) starting...")
        code_raw  = code_structure_dependency_graph_tool.run(
            json.dumps({
                "repo_url":           m.repo_url,
                "expected_modules":   m.expected_modules,
                "architecture_graph": m.architecture_graph,
                "output_path":        output_path,
            })
        )
        code_data = json.loads(code_raw)
        result["code_structure_result"] = code_data

        if "error" in code_data:
            self.memory.log("RepositoryAgent", f"Tool 5 FAILED: {code_data['error']} — skipping Tool 6")
            result["module_evaluation_result"] = {
                "error": f"Skipped — Tool 5 failed: {code_data['error']}"
            }
            return result

        repo_root = code_data.get("repo_root", "")
        if not repo_root or not os.path.isdir(repo_root):
            self.memory.log("RepositoryAgent", f"Tool 5 invalid repo_root '{repo_root}' — skipping Tool 6")
            result["module_evaluation_result"] = {
                "error": f"Skipped — invalid repo_root: '{repo_root}'"
            }
            return result

        self.memory.log("RepositoryAgent", f"Tool 5 complete — repo_root={repo_root}")

        # ── Tool 6: Module Evaluation ──────────────────────────
        self.memory.log("RepositoryAgent", "Tool 6 (module evaluation) starting...")
        eval_raw = module_evaluation_tool.run(
            json.dumps({
                "repo_root":        repo_root,
                "expected_modules": m.expected_modules,
                "complexity_threshold": 4,
            })
        )
        self.memory.log("RepositoryAgent", "Tool 6 (module evaluation) complete")
        result["module_evaluation_result"] = json.loads(eval_raw)

        return result


# ══════════════════════════════════════════════════════════════
#  Flask REST API  (port 5001) — single server
# ══════════════════════════════════════════════════════════════

def start_flask_server(memory, port: int = 5001):
    try:
        from flask import Flask, jsonify, request
        from flask_cors import CORS
    except ImportError:
        print("flask / flask-cors not installed. Run: pip install flask flask-cors")
        return

    from tools.repository_tools import (
        _load_repos,
        _load_commit_history,
        _load_commit_by_sha,
        _verify_signature,
        repository_registration_tool,
        webhook_commit_processor_tool,
        commit_evolution_analyzer_tool,
        code_structure_dependency_graph_tool,
        module_evaluation_tool,
    )
    from tools.proposal_tools import (
        proposal_extraction_tool,
        architecture_graph_builder_tool,
    )

    # Import _compute_all from progress_agent — reads SharedMemory
    # after ProgressAgent has written scores to it
    from agents.progress_agent import _compute_all

    def _default_modules_for(repo_url: str) -> list:
        if memory.repo_url == repo_url and memory.expected_modules:
            return memory.expected_modules
        return ["auth_module", "user_module", "api_module", "database_module",
                "task_module", "notification_module", "frontend_module"]

    def _run_analysis(owner, repo_name, repo_url, expected_modules, architecture_graph):
        import subprocess as _sp
        output_path = os.path.abspath(os.path.join("analysis_outputs", f"{repo_name}_analysis.json"))
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        clone_dir = os.path.abspath(f"_repo_clone_{owner}_{repo_name}")
        _force_rmtree(clone_dir)

        memory.log("Flask", f"Cloning {repo_url} → {clone_dir}")
        res = _sp.run(
            ["git", "clone", "--depth", "1", repo_url, clone_dir],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed: {res.stderr.strip()}")

        code_raw  = code_structure_dependency_graph_tool.run(
            json.dumps({
                "repo_url":           clone_dir,
                "expected_modules":   expected_modules,
                "architecture_graph": architecture_graph,
                "output_path":        output_path,
            })
        )
        code_data = json.loads(code_raw)
        if "error" in code_data:
            raise RuntimeError(code_data["error"])

        repo_root = code_data.get("repo_root", clone_dir)
        if not os.path.isdir(repo_root):
            repo_root = clone_dir

        eval_raw  = module_evaluation_tool.run(
            json.dumps({
                "repo_root":            repo_root,
                "expected_modules":     expected_modules,
                "complexity_threshold": 4,
            })
        )
        eval_data = json.loads(eval_raw)

        memory.update("code_structure_result",    code_data)
        memory.update("module_evaluation_result", eval_data)
        memory.update("repository_modules",  code_data.get("detected_modules",        []))
        memory.update("dependency_graph",    code_data.get("actual_dependency_graph", {}))
        memory.update("ast_features",        eval_data.get("ast_features",            {}))
        return {"code_structure_result": code_data, "module_evaluation_result": eval_data}

    def _run_proposal_analysis(file_path: str, repo_name: str = "project"):
        """Run Tools 7 + 8 in a background thread; update memory when done."""
        extract_raw = proposal_extraction_tool.run(
            json.dumps({"file_path": file_path})
        )
        proposal_data = json.loads(extract_raw)
        if proposal_data.get("error"):
            raise RuntimeError(f"Extraction failed: {proposal_data['error']}")

        graph_raw = architecture_graph_builder_tool.run(
            json.dumps({"proposal_data": proposal_data, "repo_name": repo_name})
        )
        graph_data = json.loads(graph_raw)

        memory.update("extracted_proposal",           proposal_data)
        memory.update("proposal_file_path",           file_path)

        if not graph_data.get("error") and graph_data.get("expected_modules"):
            memory.update("proposal_modules",             graph_data["expected_modules"])
            memory.update("proposal_graph",               graph_data["architecture_graph"])
            memory.update("proposal_module_descriptions", graph_data.get("module_descriptions", {}))
            memory.update("proposal_source",              graph_data.get("source", ""))
            # Override the ground-truth used by Tools 5 & 6
            memory.update("expected_modules",   graph_data["expected_modules"])
            memory.update("architecture_graph", graph_data["architecture_graph"])

        return {"proposal_data": proposal_data, "graph_data": graph_data}

    WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")
    flask_app      = Flask("AutoEval360")
    CORS(flask_app)

    # ── /api/health ──────────────────────────────────────────
    @flask_app.route("/api/health")
    def health():
        return jsonify({"status": "ok", "service": "AutoEval360", "port": port})

    # ── /api/evaluate  ← ProgressAgent results ───────────────
    @flask_app.route("/api/evaluate")
    def evaluate():
        return jsonify(_compute_all(memory))

    # ── /api/repository ──────────────────────────────────────
    @flask_app.route("/api/repository")
    def repository():
        return jsonify(_compute_all(memory)["repository"])

    # ── /api/ast ─────────────────────────────────────────────
    @flask_app.route("/api/ast")
    def ast_endpoint():
        return jsonify(_compute_all(memory)["ast"])

    # ── /api/dependency ──────────────────────────────────────
    @flask_app.route("/api/dependency")
    def dependency():
        return jsonify(_compute_all(memory)["dependency"])

    # ── /api/commits ─────────────────────────────────────────
    @flask_app.route("/api/commits")
    def commits_endpoint():
        return jsonify(_compute_all(memory)["commit"])

    # ── /api/proposal ← Proposal intelligence results ────────  NEW
    @flask_app.route("/api/proposal")
    def get_proposal():
        return jsonify({
            "project_title":          getattr(memory, "extracted_proposal", {}).get("project_title", ""),
            "objectives":             getattr(memory, "extracted_proposal", {}).get("objectives",    []),
            "technology_stack":       getattr(memory, "extracted_proposal", {}).get("technology_stack", []),
            "raw_modules_mentioned":  getattr(memory, "extracted_proposal", {}).get("modules",       []),
            "proposal_modules":       getattr(memory, "proposal_modules",             []),
            "proposal_graph":         getattr(memory, "proposal_graph",               {}),
            "module_descriptions":    getattr(memory, "proposal_module_descriptions", {}),
            "source":                 getattr(memory, "proposal_source",              "none"),
            "file_path":              getattr(memory, "proposal_file_path",           ""),
            "ready":                  bool(getattr(memory, "proposal_modules", [])),
        })

    # ── /api/upload-proposal  ← multipart file upload ────────  NEW
    @flask_app.route("/api/upload-proposal", methods=["POST"])
    def upload_proposal():
        """
        Accept a proposal file (PDF / DOCX / PPTX) via multipart upload.
        Saves it to proposals/ folder, then runs Tools 7 & 8 in background.

        Form fields:
          - file      : the proposal document (required)
          - repo_name : repository name for context (optional)
        """
        if "file" not in request.files:
            return jsonify({"error": "No file provided. Send 'file' as multipart form data."}), 400

        f         = request.files["file"]
        repo_name = request.form.get("repo_name", memory.repo_name or "project")

        # Validate extension
        filename = f.filename or "proposal"
        ext      = os.path.splitext(filename)[1].lower()
        if ext not in (".pdf", ".docx", ".doc", ".pptx", ".ppt", ".txt"):
            return jsonify({
                "error": f"Unsupported file type '{ext}'. Supported: PDF, DOCX, PPTX, TXT"
            }), 400

        # Save file
        proposals_dir = os.path.abspath("proposals")
        os.makedirs(proposals_dir, exist_ok=True)
        save_path = os.path.join(proposals_dir, f"{repo_name}_proposal{ext}")
        f.save(save_path)
        memory.log("Flask", f"Proposal saved → {save_path}")

        # Run Tools 7 & 8 in background
        def _bg():
            try:
                result = _run_proposal_analysis(save_path, repo_name)
                memory.log(
                    "Flask",
                    f"Proposal analysis complete — "
                    f"modules={result['graph_data'].get('expected_modules', [])} | "
                    f"source={result['graph_data'].get('source', '?')}"
                )
            except Exception as exc:
                memory.log("Flask", f"Proposal analysis failed: {exc}")

        threading.Thread(target=_bg, daemon=True).start()

        return jsonify({
            "status":    "proposal_uploaded",
            "file_path": save_path,
            "message":   "Tools 7 & 8 running in background. Poll /api/proposal for results.",
        }), 202

    # ── /api/repos ───────────────────────────────────────────
    @flask_app.route("/api/repos")
    def get_repos():
        repos = _load_repos()
        return jsonify([
            {"id": idx, "repo_url": data["repo_url"], "owner": data["owner"],
             "repo_name": data["repo_name"], "webhook_active": True, "created_at": data["created_at"]}
            for idx, (_, data) in enumerate(repos.items())
        ])

    # ── /api/submit-repo ─────────────────────────────────────
    @flask_app.route("/api/submit-repo", methods=["POST"])
    def submit_repo():
        data             = request.json or {}
        repo_url         = data.get("repo_url", "").strip()
        webhook_base_url = data.get("webhook_base_url", request.host_url.rstrip("/"))
        if not repo_url:
            return jsonify({"error": "repo_url is required"}), 400
        result = json.loads(
            repository_registration_tool.run(
                json.dumps({"repo_url": repo_url, "webhook_base_url": webhook_base_url})
            )
        )
        if "error" in result:
            return jsonify({"error": result["error"]}), 400
        return jsonify({"message": "Repository registered", **result})

    # ── /api/analyse/<owner>/<repo_name> ─────────────────────
    @flask_app.route("/api/analyse/<owner>/<repo_name>", methods=["POST"])
    def trigger_analysis(owner, repo_name):
        repos    = _load_repos()
        repo_key = f"{owner}/{repo_name}"
        if repo_key not in repos:
            return jsonify({"error": f"Repo '{repo_key}' is not registered"}), 404

        repo_url           = repos[repo_key]["repo_url"]
        body               = request.json or {}
        expected_modules   = body.get("expected_modules")   or _default_modules_for(repo_url)
        architecture_graph = body.get("architecture_graph") or getattr(memory, "architecture_graph", {})

        def _bg():
            try:
                _run_analysis(owner, repo_name, repo_url, expected_modules, architecture_graph)
                memory.log("Flask", f"Analysis complete for {repo_key}")
            except Exception as exc:
                memory.log("Flask", f"Analysis failed for {repo_key}: {exc}")

        threading.Thread(target=_bg, daemon=True).start()
        return jsonify({
            "status":  "analysis_started",
            "repo":    repo_key,
            "message": "Tools 5 & 6 running in background",
        }), 202

    # ── /webhook ─────────────────────────────────────────────
    @flask_app.route("/webhook", methods=["POST"])
    def github_webhook():
        raw_body  = request.get_data()
        signature = request.headers.get("X-Hub-Signature-256", "")
        if WEBHOOK_SECRET:
            if not signature or not _verify_signature(raw_body, signature, WEBHOOK_SECRET):
                return "", 401
        payload    = request.get_json(silent=True)
        event_type = request.headers.get("X-GitHub-Event")
        if not payload or event_type != "push":
            return "", 200
        full_name = payload.get("repository", {}).get("full_name", "")
        if not full_name or "/" not in full_name:
            return "", 200
        owner, repo_name = full_name.split("/")
        commits          = payload.get("commits", [])
        result = json.loads(
            webhook_commit_processor_tool.run(
                json.dumps({"owner": owner, "repo_name": repo_name, "commits": commits})
            )
        )
        memory.log(
            "RepositoryAgent-Webhook",
            f"Processed {result.get('processed_count', 0)} commits for {owner}/{repo_name}"
        )
        return "", 200

    # ── /api/events/<owner>/<repo_name> ──────────────────────
    @flask_app.route("/api/events/<owner>/<repo_name>")
    def get_events(owner, repo_name):
        commits = _load_commit_history(owner, repo_name)
        return jsonify([
            {
                "commit_sha":      c["commit_sha"],
                "parent_sha":      c.get("parent_sha"),
                "event_type":      c["event"]["type"],
                "description":     c["event"]["description"],
                "files_changed":   c["event"]["files_changed"],
                "total_additions": c["event"].get("total_additions", 0),
                "total_deletions": c["event"].get("total_deletions", 0),
                "timestamp":       c["timestamp"],
                "message":         c.get("message", ""),
                "author":          c.get("author", {}),
            }
            for c in commits[:50]
        ])

    # ── /api/all-events ──────────────────────────────────────
    @flask_app.route("/api/all-events")
    def get_all_events():
        repos      = _load_repos()
        all_events = []
        for _, repo_data in repos.items():
            owner     = repo_data["owner"]
            repo_name = repo_data["repo_name"]
            for c in _load_commit_history(owner, repo_name):
                all_events.append({
                    "commit_sha":      c["commit_sha"],
                    "parent_sha":      c.get("parent_sha"),
                    "event_type":      c["event"]["type"],
                    "description":     c["event"]["description"],
                    "files_changed":   c["event"]["files_changed"],
                    "total_additions": c["event"].get("total_additions", 0),
                    "total_deletions": c["event"].get("total_deletions", 0),
                    "timestamp":       c["timestamp"],
                    "repo_name":       repo_name,
                    "owner":           owner,
                })
        all_events.sort(key=lambda x: x["timestamp"], reverse=True)
        return jsonify(all_events[:100])

    # ── /api/evolution/<owner>/<repo_name> ───────────────────
    @flask_app.route("/api/evolution/<owner>/<repo_name>")
    def get_evolution(owner, repo_name):
        result = json.loads(
            commit_evolution_analyzer_tool.run(
                json.dumps({"owner": owner, "repo_name": repo_name})
            )
        )
        return jsonify(result)

    # ── /api/commit/<owner>/<repo_name>/<sha> ────────────────
    @flask_app.route("/api/commit/<owner>/<repo_name>/<sha>")
    def get_commit_detail(owner, repo_name, sha):
        commit = _load_commit_by_sha(owner, repo_name, sha)
        if not commit:
            return jsonify({"error": "Commit not found"}), 404
        return jsonify(commit)

    # ── /api/modules ─────────────────────────────────────────
    @flask_app.route("/api/modules")
    def get_modules():
        csr = getattr(memory, "code_structure_result",    {}) or {}
        mer = getattr(memory, "module_evaluation_result", {}) or {}
        return jsonify({
            "ast_features":                 mer.get("ast_features",                {}),
            "module_scores":                mer.get("module_scores",                {}),
            "overall_code_structure_score": mer.get("overall_code_structure_score", 0),
            "fully_implemented":            mer.get("fully_implemented",            0),
            "partially_implemented":        mer.get("partially_implemented",        0),
            "stub_or_empty":                mer.get("stub_or_empty",               0),
            "repository_modules":           csr.get("detected_modules",            []),
            "missing_modules":              csr.get("missing_modules",             []),
            "unexpected_modules":           csr.get("unexpected_modules",           []),
            "dependency_graph":             csr.get("actual_dependency_graph",      {}),
            "dependency_coverage":          csr.get("dependency_coverage",          0),
            "matched_edges":                csr.get("matched_edges",               []),
            "missing_edges":                csr.get("missing_edges",               []),
            "missing_connections":          csr.get("missing_connections",          {}),
            "files_analyzed":               csr.get("files_analyzed",               0),
            "total_functions":              csr.get("total_functions",              0),
            "files_by_language":            csr.get("files_by_language",            {}),
            "module_file_map":              csr.get("module_file_map",              {}),
            "mapping_stats":                csr.get("mapping_stats",                {}),
            # Proposal ground-truth for comparison
            "proposal_modules":             getattr(memory, "proposal_modules",     []),
            "proposal_graph":               getattr(memory, "proposal_graph",       {}),
            "proposal_source":              getattr(memory, "proposal_source",      "none"),
            "ready": bool(mer.get("ast_features")),
        })

    # ── /api/dep-graph ───────────────────────────────────────
    @flask_app.route("/api/dep-graph")
    def get_dep_graph():
        csr = getattr(memory, "code_structure_result", {}) or {}
        return jsonify({
            "dependency_graph":    csr.get("actual_dependency_graph", {}),
            "repository_modules":  csr.get("detected_modules",        []),
            "dependency_coverage": csr.get("dependency_coverage",      0),
            "matched_edges":       csr.get("matched_edges",           []),
            "missing_edges":       csr.get("missing_edges",           []),
            "missing_connections": csr.get("missing_connections",      {}),
            "mapping_stats":       csr.get("mapping_stats",            {}),
            # Proposal comparison
            "proposal_graph":      getattr(memory, "proposal_graph",   {}),
            "proposal_modules":    getattr(memory, "proposal_modules",  []),
        })

    # ── /api/mentor ──────────────────────────────────────────
    @flask_app.route("/api/mentor")
    def get_mentor():
        return jsonify({
            "mentor_guidance": getattr(memory, "mentor_guidance", ""),
            "risk_score":      getattr(memory, "risk_score", 0.0),
        })

    # ── /api/logs ────────────────────────────────────────────
    @flask_app.route("/api/logs")
    def get_logs():
        return jsonify({"logs": memory.get_logs()})

    # ── Start ─────────────────────────────────────────────────
    print(f"\nAutoEval360 API → http://localhost:{port}")
    print(f"  GET  /api/health")
    print(f"  GET  /api/evaluate       ← progress scores")
    print(f"  GET  /api/modules        ← module evaluation")
    print(f"  GET  /api/dep-graph      ← dependency graph")
    print(f"  GET  /api/proposal       ← proposal intelligence")
    print(f"  GET  /api/repos")
    print(f"  GET  /api/all-events")
    print(f"  GET  /api/evolution/<owner>/<repo>")
    print(f"  POST /api/submit-repo")
    print(f"  POST /api/analyse/<owner>/<repo>")
    print(f"  POST /api/upload-proposal  ← upload PDF/DOCX/PPTX")
    print(f"  POST /webhook")
    print(f"  GET  /api/mentor         ← mentor guidance + risk score")
    print(f"  GET  /api/logs           ← agent execution logs")

    t = threading.Thread(
        target=lambda: flask_app.run(debug=False, port=port, use_reloader=False),
        daemon=True,
    )
    t.start()
    return t