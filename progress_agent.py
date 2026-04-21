"""
agents/progress_agent.py  —  AutoEval360
─────────────────────────────────────────
ProgressAgent runs AFTER RepositoryAgent.
It reads repository_modules, ast_features, dependency_graph,
and evolution_report from SharedMemory (written by RepositoryAgent),
computes weighted progress scores, and writes results back.

Flask server removed — single server lives in repository_agent.py.
_compute_all() is imported by repository_agent for /api/evaluate.
"""

import json
import math
import os
import re
from collections import defaultdict
from crewai import Agent, Task, Crew, LLM

os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"
os.environ["OTEL_SDK_DISABLED"]        = "true"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = "groq/llama-3.3-70b-versatile"

WEIGHTS = {
    "architecture_coverage": 0.40,
    "code_structure_score":  0.25,
    "dependency_score":      0.20,
    "activity_score":        0.15,
}


# ─────────────────────────────────────────────────────────────
# commit_history derivation
# ─────────────────────────────────────────────────────────────

def _derive_commit_history(memory) -> list:
    """
    Build {"date": str, "commits": int} list for the activity scorer.

    Priority:
      1. memory.commit_history  — already correct shape (set manually)
      2. memory.evolution_report["timeline"]  — written by RepositoryAgent
         Tool 3 at startup. Groups timeline entries by date.
      3. Read directly from disk  — handles webhooks that arrived AFTER
         startup. Tool 2 saves each commit as a JSON file in
         commit_history/<owner>_<repo_name>/. This always reflects the
         latest state regardless of when SharedMemory was last updated.
      4. Single zero-entry fallback — prevents crash, gives 0 activity score.
    """
    # Priority 1: already populated (e.g. static demo run)
    if memory.commit_history:
        return memory.commit_history

    # Priority 2: derive from evolution_report timeline (set at startup)
    timeline = (memory.evolution_report or {}).get("timeline", [])
    if timeline:
        counts: dict = defaultdict(int)
        for entry in timeline:
            ts   = entry.get("timestamp", "")
            date = ts[:10] if ts else "unknown"
            counts[date] += 1
        result = [{"date": d, "commits": c} for d, c in sorted(counts.items())]
        if result:
            return result

    # Priority 3: read directly from disk — catches commits that arrived
    # via webhook AFTER the evolution_report was generated at startup
    try:
        from tools.repository_tools import _load_commit_history
        owner     = getattr(memory, "repo_owner", "")
        repo_name = getattr(memory, "repo_name",  "")
        if owner and repo_name:
            disk_commits = _load_commit_history(owner, repo_name)
            if disk_commits:
                counts2: dict = defaultdict(int)
                for commit in disk_commits:
                    ts   = commit.get("timestamp", "")
                    date = ts[:10] if ts else "unknown"
                    counts2[date] += 1
                result2 = [
                    {"date": d, "commits": c}
                    for d, c in sorted(counts2.items())
                ]
                if result2:
                    return result2
    except Exception:
        pass

    # Priority 4: safe fallback
    memory.log("ProgressAgent", "WARNING: no commit data — activity score will be 0")
    return [{"date": "2000-01-01", "commits": 0}]


# ─────────────────────────────────────────────────────────────
# ProgressAgent
# ─────────────────────────────────────────────────────────────

class ProgressAgent:
    def __init__(self, memory, api_key: str = ""):
        self.memory = memory
        key = api_key or GROQ_API_KEY

        from tools.progress_tools import (
            repository_scanner_tool,
            ast_complexity_analyzer_tool,
            dependency_graph_tool,
            commit_activity_tool,
        )

        self.llm = LLM(model=GROQ_MODEL, api_key=key)
        self.agent = Agent(
            role="Project Progress Evaluation Agent",
            goal=(
                "Estimate student project completion by invoking all 4 analysis "
                "tools in order and computing a weighted progress score."
            ),
            backstory=(
                "You are part of AutoEval360, a multi-agent system that helps "
                "faculty monitor student software projects. You evaluate "
                "domain-specific semantic modules and compute the weighted score."
            ),
            tools=[
                repository_scanner_tool,
                ast_complexity_analyzer_tool,
                dependency_graph_tool,
                commit_activity_tool,
            ],
            llm=self.llm,
            verbose=True,
        )

    def _build_task(self) -> Task:
        m              = self.memory
        commit_history = _derive_commit_history(m)

        tool1_input = json.dumps({
            "expected_modules":   m.expected_modules,
            "repository_modules": m.repository_modules,
            "module_weights":     m.module_weights,
        })
        tool2_input = json.dumps({
            "ast_features":        m.ast_features,
            "complexity_threshold": 4,
        })
        tool3_input = json.dumps({
            "expected_graph": m.architecture_graph,
            "actual_graph":   m.dependency_graph,
        })
        tool4_input = json.dumps({
            "commit_history": commit_history,
            "alpha":          0.3,
        })

        description = f"""
You are evaluating a student project.
Domain    : {m.domain}
Objective : {m.project_objective}
Tech Stack: {", ".join(m.technology_stack)}

Run EACH tool below IN ORDER. Pass the input string EXACTLY as shown.

STEP 1 — Call tool: Repository Scanner Tool
Input string: {tool1_input}
Use "weighted_coverage" from this result as architecture_coverage.

STEP 2 — Call tool: AST Complexity Analyzer Tool
Input string: {tool2_input}

STEP 3 — Call tool: Dependency Graph Tool
Input string: {tool3_input}

STEP 4 — Call tool: Commit Activity Analyzer Tool
Input string: {tool4_input}

FINAL STEP — Compute:
progress_score = 0.40 × architecture_coverage
               + 0.25 × code_structure_score
               + 0.20 × dependency_score
               + 0.15 × activity_score

Return ONLY valid JSON with EXACTLY these keys:
{{
  "architecture_coverage": <float>,
  "jaccard_similarity":     <float>,
  "code_structure_score":   <float>,
  "dependency_score":       <float>,
  "activity_score":         <float>,
  "progress_score":         <float>,
  "completed_modules":      [],
  "remaining_modules":      [],
  "missing_connections":    {{}},
  "development_status":     "",
  "trend":                  "",
  "summary":                ""
}}
"""
        return Task(
            description=description,
            agent=self.agent,
            expected_output="A valid JSON object with all progress evaluation fields.",
        )

    def run(self) -> dict:
        self.memory.log("ProgressAgent", f"Starting evaluation with {GROQ_MODEL}...")
        parsed = None
        try:
            crew   = Crew(agents=[self.agent], tasks=[self._build_task()], verbose=True)
            result = crew.kickoff()
            parsed = self._parse_output(str(result))
        except Exception as e:
            self.memory.log("ProgressAgent", f"LLM/Crew error — fallback. Reason: {e}")
            parsed = self._fallback()

        if parsed is None:
            parsed = self._fallback()

        self._write_to_memory(parsed)
        self.memory.log("ProgressAgent", f"Done — Score = {parsed.get('progress_score', 0):.2%}")
        return parsed

    def _write_to_memory(self, parsed: dict):
        for f in [
            "progress_score", "architecture_coverage",
            "weighted_architecture_coverage", "code_structure_score",
            "dependency_score", "activity_score", "completed_modules",
            "remaining_modules", "missing_connections",
            "development_status", "trend", "summary",
        ]:
            if f in parsed:
                self.memory.update(f, parsed[f])
        if "jaccard_similarity" in parsed:
            self.memory.update("weighted_architecture_coverage", parsed["jaccard_similarity"])

    def _parse_output(self, raw: str):
        raw   = re.sub(r"```(?:json)?", "", raw).strip()
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            try:
                data = json.loads(match.group())
                if {"architecture_coverage", "code_structure_score",
                    "dependency_score", "activity_score", "progress_score"
                    }.issubset(data.keys()):
                    return data
            except json.JSONDecodeError:
                pass
        self.memory.log("ProgressAgent", "WARNING: Could not parse LLM output — fallback.")
        return None

    def _fallback(self) -> dict:
        m              = self.memory
        commit_history = _derive_commit_history(m)

        # Architecture coverage (weighted)
        expected = set(m.expected_modules)
        detected = set(m.repository_modules)
        matched  = expected & detected
        union    = expected | detected
        jaccard  = len(matched) / len(union) if union else 0.0
        weights  = m.module_weights or {}
        if weights:
            total_w   = sum(weights.get(mod, 1) for mod in expected)
            matched_w = sum(weights.get(mod, 1) for mod in matched)
            arch      = matched_w / total_w if total_w else 0.0
        else:
            arch = len(matched) / len(expected) if expected else 0.0

        # Code structure score
        scores = []
        for feat in m.ast_features.values():
            cc        = feat.get("cyclomatic_complexity", 0)
            loc       = feat.get("loc", 0)
            fn        = feat.get("functions", 0)
            cc_score  = 1.0 - math.exp(-cc / 8.0)
            loc_score = min(loc / 200.0, 1.0)
            fn_score  = min(fn  / 8.0,  1.0)
            scores.append(0.5 * cc_score + 0.3 * loc_score + 0.2 * fn_score)
        code = sum(scores) / len(scores) if scores else 0.0

        # Dependency score
        exp_edges = {(s, t) for s, ts in m.architecture_graph.items() for t in ts}
        act_edges = {(s, t) for s, ts in m.dependency_graph.items()   for t in ts}
        dep       = len(exp_edges & act_edges) / len(exp_edges) if exp_edges else 0.0
        missing_by_mod: dict = {}
        for src, tgt in sorted(exp_edges - act_edges):
            missing_by_mod.setdefault(src, []).append(tgt)

        # Activity score from derived commit history
        commits  = [e["commits"] for e in commit_history]
        s        = float(commits[0])
        for c in commits[1:]:
            s = 0.3 * c + 0.7 * s
        activity = min(s / 5.0, 1.0)

        smoothed = [float(commits[0])]
        for c in commits[1:]:
            smoothed.append(0.3 * c + 0.7 * smoothed[-1])
        mid   = len(smoothed) // 2
        left  = sum(smoothed[:mid])  / mid                   if mid                   else 0.0
        right = sum(smoothed[mid:])  / (len(smoothed) - mid) if (len(smoothed) - mid) else 0.0
        trend = (
            "increasing" if right > left * 1.15 else
            "decreasing" if right < left * 0.85 else
            "stable"
        )

        recent = sum(commits[-3:]) / min(3, len(commits))
        status = "active" if recent >= 3 else ("slowing" if recent >= 1 else "stalled")

        score = (
            WEIGHTS["architecture_coverage"] * arch
            + WEIGHTS["code_structure_score"]  * code
            + WEIGHTS["dependency_score"]       * dep
            + WEIGHTS["activity_score"]         * activity
        )

        return {
            "architecture_coverage": round(arch,     4),
            "jaccard_similarity":    round(jaccard,  4),
            "code_structure_score":  round(code,     4),
            "dependency_score":      round(dep,      4),
            "activity_score":        round(activity, 4),
            "progress_score":        round(score,    4),
            "completed_modules":     sorted(matched),
            "remaining_modules":     sorted(expected - detected),
            "missing_connections":   missing_by_mod,
            "development_status":    status,
            "trend":                 trend,
            "summary": (
                f"Project is {score:.0%} complete. "
                f"{len(matched)} of {len(expected)} modules implemented "
                f"(weighted coverage {arch:.0%}). "
                f"Development is {status}."
            ),
        }


# ─────────────────────────────────────────────────────────────
# _compute_all — imported by repository_agent for /api/evaluate
# ─────────────────────────────────────────────────────────────

def _compute_all(memory) -> dict:
    m              = memory
    commit_history = _derive_commit_history(m)

    # Architecture coverage
    expected = set(m.expected_modules)
    detected = set(m.repository_modules)
    matched  = expected & detected
    missing  = expected - detected
    union    = expected | detected
    jaccard  = round(len(matched) / len(union), 4) if union else 0.0
    weights  = m.module_weights or {}
    if weights:
        total_w   = sum(weights.get(mod, 1) for mod in expected)
        matched_w = sum(weights.get(mod, 1) for mod in matched)
        weighted_coverage = round(matched_w / total_w, 4) if total_w else 0.0
    else:
        weighted_coverage = round(len(matched) / len(expected), 4) if expected else 0.0

    repo_result = {
        "matched_modules":   sorted(matched),
        "missing_modules":   sorted(missing),
        "jaccard_similarity": jaccard,
        "weighted_coverage": weighted_coverage,
        "simple_coverage":   round(len(matched) / len(expected), 4) if expected else 0.0,
        "matched_count":     len(matched),
        "expected_count":    len(expected),
        "module_detail": {
            mod: {"weight": weights.get(mod, 1), "implemented": mod in matched}
            for mod in sorted(expected)
        },
    }

    # Code structure (AST)
    threshold   = 4
    mod_scores: dict = {}
    total_score = 0.0
    for mod, feat in m.ast_features.items():
        cc        = feat.get("cyclomatic_complexity", 0)
        loc       = feat.get("loc", 0)
        fn        = feat.get("functions", 0)
        cc_score  = 1.0 - math.exp(-cc / 8.0)
        loc_score = min(loc / 200.0, 1.0)
        fn_score  = min(fn  / 8.0,  1.0)
        combined  = round(0.5 * cc_score + 0.3 * loc_score + 0.2 * fn_score, 4)
        status    = (
            "fully_implemented"    if cc >= threshold + 2 else
            "partially_implemented" if cc >= threshold     else
            "stub_or_empty"
        )
        mod_scores[mod] = {
            "cyclomatic_complexity": cc, "loc": loc, "functions": fn,
            "combined_score": combined, "status": status,
            "file": feat.get("file", ""), "imports": feat.get("imports", []),
        }
        total_score += combined
    overall_code = round(total_score / len(m.ast_features), 4) if m.ast_features else 0.0
    ast_result   = {"module_scores": mod_scores, "overall_code_structure_score": overall_code}

    # Dependency graph
    exp_edges     = {(s, t) for s, ts in m.architecture_graph.items() for t in ts}
    act_edges     = {(s, t) for s, ts in m.dependency_graph.items()   for t in ts}
    matched_edges = exp_edges & act_edges
    missing_edges = exp_edges - act_edges
    dep_coverage  = round(len(matched_edges) / len(exp_edges), 4) if exp_edges else 0.0
    missing_by_mod: dict = {}
    for src, tgt in sorted(missing_edges):
        missing_by_mod.setdefault(src, []).append(tgt)
    dep_result = {
        "dependency_coverage":  dep_coverage,
        "expected_edge_count":  len(exp_edges),
        "matched_edge_count":   len(matched_edges),
        "missing_edge_count":   len(missing_edges),
        "missing_connections":  missing_by_mod,
        "expected_graph":       m.architecture_graph,
        "actual_graph":         m.dependency_graph,
    }

    # Commit activity — always reads latest from disk via _derive_commit_history
    alpha    = 0.3
    commits  = [e["commits"] for e in commit_history]
    dates    = [e["date"]    for e in commit_history]
    smoothed = [float(commits[0])]
    for c in commits[1:]:
        smoothed.append(round(alpha * c + (1 - alpha) * smoothed[-1], 4))
    mid         = len(smoothed) // 2
    first_half  = sum(smoothed[:mid])  / mid                   if mid                   else 0.0
    second_half = sum(smoothed[mid:])  / (len(smoothed) - mid) if (len(smoothed) - mid) else 0.0
    trend = (
        "increasing" if second_half > first_half * 1.15 else
        "decreasing" if second_half < first_half * 0.85 else
        "stable"
    )
    activity_score = round(min(smoothed[-1] / 5.0, 1.0), 4)
    recent_avg     = sum(commits[-3:]) / min(3, len(commits))
    dev_status     = "active" if recent_avg >= 3 else ("slowing" if recent_avg >= 1 else "stalled")
    commit_result  = {
        "activity_score":     activity_score,
        "trend":              trend,
        "development_status": dev_status,
        "ewma_final":         round(smoothed[-1], 4),
        "average_commits":    round(sum(commits) / len(commits), 4),
        "recent_3day_avg":    round(recent_avg, 4),
        "smoothed_series": [
            {"date": dates[i], "commits": commits[i], "ewma": smoothed[i]}
            for i in range(len(commits))
        ],
    }

    # Final weighted score
    progress = round(
        WEIGHTS["architecture_coverage"] * weighted_coverage
        + WEIGHTS["code_structure_score"]  * overall_code
        + WEIGHTS["dependency_score"]       * dep_coverage
        + WEIGHTS["activity_score"]         * activity_score,
        4,
    )

    return {
        "meta": {
            "domain":           m.domain,
            "objective":        m.project_objective,
            "technology_stack": m.technology_stack,
        },
        "progress_score":        progress,
        "architecture_coverage": weighted_coverage,
        "jaccard_similarity":    jaccard,
        "code_structure_score":  overall_code,
        "dependency_score":      dep_coverage,
        "activity_score":        activity_score,
        "completed_modules":     sorted(matched),
        "remaining_modules":     sorted(missing),
        "missing_connections":   missing_by_mod,
        "development_status":    dev_status,
        "trend":                 trend,
        "module_weights":        m.module_weights,
        "repository":            repo_result,
        "ast":                   ast_result,
        "dependency":            dep_result,
        "commit":                commit_result,
        "summary": (
            f"Project is {progress:.0%} complete with {len(matched)} of "
            f"{len(expected)} modules implemented "
            f"(weighted coverage {weighted_coverage:.0%}). "
            f"Development is {dev_status}."
        ),
    }