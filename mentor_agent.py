"""
agents/mentor_agent.py  —  AutoEval360 MentorAgent v4
──────────────────────────────────────────────────────
Wraps the CrewAI-based mentor pipeline into the standard
AutoEval360 agent interface:

    agent = MentorAgent(memory: SharedMemory, api_key: str)
    result = agent.run()   →  dict with mentor_guidance key

CHANGES FROM v3:
  ┌─────────────────────────────────────────────────────────────┐
  │  BUG FIXES                                                  │
  │  1. implementation_graph field does not exist in            │
  │     SharedMemory — now reads dependency_graph instead,      │
  │     then converts it to nodes+edges format for _graph_diff. │
  │  2. _FIX_RECIPES was hardcoded to 3 module names; any other │
  │     missing module silently produced zero steps.  Replaced  │
  │     with _build_dynamic_recipe() that generates a concrete  │
  │     recipe for ANY module name on-the-fly.                  │
  │  3. diagnosis_report may be empty (DiagnosisAgent not used) │
  │     — all _get calls now have safe defaults and the risk     │
  │     model degrades gracefully when flags are missing.       │
  │                                                             │
  │  GUIDANCE OVERHAUL                                          │
  │  4. LLM prompt changed from "copy tool outputs verbatim"    │
  │     to "interpret like a staff mentor" — warm tone,         │
  │     explains WHY not just WHAT, week-by-week schedule,      │
  │     acknowledges student's progress before gaps.            │
  │  5. New Section 0 "What You've Built So Far" — every report │
  │     opens with genuine acknowledgement of completed work.   │
  │  6. Section 4 root cause now includes plain-English         │
  │     explanation students can act on immediately.            │
  │  7. Section 8 now produces a real 2-week daily schedule     │
  │     based on actual remaining modules, not a generic list.  │
  └─────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any, Optional

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool

from core.shared_memory import SharedMemory


# ═══════════════════════════════════════════════════════════════
# SharedMemory bridge helpers
# ═══════════════════════════════════════════════════════════════

def _get(memory: SharedMemory, key: str, default: Any = None) -> Any:
    return getattr(memory, key, default)


def _put(memory: SharedMemory, key: str, value: Any) -> None:
    memory.update(key, value)


# ═══════════════════════════════════════════════════════════════
# MODULE WEIGHTS
# ═══════════════════════════════════════════════════════════════

_MODULE_WEIGHTS: dict[str, float] = {
    "frontend":    0.30,
    "backend":     0.25,
    "database":    0.25,
    "ml_model":    0.20,
    "api":         0.25,
    "auth":        0.20,
    "face":        0.25,
    "camera":      0.15,
    "attendance":  0.20,
    "user":        0.15,
    "embedding":   0.20,
    "websocket":   0.15,
    "notification":0.15,
    "payment":     0.25,
    "report":      0.15,
    "scheduler":   0.15,
    "_default":    0.15,
}


def _module_weight(name: str) -> float:
    key = name.lower().replace("_module", "")
    for k, w in _MODULE_WEIGHTS.items():
        if k in key:
            return w
    return _MODULE_WEIGHTS["_default"]


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 1 — Weighted Module Completion Score
# ═══════════════════════════════════════════════════════════════

def _weighted_completion(
    expected: list[str],
    completed: list[str],
    partial: Optional[list[str]] = None,
) -> tuple[float, dict]:
    partial       = partial or []
    completed_set = {m.lower() for m in completed}
    partial_set   = {m.lower() for m in partial}
    total_weight  = 0.0
    achieved_weight = 0.0
    detail: dict[str, dict] = {}

    for mod in expected:
        w         = _module_weight(mod)
        total_weight += w
        mod_lower = mod.lower()
        if mod_lower in completed_set:
            status, credit = "complete", 1.0
        elif mod_lower in partial_set:
            status, credit = "partial (started)", 0.4
        else:
            status, credit = "missing", 0.0
        achieved_weight += w * credit
        detail[mod] = {"weight": round(w, 2), "status": status, "credit": credit}

    score = achieved_weight / total_weight if total_weight else 0.0
    return round(score, 4), detail


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 2 — Normalised Commit Velocity Decay
# ═══════════════════════════════════════════════════════════════

def _commit_velocity_decay(
    commit_history: list[dict],
    reference_date_str: str,
    half_life_days: int = 14,
) -> tuple[float, float, int, str]:
    if not commit_history:
        return 0.0, 0.0, 9999, "no commits found"

    try:
        ref_date = datetime.fromisoformat(
            reference_date_str.replace("Z", "+00:00")
        ).date()
    except Exception:
        ref_date = datetime.today().date()

    lam          = math.log(2) / half_life_days
    raw_velocity = 0.0
    latest_date  = None

    for c in commit_history:
        try:
            cdate = datetime.strptime(c["date"], "%Y-%m-%d").date()
        except Exception:
            continue
        age_days      = max(0, (ref_date - cdate).days)
        raw_velocity += math.exp(-lam * age_days)
        if latest_date is None or cdate > latest_date:
            latest_date = cdate

    n          = len(commit_history)
    normalised = raw_velocity / n if n > 0 else 0.0
    days_since = (ref_date - latest_date).days if latest_date else 9999

    if days_since >= 21:
        stall = f"STALLED -- {days_since} days since last commit (threshold: 21 days)"
    elif days_since >= 10:
        stall = f"SLOWING -- {days_since} days since last commit"
    else:
        stall = f"ACTIVE -- last commit {days_since} days ago"

    return round(raw_velocity, 3), round(normalised, 3), days_since, stall


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 3 — BFS Directed Graph Diff
# ═══════════════════════════════════════════════════════════════

def _build_adjacency(edges: list[dict]) -> dict[str, list[str]]:
    adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        adj[e["from"].lower()].append(e["to"].lower())
    return dict(adj)


def _bfs_reachable(start: str, adj: dict[str, list[str]]) -> set[str]:
    visited: set[str] = set()
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nb in adj.get(node, []):
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return visited


def _graph_diff(expected_graph: dict, actual_graph: dict) -> dict:
    exp_nodes = {n.lower() for n in expected_graph.get("nodes", [])}
    act_nodes = {n.lower() for n in actual_graph.get("nodes", [])}
    exp_edges = {
        (e["from"].lower(), e["to"].lower())
        for e in expected_graph.get("edges", [])
    }
    act_edges = {
        (e["from"].lower(), e["to"].lower())
        for e in actual_graph.get("edges", [])
    }
    missing_nodes = exp_nodes - act_nodes
    missing_edges = exp_edges - act_edges
    exp_adj       = _build_adjacency(expected_graph.get("edges", []))
    blast_radius: dict[str, set[str]] = {}
    for mn in missing_nodes:
        blast_radius[mn] = _bfs_reachable(mn, exp_adj) & exp_nodes
    coverage = len(act_nodes) / len(exp_nodes) * 100 if exp_nodes else 100.0
    return {
        "expected_nodes": sorted(exp_nodes),
        "actual_nodes":   sorted(act_nodes),
        "missing_nodes":  sorted(missing_nodes),
        "missing_edges":  sorted(missing_edges),
        "blast_radius":   {k: sorted(v) for k, v in blast_radius.items()},
        "coverage_pct":   round(coverage, 1),
    }


# ═══════════════════════════════════════════════════════════════
# GRAPH NORMALISER  (shared by tools 2, 3, 4)
# Converts {src: [tgt, ...]}  →  {nodes:[...], edges:[...]}
# Also converts dependency_graph adjacency lists to the same format.
# ═══════════════════════════════════════════════════════════════

def _normalise_graph(g: Any) -> dict:
    """
    Accept any of:
      • {nodes:[...], edges:[...]}          — already canonical
      • {src: [tgt, ...]}                   — adjacency dict (arch_graph style)
      • {src: {tgt: weight, ...}}           — weighted adjacency (dep_graph style)
      • None / empty                        — returns empty canonical graph
    """
    if not g or not isinstance(g, dict):
        return {"nodes": [], "edges": []}

    if "nodes" in g:
        return g  # already canonical

    nodes: list[str] = []
    edges: list[dict] = []

    for src, targets in g.items():
        nodes.append(src)
        if isinstance(targets, dict):
            target_iter = targets.keys()
        elif isinstance(targets, (list, tuple, set)):
            target_iter = targets
        else:
            continue
        for tgt in target_iter:
            nodes.append(tgt)
            edges.append({"from": src, "to": tgt})

    return {"nodes": list(set(nodes)), "edges": edges}


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 4 — Multi-factor Weighted Risk Model
# ═══════════════════════════════════════════════════════════════

_RISK_WEIGHTS = {
    "architecture_deviation": 0.30,
    "development_anomaly":    0.25,
    "complexity_risk":        0.20,
    "progress_deficit":       0.25,
}


def _composite_risk_score(
    diag: dict, progress_fraction: float
) -> tuple[float, dict]:
    signals = {
        "architecture_deviation": 1.0 if diag.get("architecture_deviation") else 0.0,
        "development_anomaly":    1.0 if diag.get("development_anomaly")     else 0.0,
        "complexity_risk":        1.0 if diag.get("complexity_risk")         else 0.0,
        "progress_deficit":       round(max(0.0, 1.0 - progress_fraction), 4),
    }
    score = sum(signals[k] * _RISK_WEIGHTS[k] for k in signals)
    breakdown = {
        k: {
            "signal_value": signals[k],
            "weight":       _RISK_WEIGHTS[k],
            "contribution": round(signals[k] * _RISK_WEIGHTS[k], 4),
        }
        for k in signals
    }
    return round(score, 4), breakdown


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 5 — Commit Burst Anomaly Detection
# ═══════════════════════════════════════════════════════════════

def _detect_commit_bursts(
    commit_history: list[dict], window_days: int = 7
) -> list[dict]:
    if not commit_history:
        return []
    dated = []
    for c in commit_history:
        try:
            d = datetime.strptime(c["date"], "%Y-%m-%d").date()
            dated.append((d, c.get("message", "")))
        except Exception:
            continue
    dated.sort(key=lambda x: x[0])
    events: list[dict] = []
    for d_i, _ in dated:
        window_end = d_i + timedelta(days=window_days)
        in_window  = [d for d, _ in dated if d_i <= d <= window_end]
        if len(in_window) >= 2:
            events.append({
                "type": "active_burst", "start": str(d_i),
                "end": str(window_end), "count": len(in_window),
            })
    for i in range(1, len(dated)):
        gap = (dated[i][0] - dated[i - 1][0]).days
        if gap > 14:
            events.append({
                "type": "silent_gap",
                "from_date": str(dated[i - 1][0]),
                "to_date":   str(dated[i][0]),
                "gap_days":  gap,
            })
    seen: set[str] = set()
    unique: list[dict] = []
    for ev in events:
        key = ev.get("start", ev.get("from_date", ""))
        if key not in seen:
            seen.add(key)
            unique.append(ev)
    return sorted(unique, key=lambda e: e.get("start", e.get("from_date", "")))


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 6 — Root Cause Classifier
# ═══════════════════════════════════════════════════════════════

def _classify_root_causes(
    missing_modules: list[str],
    blast_radius: dict[str, Any],
    diag: dict,
    days_since: int,
    norm_velocity: float,
) -> dict[str, dict]:
    all_flags = (
        diag.get("architecture_deviation", False)
        and diag.get("development_anomaly", False)
        and diag.get("complexity_risk",     False)
    )
    stalled = days_since >= 21 and norm_velocity < 0.4
    results: dict[str, dict] = {}

    for mod in missing_modules:
        mod_lower = mod.lower()
        br        = blast_radius.get(mod_lower, set())
        if isinstance(br, (list, tuple)):
            br = set(br)

        if all_flags:
            classification = "SCOPE_OVERREACH"
            evidence = (
                "All 3 risk flags fired simultaneously "
                "(architecture_deviation=YES, development_anomaly=YES, "
                "complexity_risk=YES)."
            )
            priority = 1

        elif any(k in mod_lower for k in ("ml", "model", "embedding", "face", "recognition")):
            if diag.get("complexity_risk"):
                classification = "SKILL_GAP"
                evidence = (
                    "complexity_risk flag = YES and module involves ML/AI techniques. "
                    "Student likely hit a technical wall — needs targeted help, not just time."
                )
                priority = 3
            else:
                classification = "TIME_MANAGEMENT"
                evidence = (
                    f"stall={stalled}, days_since={days_since}, "
                    f"norm_velocity={norm_velocity}. "
                    "ML module not started — time allocation issue rather than a skill gap."
                )
                priority = 2

        elif len(br) > 0:
            classification = "STRUCTURAL_COMPLEXITY"
            evidence = (
                f"BFS blast radius = {sorted(br)} — missing this module "
                f"blocks {len(br)} downstream component(s). "
                "This is a dependency bottleneck, not just a missing feature."
            )
            priority = 1

        elif stalled:
            classification = "TIME_MANAGEMENT"
            evidence = (
                f"STALLED — {days_since} days since last commit, "
                f"normalised_velocity = {norm_velocity:.3f} (threshold < 0.4). "
                "No downstream blast radius — not a dependency problem, simply not started."
            )
            priority = 2

        elif any(k in mod_lower for k in ("camera", "stream", "capture", "webcam")):
            classification = "INTEGRATION_COMPLEXITY"
            evidence = (
                "Camera/streaming modules often block students due to hardware/environment "
                "setup issues rather than coding difficulty."
            )
            priority = 2

        else:
            classification = "TIME_MANAGEMENT"
            evidence = (
                f"days_since_last_commit={days_since}, norm_velocity={norm_velocity:.3f}. "
                "No structural dependency or complexity signal — module simply not started yet."
            )
            priority = 3

        # Plain-English student-facing explanation
        plain_english = _plain_english_cause(classification, mod, br, days_since)

        results[mod] = {
            "classification": classification,
            "evidence":       evidence,
            "plain_english":  plain_english,
            "priority":       priority,
        }

    return results


def _plain_english_cause(
    classification: str,
    mod: str,
    blast_radius: set,
    days_since: int,
) -> str:
    name = mod.replace("_module", "").replace("_", " ")
    if classification == "SCOPE_OVERREACH":
        return (
            f"Your project has grown too broad too quickly. Focus on making one end-to-end "
            f"slice work before adding the {name} — a slim working version beats a wide broken one."
        )
    if classification == "SKILL_GAP":
        return (
            f"The {name} involves techniques you may not have encountered before. "
            f"Start with the simplest possible stub (even a hardcoded result), then replace it "
            f"with real logic incrementally. Ask your mentor to walk through one example with you."
        )
    if classification == "STRUCTURAL_COMPLEXITY":
        affected = ", ".join(sorted(blast_radius)[:3])
        return (
            f"The {name} is a foundation other parts depend on ({affected}). "
            f"Getting this done first will unblock everything else — treat it as your top priority this week."
        )
    if classification == "INTEGRATION_COMPLEXITY":
        return (
            f"The {name} typically gets stuck on environment setup (drivers, ports, permissions) "
            f"rather than the code itself. Spend 30 minutes just getting a test frame to display "
            f"before writing any logic."
        )
    if classification == "TIME_MANAGEMENT":
        if days_since < 9999:
            return (
                f"It has been {days_since} days since your last commit. "
                f"Break the {name} into the smallest possible daily task and commit after each session — "
                f"even a skeleton file with TODO comments counts as forward progress."
            )
        return (
            f"The {name} hasn't been started yet. Set a one-hour timer today "
            f"and create the file structure — you don't need to finish it, just begin."
        )
    return f"Start the {name} module as soon as possible and commit your initial skeleton."


# ═══════════════════════════════════════════════════════════════
# ALGORITHM 7 — Dynamic Fix Plan
# (replaces the old hardcoded _FIX_RECIPES dict)
# ═══════════════════════════════════════════════════════════════

# Static recipes for the most common module names — used as-is when matched.
# For any unrecognised module, _build_dynamic_recipe() generates one on-the-fly.
_STATIC_RECIPES: dict[str, dict] = {
    "database_module": {
        "priority":    1,
        "time_days":   3,
        "description": "Set up database schema and connect ORM",
        "files": [
            "backend/models.py          -- ORM models",
            "backend/database.py        -- engine + session factory",
            "backend/schemas.py         -- Pydantic request/response schemas",
            "backend/routers/items.py   -- CRUD endpoints",
            "alembic/versions/001_init.py -- initial migration",
            ".env                        -- DATABASE_URL",
        ],
        "connects_to": "Backend reads/writes via ORM; ML/face modules read data from DB",
    },
    "frontend_module": {
        "priority":    2,
        "time_days":   4,
        "description": "Bootstrap frontend app and wire to backend API",
        "files": [
            "frontend/src/App.jsx                   -- root component",
            "frontend/src/components/SearchBar.jsx  -- user input",
            "frontend/src/components/ResultList.jsx -- result display",
            "frontend/src/api/client.js             -- fetch/axios wrapper",
            "frontend/.env                          -- REACT_APP_API_URL",
            "frontend/package.json                  -- dependencies",
        ],
        "connects_to": "Calls backend API endpoints; renders JSON responses",
    },
    "ml_module": {
        "priority":    3,
        "time_days":   5,
        "description": "Complete ML model and serve through API endpoint",
        "files": [
            "ml/train.py                    -- data loading + model training",
            "ml/model.py                    -- model architecture",
            "ml/evaluate.py                 -- metrics on test set",
            "ml/saved_model/                -- serialised model artefacts",
            "backend/routers/predict.py     -- GET /api/predict endpoint",
            "ml/requirements.txt            -- ML dependencies",
        ],
        "connects_to": "Reads data from DB; served through backend API",
    },
    "face_module": {
        "priority":    2,
        "time_days":   4,
        "description": "Implement face detection, encoding, and comparison pipeline",
        "files": [
            "face/detector.py           -- detect faces in a frame",
            "face/encoder.py            -- generate 128-d face embeddings",
            "face/comparator.py         -- compare embeddings (cosine / L2)",
            "face/liveness.py           -- anti-spoofing check",
            "backend/routers/face.py    -- POST /api/face/verify endpoint",
            "face/requirements.txt      -- deepface / dlib / face_recognition",
        ],
        "connects_to": "Called by attendance_module; reads embeddings from database_module",
    },
    "camera_module": {
        "priority":    1,
        "time_days":   2,
        "description": "Set up webcam capture and frame streaming",
        "files": [
            "camera/capture.py          -- cv2.VideoCapture wrapper",
            "camera/stream.py           -- MJPEG stream generator",
            "backend/routers/stream.py  -- GET /api/stream endpoint",
            "camera/test_camera.py      -- standalone test: show live frame",
        ],
        "connects_to": "Feeds frames to face_module for real-time recognition",
    },
    "embedding_module": {
        "priority":    2,
        "time_days":   3,
        "description": "Build embedding storage, retrieval, and similarity search",
        "files": [
            "embeddings/store.py          -- save/load numpy arrays to disk or DB",
            "embeddings/index.py          -- FAISS or brute-force similarity index",
            "embeddings/pipeline.py       -- image → embedding end-to-end",
            "backend/routers/embeddings.py -- POST /api/embed, GET /api/embed/{id}",
        ],
        "connects_to": "Provides embeddings to face_module; persisted via database_module",
    },
    "auth_module": {
        "priority":    1,
        "time_days":   3,
        "description": "Implement JWT authentication and role-based access control",
        "files": [
            "backend/auth/jwt.py           -- token creation + verification",
            "backend/auth/dependencies.py  -- FastAPI/Flask auth dependency",
            "backend/routers/auth.py       -- POST /api/login, /api/register",
            "backend/auth/roles.py         -- RBAC decorator / middleware",
            ".env                          -- JWT_SECRET, TOKEN_EXPIRY",
        ],
        "connects_to": "Guards all other API endpoints; reads user records from database_module",
    },
    "api_module": {
        "priority":    1,
        "time_days":   2,
        "description": "Set up API server, routing structure, and /health endpoint",
        "files": [
            "backend/main.py              -- FastAPI / Flask app factory",
            "backend/routers/__init__.py  -- router registration",
            "backend/routers/health.py    -- GET /api/health",
            "backend/config.py            -- settings from environment",
            "backend/requirements.txt     -- server dependencies",
        ],
        "connects_to": "Entry point for all modules; first thing to build",
    },
    "attendance_module": {
        "priority":    2,
        "time_days":   3,
        "description": "Record and retrieve attendance via face recognition",
        "files": [
            "backend/routers/attendance.py -- POST /api/attendance/checkin",
            "backend/models/attendance.py  -- AttendanceRecord ORM model",
            "backend/services/attendance.py -- business logic",
            "frontend/src/pages/Attendance.jsx -- attendance dashboard page",
        ],
        "connects_to": "Calls face_module for identity; writes records to database_module",
    },
    "notification_module": {
        "priority":    3,
        "time_days":   2,
        "description": "Send email/SMS/push notifications for system events",
        "files": [
            "notifications/email.py       -- SMTP / SendGrid sender",
            "notifications/sms.py         -- Twilio / SNS sender",
            "notifications/dispatcher.py  -- route event to correct channel",
            "backend/routers/notify.py    -- POST /api/notify",
        ],
        "connects_to": "Triggered by attendance_module, auth_module, and payment_module events",
    },
    "payment_module": {
        "priority":    2,
        "time_days":   4,
        "description": "Integrate payment gateway and manage transaction records",
        "files": [
            "backend/routers/payment.py     -- POST /api/pay, GET /api/pay/{id}",
            "backend/services/payment.py    -- Stripe/Razorpay integration",
            "backend/models/transaction.py  -- Transaction ORM model",
            "backend/webhooks/payment.py    -- payment gateway webhook handler",
        ],
        "connects_to": "Reads user info from user_module; stores records in database_module",
    },
    "report_module": {
        "priority":    3,
        "time_days":   2,
        "description": "Generate and export summary reports",
        "files": [
            "backend/routers/report.py    -- GET /api/report/attendance",
            "backend/services/report.py   -- aggregate query logic",
            "backend/utils/pdf_export.py  -- PDF generation (reportlab / weasyprint)",
            "frontend/src/pages/Reports.jsx -- reports dashboard",
        ],
        "connects_to": "Reads data from database_module; output consumed by frontend_module",
    },
    "user_module": {
        "priority":    1,
        "time_days":   2,
        "description": "Manage user profiles and CRUD operations",
        "files": [
            "backend/models/user.py       -- User ORM model",
            "backend/routers/users.py     -- GET/PUT /api/users/{id}",
            "backend/services/user.py     -- profile update logic",
            "frontend/src/pages/Profile.jsx -- user profile page",
        ],
        "connects_to": "Read by auth_module for login; referenced by all domain modules",
    },
    "utils_module": {
        "priority":    3,
        "time_days":   1,
        "description": "Add shared utility helpers and configuration constants",
        "files": [
            "utils/helpers.py        -- date formatting, string utils, validators",
            "utils/constants.py      -- app-wide constant values",
            "utils/logger.py         -- structured logging setup",
            "utils/exceptions.py     -- custom exception classes",
        ],
        "connects_to": "Imported by all other modules; no upstream dependencies",
    },
}


def _build_dynamic_recipe(mod: str, priority: int) -> dict:
    """
    Generate a plausible fix recipe for any module name not in _STATIC_RECIPES.
    Uses the module name itself to infer file names and connections.
    """
    name       = mod.replace("_module", "").replace("_", " ").title()
    snake      = mod.replace("_module", "").lower()
    time_days  = 3  # conservative default

    files = [
        f"backend/models/{snake}.py          -- {name} ORM / data model",
        f"backend/services/{snake}.py         -- {name} business logic",
        f"backend/routers/{snake}.py          -- REST endpoints for {name}",
        f"frontend/src/pages/{name.replace(' ', '')}.jsx -- {name} UI page",
        f"tests/test_{snake}.py              -- unit tests",
    ]
    connects_to = f"Reads/writes via database_module; exposed through api_module"

    return {
        "priority":    priority,
        "time_days":   time_days,
        "description": f"Implement the {name} component end-to-end",
        "files":       files,
        "connects_to": connects_to,
    }


def _get_recipe(mod: str, priority: int) -> dict:
    """Return a static recipe if it exists, otherwise generate one dynamically."""
    mod_lower = mod.lower()
    # Try exact match first
    if mod_lower in _STATIC_RECIPES:
        r = dict(_STATIC_RECIPES[mod_lower])
        r["priority"] = priority  # respect caller's ordering
        return r
    # Try partial match (e.g. "face_recognition_module" → "face_module")
    for key, recipe in _STATIC_RECIPES.items():
        key_root = key.replace("_module", "")
        if key_root in mod_lower:
            r = dict(recipe)
            r["priority"] = priority
            return r
    # Fall back to dynamic recipe
    return _build_dynamic_recipe(mod, priority)


def _build_fix_plan(
    missing_modules: list[str],
    root_causes: dict[str, dict],
    stack: list[str],
) -> list[dict]:
    # Sort by root-cause priority (1 = most urgent), then alphabetically
    ordered = sorted(
        missing_modules,
        key=lambda m: (root_causes.get(m, {}).get("priority", 99), m),
    )
    plan = []
    cumulative_day = 1
    for rank, mod in enumerate(ordered, start=1):
        recipe    = _get_recipe(mod, rank)
        rc        = root_causes.get(mod, {})
        end_day   = cumulative_day + recipe["time_days"] - 1
        plan.append({
            "module":         mod,
            "priority":       rank,
            "day_start":      cumulative_day,
            "day_end":        end_day,
            "time_days":      recipe["time_days"],
            "description":    recipe["description"],
            "files":          recipe["files"],
            "connects_to":    recipe["connects_to"],
            "root_cause":     rc.get("classification", "UNKNOWN"),
            "plain_english":  rc.get("plain_english", ""),
        })
        cumulative_day = end_day + 1
    return plan


# ═══════════════════════════════════════════════════════════════
# MentorTools — closure-based tool factory
# ═══════════════════════════════════════════════════════════════

class MentorTools:
    """
    Wraps all five CrewAI tools so they close over a SharedMemory instance.

    KEY FIX: tool 2/3/4 now read dependency_graph (which RepositoryAgent
    actually writes) instead of the non-existent implementation_graph field.
    Both graphs are normalised to {nodes, edges} format before diffing.
    """

    def __init__(self, memory: SharedMemory):
        self._mem = memory

    # ── helpers ──────────────────────────────────────────────

    def _g(self, key: str, default: Any = None) -> Any:
        return _get(self._mem, key, default)

    def _p(self, key: str, value: Any) -> None:
        _put(self._mem, key, value)

    def _analysis_ts(self) -> str:
        ts = self._g("analysis_timestamp", "")
        return ts or datetime.today().isoformat()

    # ── FIX: unified graph reader ─────────────────────────────
    # Reads dependency_graph (written by RepositoryAgent) and normalises it.
    # Falls back to implementation_graph if somehow present (legacy support).
    def _get_implementation_graph(self) -> dict:
        impl = self._g("implementation_graph", None)
        if not impl:
            impl = self._g("dependency_graph", {})
        return _normalise_graph(impl)

    def _get_expected_graph(self) -> dict:
        return _normalise_graph(self._g("architecture_graph", {}))

    # ── tool 1 ───────────────────────────────────────────────

    def progress_analysis(self, input: str = "") -> str:
        expected_modules  = self._g("expected_modules",  [])
        completed_modules = self._g("completed_modules", [])
        repo_modules      = self._g("repository_modules", [])
        remaining_modules = self._g("remaining_modules", [])
        technology_stack  = self._g("technology_stack",  [])
        commit_history    = self._g("commit_history",    [])
        stored_progress   = self._g("progress_score",    0)
        analysis_ts       = self._analysis_ts()

        partial_modules = [
            m for m in repo_modules
            if m.lower() not in {c.lower() for c in completed_modules}
        ]
        w_score, detail = _weighted_completion(
            expected_modules, completed_modules, partial_modules
        )
        w_pct = round(w_score * 100, 1)
        raw_vel, norm_vel, days_since, stall_label = _commit_velocity_decay(
            commit_history, analysis_ts
        )

        if norm_vel < 0.4:
            vel_interp = "LOW -- project losing momentum"
        elif norm_vel < 0.7:
            vel_interp = "MEDIUM -- moderate recency"
        else:
            vel_interp = "HIGH -- active development"

        # Commit pattern narrative for the student
        if len(commit_history) == 0:
            commit_narrative = "No commits recorded yet."
        elif days_since < 3:
            commit_narrative = "Great — you committed very recently. Keep this up daily."
        elif days_since < 10:
            commit_narrative = "Commits are a bit spaced out. Aim for at least one small commit per day."
        elif days_since < 21:
            commit_narrative = (
                f"Your last commit was {days_since} days ago — that is slowing down. "
                "Even a single-line change keeps momentum alive."
            )
        else:
            commit_narrative = (
                f"WARNING: {days_since} days without a commit. "
                "This is the biggest risk signal in your project right now."
            )

        module_lines = [
            f"  {mod:<30s}  weight={info['weight']:.2f}  "
            f"credit={int(info['credit']*100):3d}%  status={info['status']}"
            for mod, info in detail.items()
        ]
        return "\n".join([
            "=== PROGRESS ANALYSIS (Weighted) ===",
            f"Stored raw progress score   : {stored_progress}%",
            f"Weighted completion score   : {w_pct}%",
            f"Expected modules            : {', '.join(expected_modules) or 'None'}",
            f"Completed modules           : {', '.join(completed_modules) or 'None'}",
            f"Partial / started modules   : {', '.join(partial_modules) or 'None'}",
            f"Remaining modules           : {', '.join(remaining_modules) or 'None'}",
            f"Technology stack            : {', '.join(technology_stack) or 'None'}",
            "",
            "Per-module breakdown:",
            *module_lines,
            "",
            "Commit velocity (exponential decay, half-life=14 days):",
            f"  Raw velocity score        : {raw_vel}",
            f"  Normalised velocity       : {norm_vel}",
            f"  Velocity interpretation   : {vel_interp}",
            f"  Days since last commit    : {days_since} days",
            f"  Stall assessment          : {stall_label}",
            f"  Total commits             : {len(commit_history)}",
            "",
            "Commit narrative for student:",
            f"  {commit_narrative}",
        ])

    # ── tool 2 ───────────────────────────────────────────────

    def architecture_gap_detector(self, input: str = "") -> str:
        # FIX: was reading non-existent "implementation_graph";
        #      now reads dependency_graph via _get_implementation_graph()
        expected_arch  = self._get_expected_graph()
        implementation = self._get_implementation_graph()
        missing_modules = self._g("remaining_modules", [])

        diff = _graph_diff(expected_arch, implementation)

        edge_lines = [
            f"  - {src.upper()} -> {dst.upper()}  (missing connection)"
            for src, dst in diff["missing_edges"]
        ] or ["  None — all expected connections present"]

        blast_lines = []
        for mn, affected in diff["blast_radius"].items():
            if affected:
                blast_lines.append(
                    f"  Missing '{mn.upper()}' blocks: "
                    f"{', '.join(a.upper() for a in affected)} "
                    f"({len(affected)} downstream component(s))"
                )
            else:
                blast_lines.append(
                    f"  Missing '{mn.upper()}' — blast radius EMPTY "
                    f"(no downstream components blocked)"
                )

        # Student-friendly interpretation
        coverage_pct = diff["coverage_pct"]
        if coverage_pct >= 90:
            arch_verdict = "Excellent — architecture is nearly complete."
        elif coverage_pct >= 70:
            arch_verdict = "Good foundation, a few gaps to close."
        elif coverage_pct >= 50:
            arch_verdict = "Roughly half done — several key components still missing."
        else:
            arch_verdict = "Significant architecture work remains. Focus on foundation modules first."

        return "\n".join([
            "=== ARCHITECTURE GAP ANALYSIS (BFS Graph Diff) ===",
            f"Expected nodes       : {', '.join(n.upper() for n in diff['expected_nodes']) or 'None'}",
            f"Implemented nodes    : {', '.join(n.upper() for n in diff['actual_nodes']) or 'None'}",
            f"Missing nodes        : {', '.join(n.upper() for n in diff['missing_nodes']) or 'None'}",
            f"Architecture coverage: {coverage_pct}%",
            f"Verdict              : {arch_verdict}",
            "",
            "Missing edges (broken connections):",
            *edge_lines,
            "",
            "Transitive blast radius (BFS downstream impact):",
            *(blast_lines or ["  None"]),
            "",
            "NOTE: Only nodes with non-empty blast radius qualify for "
            "STRUCTURAL_COMPLEXITY classification.",
            f"Remaining modules: {', '.join(missing_modules) if missing_modules else 'None'}",
        ])

    # ── tool 3 ───────────────────────────────────────────────

    def diagnosis_report_reader(self, input: str = "") -> str:
        diag            = self._g("diagnosis_report", {})
        project_id      = self._g("repo_name",        "N/A")
        repo_url        = self._g("repo_url",          "N/A")
        timestamp       = self._analysis_ts()
        commit_history  = self._g("commit_history",   [])
        stored_score    = self._g("progress_score",   0)
        missing_modules = self._g("remaining_modules", [])

        progress_fraction = stored_score / 100.0 if stored_score > 1 else stored_score
        composite, breakdown = _composite_risk_score(diag, progress_fraction)

        stored_risk = diag.get("risk_score", 0) if diag else 0
        delta       = round(composite - stored_risk, 4)
        agreement   = (
            "model agrees"
            if abs(delta) < 0.1
            else "DISCREPANCY — trust computed score"
        )

        if composite >= 0.75:
            risk_level, urgency = "CRITICAL", "Escalate immediately — student needs direct intervention"
        elif composite >= 0.55:
            risk_level, urgency = "HIGH",     "Mentor check-in required within 3-5 days"
        elif composite >= 0.35:
            risk_level, urgency = "MEDIUM",   "Schedule a check-in this week"
        else:
            risk_level, urgency = "LOW",      "Project is on track — encourage continued momentum"

        bursts      = _detect_commit_bursts(commit_history)
        burst_lines = [
            (
                f"  [BURST]  {ev['start']} to {ev['end']}  "
                f"({ev['count']} commits in 7-day window)"
            ) if ev["type"] == "active_burst" else (
                f"  [GAP]    {ev['from_date']} -> {ev['to_date']}  "
                f"({ev['gap_days']} days silent)"
            )
            for ev in bursts
        ] or ["  No significant gaps detected."]

        _, norm_vel, days_since, _ = _commit_velocity_decay(commit_history, timestamp)

        expected_arch  = self._get_expected_graph()
        implementation = self._get_implementation_graph()
        diff           = _graph_diff(expected_arch, implementation)
        blast_as_sets  = {k: set(v) for k, v in diff["blast_radius"].items()}
        root_causes    = _classify_root_causes(
            missing_modules, blast_as_sets, diag, days_since, norm_vel
        )

        rc_lines = []
        for mod, rc in root_causes.items():
            rc_lines.append(f"  {mod:<30s} -> {rc['classification']}")
            rc_lines.append(f"                              Evidence     : {rc['evidence']}")
            rc_lines.append(f"                              Student note : {rc['plain_english']}")

        breakdown_lines = [
            f"  {k:<25s}  signal={info['signal_value']:.2f}  "
            f"weight={info['weight']:.2f}  contribution={info['contribution']:.4f}"
            for k, info in breakdown.items()
        ]

        # Store updated risk score
        self._p("risk_score", composite)

        return "\n".join([
            "=== DIAGNOSIS REPORT (Multi-factor Risk Model) ===",
            f"Project ID          : {project_id}",
            f"Repository          : {repo_url}",
            f"Analysis timestamp  : {timestamp}",
            f"Total commits       : {len(commit_history)}",
            "",
            f"Stored risk score   : {stored_risk}",
            f"Computed composite  : {composite}",
            f"Delta               : {delta:+.4f}   ({agreement})",
            f"Risk level          : {risk_level}",
            f"Urgency tier        : {urgency}",
            "",
            "Signal breakdown:",
            *breakdown_lines,
            f"  {'--' * 28}",
            f"  Composite risk score   :  {composite:.4f}",
            "",
            "Commit activity timeline:",
            *burst_lines,
            "",
            "Individual diagnosis flags:",
            f"  Architecture deviation : {'YES' if diag.get('architecture_deviation') else 'NO'}",
            f"  Development anomaly    : {'YES' if diag.get('development_anomaly')     else 'NO'}",
            f"  Complexity risk        : {'YES' if diag.get('complexity_risk')         else 'NO'}",
            "",
            "=== PRE-COMPUTED ROOT CAUSE CLASSIFICATIONS ===",
            "(Include the 'Student note' for each module in Section 4 of the report)",
            *rc_lines,
        ])

    # ── tool 4 ───────────────────────────────────────────────

    def fix_plan_generator(self, input: str = "") -> str:
        missing_modules  = self._g("remaining_modules",  [])
        technology_stack = self._g("technology_stack",   [])
        commit_history   = self._g("commit_history",     [])
        diag             = self._g("diagnosis_report",   {})
        analysis_ts      = self._analysis_ts()

        expected_arch  = self._get_expected_graph()
        implementation = self._get_implementation_graph()
        diff           = _graph_diff(expected_arch, implementation)
        blast_as_sets  = {k: set(v) for k, v in diff["blast_radius"].items()}

        _, norm_vel, days_since, _ = _commit_velocity_decay(commit_history, analysis_ts)
        root_causes = _classify_root_causes(
            missing_modules, blast_as_sets, diag, days_since, norm_vel
        )
        # FIX: _build_fix_plan now calls _get_recipe() which handles ANY module,
        #      so missing_modules that aren't in _STATIC_RECIPES still get steps.
        plan = _build_fix_plan(missing_modules, root_causes, technology_stack)

        lines = [
            "=== FIX PLAN (Dependency-ordered, Concrete) ===",
            "Use for Section 5 of the report.",
            "",
        ]
        if not plan:
            lines.append("  No missing modules — project is complete!")
        else:
            for task in plan:
                lines += [
                    f"STEP {task['priority']}: {task['module'].upper()} — {task['description']}",
                    f"  Day range      : Day {task['day_start']}-{task['day_end']} ({task['time_days']} days)",
                    f"  Root cause     : {task['root_cause']}",
                    f"  Why it matters : {task['plain_english']}",
                    f"  Connects to    : {task['connects_to']}",
                    "  Files to create/modify:",
                ]
                for f in task["files"]:
                    lines.append(f"    {f}")
                lines.append("")

        total_days = sum(t["time_days"] for t in plan)

        # Build a 2-week daily schedule for the student
        week1, week2 = _build_weekly_schedule(plan)

        lines += [
            f"Total estimated time: {total_days} working days",
            "",
            "=== WEEK-BY-WEEK SCHEDULE (use verbatim for Section 8) ===",
            "",
            "WEEK 1 — FOUNDATION",
            *[f"  {entry}" for entry in week1],
            "",
            "WEEK 2 — INTEGRATION & TESTING",
            *[f"  {entry}" for entry in week2],
            "",
            "=== BEST PRACTICES (use verbatim for Section 6) ===",
            "",
            "1. COMMIT DAILY — Even a skeleton file with TODO comments counts.",
            "   Small commits surface integration problems early and build the habit.",
            "",
            "2. BUILD STUBS FIRST — Never start with the hardest implementation.",
            "   Return hardcoded data first, then replace with real logic incrementally.",
            "",
            "3. WIRE END-TO-END BEFORE POLISH — A rough working slice is worth more",
            "   than a polished half-finished system. Get data flowing through all layers first.",
            "",
            "4. TEST YOUR CONNECTIONS — Add a /api/health endpoint and call it from the",
            "   frontend as your very first integration step. This confirms all layers talk.",
            "",
            "5. SCOPE CONTROL — If you find yourself adding new features, stop. Complete",
            "   the required modules first. New features after completion, not before.",
            "",
            "6. ASK EARLY — If a module is blocking you for more than 2 sessions,",
            "   raise it with your mentor immediately. Waiting wastes days.",
        ]
        return "\n".join(lines)

    # ── tool 5 ───────────────────────────────────────────────

    def save_report(self, input: str = "") -> str:
        self._p("mentor_guidance", "REPORT_COMPLETE")
        return "SUCCESS: Report saved. Task complete — all 5 steps finished."

    # ── build CrewAI tool list ────────────────────────────────

    def build(self) -> list:
        mem_ref = self

        @tool("ProgressAnalysisTool")
        def _t1(input: str = "") -> str:
            """Computes Weighted Module Completion Score and Commit-velocity Decay. Call FIRST."""
            return mem_ref.progress_analysis(input)

        @tool("ArchitectureGapDetectorTool")
        def _t2(input: str = "") -> str:
            """BFS-based directed graph diff between expected and actual architecture. Call SECOND."""
            return mem_ref.architecture_gap_detector(input)

        @tool("DiagnosisReportReaderTool")
        def _t3(input: str = "") -> str:
            """Multi-factor composite risk score and pre-computed root cause classifications. Call THIRD."""
            return mem_ref.diagnosis_report_reader(input)

        @tool("FixPlanGeneratorTool")
        def _t4(input: str = "") -> str:
            """Dependency-ordered concrete fix plan with file names and weekly schedule. Call FOURTH."""
            return mem_ref.fix_plan_generator(input)

        @tool("SaveReportTool")
        def _t5(input: str = "") -> str:
            """Save the completed report to shared memory. Call LAST."""
            return mem_ref.save_report(input)

        return [_t1, _t2, _t3, _t4, _t5]


# ═══════════════════════════════════════════════════════════════
# Weekly schedule builder
# ═══════════════════════════════════════════════════════════════

def _build_weekly_schedule(plan: list[dict]) -> tuple[list[str], list[str]]:
    """
    Convert the fix plan into a human-readable 2-week schedule.
    Returns (week1_lines, week2_lines).
    """
    if not plan:
        return ["No remaining tasks — focus on polish and testing."], ["Code review and final submission prep."]

    week1: list[str] = []
    week2: list[str] = []

    for task in plan:
        start = task["day_start"]
        end   = task["day_end"]
        label = f"Days {start}-{end}: {task['module'].replace('_module','').replace('_',' ').title()} — {task['description']}"
        if end <= 5:
            week1.append(label)
        elif start <= 5:
            week1.append(f"Days {start}-5: Start {task['module'].replace('_module','').replace('_',' ').title()}")
            week2.append(f"Days 6-{end}: Finish {task['module'].replace('_module','').replace('_',' ').title()} + wire to existing modules")
        else:
            week2.append(label)

    if not week1:
        week1 = ["Continue existing module work and write unit tests"]
    if not week2:
        week2 = [
            "Day 8-9 : Integration testing across all modules",
            "Day 10  : Fix any cross-module bugs found during integration",
        ]

    # Always append integration advice to week 2
    week2.append("Final 2 days: End-to-end test, README update, final commit")

    return week1, week2


# ═══════════════════════════════════════════════════════════════
# Post-processing helpers
# ═══════════════════════════════════════════════════════════════

def _fix_contribution_precision(report: str, memory: SharedMemory) -> str:
    """Correct any LLM rounding errors in Section 7 contribution values."""
    diag          = _get(memory, "diagnosis_report", {})
    stored_score  = _get(memory, "progress_score",   0)
    progress_frac = stored_score / 100.0 if stored_score > 1 else stored_score

    composite, breakdown = _composite_risk_score(diag, progress_frac)

    replacements = {
        "architecture_deviation": breakdown["architecture_deviation"]["contribution"],
        "development_anomaly":    breakdown["development_anomaly"]["contribution"],
        "complexity_risk":        breakdown["complexity_risk"]["contribution"],
        "progress_deficit":       breakdown["progress_deficit"]["contribution"],
    }
    fixed = report
    for signal, exact_value in replacements.items():
        pattern     = rf"({re.escape(signal)} contribution:\s*)[\d\.]+"
        replacement = rf"\g<1>{exact_value:.4f}"
        fixed       = re.sub(pattern, replacement, fixed, flags=re.IGNORECASE)
    fixed = re.sub(
        r"(Composite risk score:\s*)[\d\.]+",
        rf"\g<1>{composite:.4f}",
        fixed,
        flags=re.IGNORECASE,
    )
    return fixed


def _guaranteed_save(final_report: str, memory: SharedMemory) -> None:
    current = _get(memory, "mentor_guidance", "")
    if current == "REPORT_COMPLETE":
        print("[MentorAgent] LLM called save_report_tool correctly.")
    else:
        print("[MentorAgent] WARNING: LLM did not call save_report_tool. Saving from Python fallback.")
    _put(memory, "mentor_guidance", final_report)
    print("[MentorAgent] mentor_guidance written to SharedMemory.")


def _build_project_context(memory: SharedMemory) -> str:
    diag       = _get(memory, "diagnosis_report",   {})
    arch       = _get(memory, "architecture_graph", {})
    commits    = _get(memory, "commit_history",     [])
    tech_stack = _get(memory, "technology_stack",   [])
    domain     = _get(memory, "domain",             "N/A")
    objective  = _get(memory, "project_objective",  "N/A")
    repo_url   = _get(memory, "repo_url",           "N/A")
    repo_name  = _get(memory, "repo_name",          "N/A")
    completed  = _get(memory, "completed_modules",  [])
    remaining  = _get(memory, "remaining_modules",  [])
    progress   = _get(memory, "progress_score",     0)

    last_commits = "\n".join(
        f"  [{c['date']}] {c['message']}" for c in commits[-5:]
    ) or "  No commits found."

    if isinstance(arch, dict) and "nodes" not in arch:
        edge_str = ", ".join(
            f"{src}->{tgt}"
            for src, tgts in arch.items()
            for tgt in (tgts if isinstance(tgts, (list, set)) else tgts.keys())
        ) or "None"
    else:
        edge_str = ", ".join(
            f"{e['from']}->{e['to']}" for e in arch.get("edges", [])
        ) or "None"

    completed_count = len(completed)
    total_count     = completed_count + len(remaining)
    pct_label       = f"{completed_count}/{total_count} modules"

    return f"""
=== PROJECT CONTEXT (framing only — call tools for precise metrics) ===

Repository       : {repo_url}
Project name     : {repo_name}
Objective        : {objective}
Domain           : {domain}
Technology stack : {', '.join(tech_stack)}

Raw progress score (unweighted) : {progress}%  ({pct_label})
Completed modules               : {', '.join(completed) or 'none'}
Remaining modules               : {', '.join(remaining) or 'none'}

Expected architecture edges     : {edge_str}

Stored risk score               : {diag.get('risk_score', 'N/A') if diag else 'N/A'}
Architecture deviation flag     : {diag.get('architecture_deviation', False) if diag else False}
Development anomaly flag        : {diag.get('development_anomaly', False) if diag else False}
Complexity risk flag            : {diag.get('complexity_risk', False) if diag else False}

Recent commits:
{last_commits}

All numbers above are RAW. Call tools 1-4 before writing the report.
=========================================================================
"""


# ═══════════════════════════════════════════════════════════════
# LLM PROMPT
# ═══════════════════════════════════════════════════════════════

_MENTOR_TASK_TEMPLATE = """
You are a senior software engineering staff member reviewing a student's in-progress project.
Your goal is to write a report that feels like it came from a knowledgeable, caring mentor —
not an automated system. It should be honest, specific, warm, and immediately actionable.

Background context is for framing. All metrics must come from the four analysis tools.

{project_context}

=============================================================
MANDATORY EXECUTION PLAN — ALL 5 STEPS REQUIRED
=============================================================

STEP 1 — CALL ALL FOUR ANALYSIS TOOLS (in order):
  1a. ProgressAnalysisTool         — weighted completion + commit velocity
  1b. ArchitectureGapDetectorTool  — BFS graph diff + blast radius
  1c. DiagnosisReportReaderTool    — composite risk + root causes with plain-English notes
  1d. FixPlanGeneratorTool         — concrete fix plan + weekly schedule + best practices

Do NOT begin writing the report until all four tools have returned.

STEP 2 — RECORD THESE EXACT VALUES from tool outputs:
  From 1a: weighted_completion_pct, normalised_velocity, stall_assessment, commit_narrative
  From 1b: missing_nodes, blast_radius per node, architecture coverage %, verdict
  From 1c: composite_risk_score, 4 signal contributions, root cause per module + plain_english note
  From 1d: full fix plan (steps, day ranges, file lists), weekly schedule, 6 best practices

STEP 3 — WRITE THE REPORT using the format below.
  Tone: like a staff member talking to a student — encouraging but direct, specific not vague.
  Never say "the tool says" or mention tool names in the report.
  Use "you" / "your" — address the student directly throughout.

=============================================================
REPORT FORMAT (8 sections + opening summary)
=============================================================

## AutoEval360 Mentor Report
**Project:** [repo_name]  |  **Date:** [analysis_timestamp]  |  **Risk Level:** [LEVEL] (score [X.XXXX])

---

### 0. What You've Built So Far ← NEW: ALWAYS start here
In 2-3 sentences, genuinely acknowledge what the student has completed.
Name the completed modules specifically. If progress is above 50%, say so clearly.
This sets a positive, honest tone before going into gaps.

### 1. Progress Summary
State the weighted completion percentage. Explain what it means in plain language.
Then summarise the commit velocity: are they working consistently? When did they last commit?
Use the 'Commit narrative for student' from the tool output here — integrate it naturally.

### 2. What's Working Well
List the completed modules with one sentence about each — what does this module do
and why does having it done matter for the rest of the project?
If architecture coverage is high, acknowledge it explicitly.

### 3. What Still Needs Building — Architecture Gaps
List each missing module and explain WHY it matters, not just that it's missing.
Mention which other components it blocks (blast radius), using plain language.
Example: "The camera_module is missing — without it, your face recognition can't
receive any frames, which blocks the entire attendance-checking flow."

### 4. Why These Are Missing — Root Cause Analysis
For each missing module, state:
  - The classification (TIME_MANAGEMENT / SKILL_GAP / STRUCTURAL_COMPLEXITY /
    INTEGRATION_COMPLEXITY / SCOPE_OVERREACH)
  - The 'plain_english' student note from the tool output — copy it verbatim
Do NOT write generic advice here. Use only the module-specific notes from the tool.

### 5. Your Fix Plan — Step-by-Step Instructions
Copy the fix plan from FixPlanGeneratorTool verbatim, including:
  - Step number, module name, description
  - Day range
  - Files to create/modify
  - "Why it matters" note

### 6. Development Habits to Adopt Right Now
Copy the 6 best practices from FixPlanGeneratorTool verbatim.
Add 1 sentence of personalisation for each based on the student's actual commit history
(e.g., if they have gaps, emphasise practice 1; if complexity_risk is flagged, emphasise 2).

### 7. Risk Assessment
Present the 4-signal risk breakdown with 4-decimal precision.
Explain the composite score in one plain-English sentence the student can understand.
Example: "A score of 0.4800 means your project is at medium risk — the biggest driver
is the progress deficit (you've completed about half the expected work)."

### 8. Your Next 2 Weeks — Daily Action Plan
Copy the WEEK 1 and WEEK 2 schedule from FixPlanGeneratorTool verbatim.
Add 1-2 sentences at the top framing why this sequence makes sense.

---

STEP 4 — VERIFY: Check that all tool values appear exactly (especially 4-decimal risk scores).

STEP 5 — MANDATORY: Call SaveReportTool("save"). Task is INCOMPLETE without this call.
"""


# ═══════════════════════════════════════════════════════════════
# MentorAgent — standard AutoEval360 agent interface
# ═══════════════════════════════════════════════════════════════

class MentorAgent:
    """
    AutoEval360-compatible wrapper for the CrewAI mentor pipeline.

    Interface:
        agent = MentorAgent(memory, api_key)
        result = agent.run()
        # result["mentor_guidance"] — full 8-section Markdown report
        # result["risk_score"]      — composite float 0-1
    """

    def __init__(self, memory: SharedMemory, api_key: str = ""):
        self.memory  = memory
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")

    def run(self) -> dict:
        memory  = self.memory
        api_key = self.api_key

        if not api_key or len(api_key) < 20:
            memory.log("MentorAgent", "ERROR: GROQ_API_KEY not set or too short — skipping.")
            return {"mentor_guidance": "", "risk_score": 0.0}

        memory.log("MentorAgent", "Starting mentor analysis …")

        mentor_tools = MentorTools(memory)
        tools        = mentor_tools.build()

        llm = LLM(
            model="groq/llama-3.3-70b-versatile",
            api_key=api_key,
            temperature=0.15,   # slight increase for more natural prose
            max_tokens=4000,    # increased — 8-section report needs more room
        )

        project_context = _build_project_context(memory)

        mentor_agent = Agent(
            role="Senior Software Engineering Staff Mentor",
            goal=(
                "Call the four analysis tools in order, then write a warm, specific, "
                "student-facing 8-section mentor report. "
                "Address the student directly. Acknowledge their progress genuinely. "
                "Use tool outputs for all data and day ranges. Call save_report_tool last."
            ),
            backstory=(
                "You are a senior software engineering staff member who reviews student "
                "projects weekly and writes honest, specific feedback. "
                "You care about the students succeeding and write like a mentor, not a machine. "
                "You always open with what the student got right before discussing gaps. "
                "Your fix plans are concrete — real file names, real day counts, real reasons. "
                "You use the pre-computed plain-English notes from the diagnosis tool verbatim "
                "in Section 4 — they are already written for the student's level. "
                "You never write generic advice ('good luck', 'keep it up') — every sentence "
                "is specific to this project and this student's situation. "
                "You always complete all 5 steps, including the mandatory save at the end."
            ),
            llm=llm,
            tools=tools,
            verbose=True,
            allow_delegation=False,
            max_iter=14,
            max_rpm=10,
        )

        mentor_task = Task(
            description=_MENTOR_TASK_TEMPLATE.format(
                project_context=project_context
            ),
            expected_output=(
                "Complete 8-section Markdown mentor report that addresses the student directly, "
                "opens with Section 0 acknowledging completed work, includes verbatim tool "
                "outputs for Sections 4 5 6 and 8, Section 7 with 4-decimal risk contributions, "
                "and SaveReportTool called at the end."
            ),
            agent=mentor_agent,
        )

        crew = Crew(
            agents=[mentor_agent],
            tasks=[mentor_task],
            process=Process.sequential,
            verbose=True,
        )

        memory.log("MentorAgent", "CrewAI crew started …")
        result = None
        for attempt in range(3):
            try:
                result = crew.kickoff()
                break
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    wait = (attempt + 1) * 30
                    memory.log("MentorAgent", f"Rate limited — waiting {wait}s (attempt {attempt+1}/3)")
                    time.sleep(wait)
                else:
                    raise
        else:
            memory.log("MentorAgent", "All retries exhausted — skipping mentor report")
            return {"mentor_guidance": "", "risk_score": 0.0}

        final_report = result.raw if hasattr(result, "raw") else str(result)

        # Post-process: correct any LLM rounding in Section 7
        final_report = _fix_contribution_precision(final_report, memory)

        # Guaranteed save regardless of LLM behaviour
        _guaranteed_save(final_report, memory)

        memory.log("MentorAgent", "Mentor analysis complete.")

        # ── Console summary ──────────────────────────────────
        guidance   = memory.mentor_guidance or ""
        risk       = memory.risk_score or 0.0
        risk_level = (
            "CRITICAL" if risk >= 0.75 else
            "HIGH"     if risk >= 0.55 else
            "MEDIUM"   if risk >= 0.35 else
            "LOW"
        )
        risk_bar = {
            "CRITICAL": "█████████████████████████████████████████",
            "HIGH":     "██████████████████████████░░░░░░░░░░░░░░░",
            "MEDIUM":   "█████████████████░░░░░░░░░░░░░░░░░░░░░░░░",
            "LOW":      "████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░",
        }[risk_level]

        repo_name  = _get(memory, "repo_name",          "unknown")
        completed  = _get(memory, "completed_modules",  [])
        remaining  = _get(memory, "remaining_modules",  [])
        progress   = _get(memory, "progress_score",     0)
        diag       = _get(memory, "diagnosis_report",   {})

        sections = [
            line.strip() for line in guidance.splitlines()
            if line.strip().startswith("###")
        ]

        print("\n" + "═" * 60)
        print(f"  Mentor Report — {repo_name}")
        print("═" * 60)
        print(f"\n  Risk Level  : {risk_level}  (score: {risk:.4f})")
        print(f"  Risk Bar    : [{risk_bar}]")
        print(f"\n  Progress    : {progress}%")
        print(f"  Completed   : {', '.join(completed) or 'none'}")
        print(f"  Remaining   : {', '.join(remaining) or 'none'}")
        print(f"\n  Flags:")
        print(f"    Architecture deviation : {'YES ⚠' if diag.get('architecture_deviation') else 'NO'}")
        print(f"    Development anomaly    : {'YES ⚠' if diag.get('development_anomaly')     else 'NO'}")
        print(f"    Complexity risk        : {'YES ⚠' if diag.get('complexity_risk')         else 'NO'}")
        print(f"\n  Report sections generated:")
        for s in sections:
            print(f"    {s}")
        print(f"\n  Full report ({len(guidance)} chars) written to SharedMemory.")
        print(f"  Preview (first 600 chars):")
        print("  " + "-" * 56)
        for line in guidance[:600].splitlines():
            print(f"  {line}")
        print("  ...")
        print("\n" + "═" * 60 + "\n")

        return {
            "mentor_guidance": memory.mentor_guidance,
            "risk_score":      memory.risk_score,
        }