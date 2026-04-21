# AutoGuide: AI-Driven Continuous Monitoring and Mentoring System

> An automated, multi-agent system that continuously monitors student software project repositories, evaluates implementation progress against proposals, and delivers structured AI-generated mentoring reports in real time.

**Authors:** Sugadharshanan H · Shewak N · Deiva Raja B · Varun M  
**Institution:** Department of Information Science and Technology, College of Engineering Guindy, Anna University, Chennai – 600 025  
**Submitted:** November 2025  

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Core Layers](#core-layers)
  - [Input Layer](#1-input-layer)
  - [Proposal Intelligence Layer](#2-proposal-intelligence-layer)
  - [Repository Processing Layer](#3-repository-processing-layer)
  - [Multi-Agent Analysis Layer](#4-multi-agent-analysis-layer)
- [Algorithms and Mathematics](#algorithms-and-mathematics)
  - [HMAC-SHA256 Webhook Verification](#hmac-sha256-webhook-verification)
  - [Ratcliff/Obershelp Change Similarity](#ratcliffoberhelp-change-similarity)
  - [Tool 1 — Jaccard Similarity (Architecture Coverage)](#tool-1--jaccard-similarity-architecture-coverage)
  - [Tool 2 — AST Cyclomatic Complexity + Sigmoid Normalization](#tool-2--ast-cyclomatic-complexity--sigmoid-normalization)
  - [Tool 3 — Graph Edge Coverage (Dependency Coverage)](#tool-3--graph-edge-coverage-dependency-coverage)
  - [Tool 4 — EWMA Commit Activity Analyzer](#tool-4--ewma-commit-activity-analyzer)
  - [Weighted Progress Score](#weighted-progress-score)
  - [Coordinator Utility-Based Scheduling](#coordinator-utility-based-scheduling)
  - [Diagnosis Composite Risk Score](#diagnosis-composite-risk-score)
- [Multi-Agent Design](#multi-agent-design)
  - [Shared Memory](#shared-memory)
  - [Coordinator / Orchestrator](#coordinator--orchestrator)
  - [Repo Agent](#repo-agent)
  - [Progress Agent](#progress-agent)
  - [Diagnosis Module](#diagnosis-module)
  - [Mentor Agent](#mentor-agent)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the System](#running-the-system)
- [API Reference](#api-reference)
- [Dashboard](#dashboard)
- [Mentor Report Format](#mentor-report-format)
- [Evaluation Metrics](#evaluation-metrics)
- [Research Background](#research-background)
- [References](#references)

---

## Overview

AutoGuide is an AI-driven system that provides **continuous, automated monitoring and mentoring** for student software projects throughout their development lifecycle. Instead of relying on manual, periodic faculty reviews, AutoGuide reacts to every GitHub commit in real time, evaluates both the proposal document and the repository code, and produces a structured mentoring report for the student.

The system combines:
- **Natural Language Processing** — to parse proposal documents (PDF, PPTX, DOCX) and extract expected architecture
- **Webhook-based repository monitoring** — to track every GitHub commit as it happens
- **Multi-algorithm progress evaluation** — four mathematical tools combining Jaccard similarity, AST analysis, dependency graph coverage, and EWMA commit trends
- **LLM-powered multi-agent reasoning** — using Llama 3.3 70B (via Groq) inside a CrewAI ReAct loop
- **Flask REST API + real-time dashboard** — delivering results to students as commits arrive

---

## Problem Statement

Faculty in large academic departments face a mounting challenge: manually reviewing student software projects involves reading proposals, inspecting codebases, and verifying whether what was planned was actually built. When tens or hundreds of projects run simultaneously, this process becomes:

- **Time-consuming** — reading and cross-referencing proposal documents with code takes significant faculty time
- **Inconsistent** — different evaluators may apply different standards
- **Delayed** — feedback arrives too late to correct course mid-development
- **Disconnected** — existing tools (plagiarism checkers, static analyzers) work on either documents or code, never both together

AutoGuide addresses this gap by **bridging proposal documents and repository code** in a single automated pipeline, providing continuous feedback rather than end-of-cycle evaluation.

---

## System Architecture

AutoGuide is organized into four major layers connected through a centralized Shared Memory store:

```
┌────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                         │
│         Project Proposal (PDF/PPTX/DOCX)  +  GitHub Repo  │
└────────────────────────┬───────────────────────────────────┘
                         │
          ┌──────────────▼──────────────┐
          │   PROPOSAL INTELLIGENCE     │
          │  Text Extraction            │
          │  NLP Segmentation           │
          │  LLM Idea Extraction        │
          │  Architecture Graph Builder │
          └──────────────┬──────────────┘
                         │
          ┌──────────────▼──────────────┐
          │   REPOSITORY PROCESSING     │
          │  Webhook (HMAC-SHA256)      │
          │  Patch Extraction           │
          │  Change Similarity          │
          │  Architecture Mapper        │
          └──────────────┬──────────────┘
                         │
          ┌──────────────▼──────────────┐
          │     MULTI-AGENT LAYER       │
          │  Coordinator/Orchestrator   │
          │  Progress Agent (4 tools)   │
          │  Diagnosis Module           │
          │  Mentor Agent               │
          └──────────────┬──────────────┘
                         │
          ┌──────────────▼──────────────┐
          │    STUDENT DASHBOARD        │
          │    Flask REST API           │
          │    Real-time Updates        │
          └─────────────────────────────┘
```

All inter-layer communication is through a **thread-safe Shared Memory dataclass** — no agent calls another agent directly.

---

## Core Layers

### 1. Input Layer

Accepts two primary inputs:

| Input | Formats | Ingestion |
|---|---|---|
| Project Proposal | PDF, DOCX, PPTX | PyPDF2, python-docx, python-pptx |
| GitHub Repository | Any public/private repo | GitHub REST API + Webhooks |

GitHub Webhooks are authenticated via HMAC-SHA256 signature verification before any payload is processed.

---

### 2. Proposal Intelligence Layer

Converts the raw proposal document into a structured knowledge representation.

**Steps:**

1. **Text Extraction** — Format-specific parsers extract raw text. Layout analysis merges semantically related lines and reconstructs paragraphs.

2. **Segmentation** — Regular expressions (`^chapter\s+\d+`, `^section\s+\d+`, `^\d+\.`) identify structural headings. Sentence embeddings recognize section labels (Objectives, Modules, Methodology, Tech Stack) even in non-standard styles. Noise (page numbers, team names, slide footers) is removed via token-level checks.

3. **Idea Extraction (LLM)** — Llama 3.3 70B interprets segmented text to identify domain-specific module names and dependency relationships.

4. **Architecture Graph Builder** — Constructs a directed graph `G = (V, E)` where:
   - Each vertex `v ∈ V` = a domain-specific module (e.g., face detection, attendance marking)
   - Each directed edge `(u → v) ∈ E` = a dependency from module `u` to module `v`
   - Stored as a Python adjacency dict: `{source: [target1, target2, ...]}`
   - Written to Shared Memory as `architecture_graph` and `expected_modules`

This graph becomes the **evaluation ground truth** for all downstream analysis.

---

### 3. Repository Processing Layer

Monitors the live GitHub repository and processes every verified commit.

**Components:**

- **Webhook Verification (HMAC-SHA256)** — cryptographically verifies every incoming event
- **Patch Extraction** — stores only the delta (diff) between parent and child commits; recursively reconstructs any file at any historical point
- **Change Significance Classifier (Ratcliff/Obershelp)** — distinguishes major feature additions from trivial whitespace/comment changes
- **Architecture Mapper** — maps changed files to expected modules using filename patterns, directory structure, and import statement analysis; writes `repository_modules` and `dependency_graph` to Shared Memory

Only commits classified as **major** trigger the full downstream analysis pipeline.

---

### 4. Multi-Agent Analysis Layer

The core intelligence of AutoGuide. Three specialized agents coordinated by a Coordinator, all communicating exclusively through Shared Memory.

See [Multi-Agent Design](#multi-agent-design) below.

---

## Algorithms and Mathematics

### HMAC-SHA256 Webhook Verification

Every incoming GitHub webhook payload is verified before processing:

```
VerifySignature(payload, received_signature, secret):
    computed_hash      = HMAC_SHA256(secret, payload)
    expected_signature = "sha256=" + computed_hash
    if hmac.compare_digest(expected_signature, received_signature):
        return TRUE   // proceed to Patch Extraction
    else:
        return FALSE  // reject with HTTP 403 Forbidden
```

`hmac.compare_digest` is used (constant-time comparison) to prevent timing-based side-channel attacks. Rejected events receive an HTTP 403 response.

---

### Ratcliff/Obershelp Change Similarity

Measures the magnitude of each code change to distinguish meaningful commits from trivial ones:

```
Similarity = (2 × matches) / (|A| + |B|)
```

Where `|A|` and `|B|` are character lengths of the two code versions and `matches` is the total number of characters in all recursively found common substrings.

| Similarity | Classification | Downstream action |
|---|---|---|
| < 0.50 | Major feature addition | Trigger full analysis |
| 0.50 – 0.85 | Minor edit / refactoring | Partial update |
| > 0.85 | Trivial change | Skip downstream analysis |

---

### Tool 1 — Jaccard Similarity (Architecture Coverage)

Measures how much of the expected project architecture has been implemented:

```
J(A, B) = |A ∩ B| / |A ∪ B|
```

Where:
- `A` = set of expected modules (from proposal)
- `B` = set of detected modules (from repository)

| J value | Meaning |
|---|---|
| 1.0 | Every expected module implemented, no extras |
| 0.0 | No overlap at all |

**Outputs:** `architecture_coverage` (Jaccard score), `matched_modules`, `missing_modules`

---

### Tool 2 — AST Cyclomatic Complexity + Sigmoid Normalization

Evaluates whether each module contains real implementation or is merely a stub. Three raw metrics are extracted from the AST for each module:

```
score_module = 0.5 × (1 − e^(−CC/8))
             + 0.3 × min(LOC / 200, 1)
             + 0.2 × min(FN / 8, 1)
```

Where:
- `CC` = cyclomatic complexity (exponential saturation prevents dominance)
- `LOC` = lines of code (linearly normalized, clamped to [0,1])
- `FN` = function count (linearly normalized, clamped to [0,1])

**Module classification** (default threshold = 4):

| Condition | Status |
|---|---|
| CC ≥ threshold + 2 | Fully implemented |
| CC ≥ threshold | Partially implemented |
| CC < threshold | Stub or empty |

**Overall code structure score:**

```
code_structure_score = (1 / |M|) × Σ score_m   for all m ∈ M
```

---

### Tool 3 — Graph Edge Coverage (Dependency Coverage)

Compares expected module dependency edges against actual import-based edges detected in the repository:

```
dependency_coverage = |E_actual ∩ E_expected| / |E_expected|
```

Where:
- `E_expected` = directed edges from the proposal architecture graph
- `E_actual` = directed edges extracted from repository import relationships

**Outputs:** `dependency_coverage` score, `missing_connections` dict (source → list of missing targets)

---

### Tool 4 — EWMA Commit Activity Analyzer

Evaluates development velocity using an Exponential Weighted Moving Average over weekly commit counts:

```
S_t = α × X_t + (1 − α) × S_{t−1},   α = 0.3
```

Where `X_t` = raw commit count in week `t`, `S_t` = smoothed value.

**Activity score:** `min(S_T / 5.0, 1.0)` (5 commits/week = target active rate)

**Trend classification:**

| Condition | Trend |
|---|---|
| Second-half EWMA mean > first-half × 1.15 | Increasing |
| Second-half EWMA mean < first-half × 0.85 | Decreasing |
| Otherwise | Stable |

**Development status:**

| 3-week rolling average | Status |
|---|---|
| ≥ 3 | Active |
| ≥ 1 | Slowing |
| < 1 | Stalled |

---

### Weighted Progress Score

After all four tools complete, a linear combination produces the final score:

```
progress_score = 0.40 × arch_coverage
               + 0.25 × code_structure
               + 0.20 × dep_coverage
               + 0.15 × activity_score
```

**Weight rationale:**

| Dimension | Weight | Reason |
|---|---|---|
| Architecture coverage | 0.40 | Directly measures whether proposed modules were built |
| Code structure | 0.25 | Distinguishes real implementations from empty stubs |
| Dependency coverage | 0.20 | Verifies modules are correctly interconnected |
| Activity score | 0.15 | Captures whether development is still active |

All sub-scores ∈ [0, 1], so `progress_score` ∈ [0, 1] and reads directly as a completion percentage.

A **pure-algorithm fallback** replicates the same mathematics if the LLM output cannot be parsed, ensuring results always produce even under Groq rate-limiting or model unavailability.

---

### Coordinator Utility-Based Scheduling

The Coordinator selects which agent to run next:

```
score(a) = dependency_readiness(a) + waiting_time_factor(a) + anomaly_priority(a)
```

| Term | Formula | Purpose |
|---|---|---|
| `dependency_readiness(a)` | 1.0 if all required Shared Memory fields are populated, else 0 | Prevents agents from running before their inputs exist |
| `waiting_time_factor(a)` | min(t_wait / 60, 1.0) | Prevents starvation of long-waiting agents |
| `anomaly_priority(a)` | +0.5 bonus to Diagnosis Agent if `progress_score < 0.4` | Fast-tracks diagnosis for low-progress projects |

The agent with the highest score among all dependency-ready candidates is selected.

---

### Diagnosis Composite Risk Score

Three independent risk flags are evaluated and aggregated:

| Flag | Condition | Weight |
|---|---|---|
| Architecture deviation | `(1 − dependency_coverage) > 0.5` | +0.40 |
| Development anomaly | `dev_status ∈ {stalled, decreasing}` AND `progress_score < 0.4` | +0.35 |
| Complexity risk | `stub_count / |modules| > 0.5` | +0.25 |

```
risk_score = Σ weights of triggered flags
```

`risk_score` ∈ [0.0, 1.0]. Written to Shared Memory as `diagnosis_report`.

---

## Multi-Agent Design

Every agent follows the **Sense–Reason–Plan–Act (SRPA)** loop using the **CrewAI ReAct** framework:

| Phase | Action |
|---|---|
| **Sense** | Read required fields from Shared Memory; collect tool outputs from previous iterations |
| **Reason** | LLM (Llama 3.3 70B via Groq) performs chain-of-thought reasoning over context |
| **Plan** | Select appropriate tool call with correct input arguments |
| **Act** | Execute tool; receive structured JSON output; update Shared Memory; loop back to Sense |

The loop terminates when the agent has sufficient evidence to produce its final structured output. Results are written to Shared Memory and completion is signalled to the Coordinator.

---

### Shared Memory

Central thread-safe Python dataclass. All agents read and write exclusively through this object.

```python
@dataclass
class SharedMemory:
    # Proposal fields
    proposal_text: str = ""
    technology_stack: list = field(default_factory=list)
    domain: str = ""
    architecture_graph: dict = field(default_factory=dict)
    expected_modules: list = field(default_factory=list)

    # Repository fields
    repo_state: dict = field(default_factory=dict)
    repository_modules: list = field(default_factory=list)
    dependency_graph: dict = field(default_factory=dict)
    commit_history: list = field(default_factory=list)
    ast_features: dict = field(default_factory=dict)

    # Progress fields
    progress_score: float = 0.0
    completed_modules: list = field(default_factory=list)
    remaining_modules: list = field(default_factory=list)

    # Diagnosis / Mentor fields
    diagnosis_report: dict = field(default_factory=dict)
    risk_score: float = 0.0
    mentor_guidance: str = ""
    alerts: list = field(default_factory=list)

    # Audit
    execution_log: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def update(self, key: str, value):
        with self._lock:
            setattr(self, key, value)

    def log(self, agent_name: str, message: str):
        with self._lock:
            self.execution_log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": agent_name,
                "message": message
            })
```

`update()` acquires the threading lock before every write, preventing concurrent corruption. `log()` provides a full audit trail for debugging.

---

### Coordinator / Orchestrator

Manages the agent execution sequence using utility-based scheduling. Maintains:
- A registry of all agents and their Shared Memory dependency conditions
- A per-agent waiting-time counter

Schedules agents dynamically based on dependency readiness, wait time, and anomaly urgency. Ensures the Diagnosis Agent is fast-tracked whenever `progress_score < 0.4`.

---

### Repo Agent

Handles webhook verification (HMAC-SHA256), patch extraction, file reconstruction, change significance classification (Ratcliff/Obershelp), and architecture mapping. Runs on every incoming verified GitHub push event. Updates `repository_modules`, `dependency_graph`, `commit_history`, and `ast_features` in Shared Memory.

---

### Progress Agent

Invokes the four evaluation tools in sequence:

1. Repository Scanner Tool → Jaccard Similarity → `architecture_coverage`
2. AST Complexity Analyzer → Cyclomatic complexity + sigmoid → `code_structure_score`
3. Dependency Graph Tool → Graph edge coverage → `dependency_coverage`
4. Commit Activity Analyzer → EWMA → `activity_score`

Computes `progress_score` via the weighted formula and writes `completed_modules`, `remaining_modules`, `missing_connections`, `development_status`, and `trend` to Shared Memory.

---

### Diagnosis Module

Reads post-Progress-Agent Shared Memory and performs deeper root-cause analysis across three risk dimensions:

- **Architecture deviation** — dependency coverage below threshold
- **Development anomaly** — stalled/decreasing commits + low progress score
- **Complexity risk** — majority of modules are stubs or empty

Produces a `diagnosis_report` dict and `risk_score` float in Shared Memory.

---

### Mentor Agent

Final stage in the pipeline. Reads the complete Shared Memory state and produces a structured Markdown mentoring report. Configuration:
- Model: Llama 3.3 70B (Groq)
- Temperature: 0.1 (deterministic, evidence-based output)
- Max reasoning iterations: 6
- Rate limit: 10 requests/minute (Groq free-tier compliant)

Follows a structured 7-step chain-of-thought reasoning process and produces an **eight-section report** (see [Mentor Report Format](#mentor-report-format)).

---

## Technology Stack

| Component | Technology |
|---|---|
| Agent Framework | CrewAI (ReAct loop, tool integration, crew orchestration) |
| Large Language Model | Llama 3.3 70B Versatile via Groq Inference API |
| Repository Monitoring | GitHub Webhooks (HMAC-SHA256), GitHub REST API |
| Code Parsing | Python `ast` module, Tree-sitter |
| Graph Analysis | NetworkX-compatible adjacency dicts |
| Backend API | Flask, Flask-CORS |
| Frontend | HTML dashboard consuming Flask REST API |
| Storage | JSON / Python dataclass (SharedMemory) |
| Document Parsing | PyPDF2, python-pptx, python-docx |
| NLP | Sentence embeddings, regex-based segmentation |

---

## Project Structure

```
autoguide/
├── main.py                          # Entry point — starts Flask and Coordinator
├── config.py                        # Environment variables and configuration
├── shared_memory.py                 # Thread-safe SharedMemory dataclass
│
├── proposal_intelligence/
│   ├── text_extractor.py            # PDF/DOCX/PPTX parsing and NLP segmentation
│   ├── segmentation.py              # Algorithm 4.1 — Proposal Segmentation
│   └── architecture_graph.py        # Algorithm 4.2 — Architecture Graph Builder
│
├── repository_processing/
│   ├── webhook_handler.py           # Flask webhook endpoint
│   ├── hmac_verification.py         # Algorithm 4.3 — HMAC-SHA256 verification
│   ├── patch_extractor.py           # Algorithm 4.4 — Recursive file reconstruction
│   ├── change_classifier.py         # Algorithm 4.5 — Ratcliff/Obershelp classifier
│   └── architecture_mapper.py       # Algorithm 4.6 — File-to-module assignment
│
├── agents/
│   ├── coordinator.py               # Algorithm 4.12 — Utility-based scheduling
│   ├── repo_agent.py                # Repository monitoring agent
│   ├── progress_agent.py            # Progress evaluation agent
│   ├── diagnosis_module.py          # Algorithm 4.13 — Risk score computation
│   └── mentor_agent.py              # Structured report generation
│
├── tools/
│   ├── repository_scanner.py        # Algorithm 4.7 — Jaccard Similarity
│   ├── ast_complexity_analyzer.py   # Algorithm 4.8 — AST complexity scoring
│   ├── dependency_graph_tool.py     # Algorithm 4.9 — Graph edge coverage
│   ├── commit_activity_analyzer.py  # Algorithm 4.10 — EWMA analysis
│   └── progress_score.py            # Algorithm 4.11 — Weighted progress score
│
├── api/
│   └── routes.py                    # Flask REST API endpoints
│
├── frontend/
│   ├── index.html                   # Student-facing dashboard
│   ├── dashboard.js                 # Real-time polling / WebSocket updates
│   └── styles.css                   # Dashboard styling
│
├── tests/
│   ├── test_jaccard.py
│   ├── test_ast_analyzer.py
│   ├── test_webhook_verification.py
│   ├── test_progress_score.py
│   └── test_coordinator.py
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- A GitHub repository to monitor
- A Groq API key (free tier works; rate limit of 10 req/min is handled automatically)
- `ngrok` or a publicly accessible URL for receiving GitHub webhooks during local development

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-org>/autoguide.git
cd autoguide

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment template
cp .env.example .env
```

### requirements.txt

```
flask>=3.0.0
flask-cors>=4.0.0
crewai>=0.28.0
groq>=0.9.0
PyPDF2>=3.0.0
python-pptx>=0.6.23
python-docx>=1.1.0
networkx>=3.2.0
tree-sitter>=0.21.0
sentence-transformers>=2.7.0
requests>=2.31.0
python-dotenv>=1.0.0
hmac
```

---

## Configuration

Copy `.env.example` to `.env` and fill in the values:

```env
# Groq API — LLM inference for all agents
GROQ_API_KEY=gsk_...

# GitHub — for REST API access to the monitored repository
GITHUB_TOKEN=ghp_...
GITHUB_REPO_OWNER=your-org
GITHUB_REPO_NAME=student-project-repo

# Webhook secret — must match the secret set in GitHub repo settings
GITHUB_WEBHOOK_SECRET=your_webhook_secret_here

# Flask server
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=false

# Progress thresholds
AST_COMPLEXITY_THRESHOLD=4          # Cyclomatic complexity stub detection threshold
EWMA_ALPHA=0.3                       # Smoothing factor for commit activity
EWMA_TARGET_COMMITS_PER_WEEK=5      # Normalisation denominator for activity score
PROGRESS_ANOMALY_THRESHOLD=0.4      # Below this, Diagnosis Agent is fast-tracked

# Progress score weights (must sum to 1.0)
WEIGHT_ARCH_COVERAGE=0.40
WEIGHT_CODE_STRUCTURE=0.25
WEIGHT_DEP_COVERAGE=0.20
WEIGHT_ACTIVITY_SCORE=0.15

# Mentor Agent
MENTOR_MAX_ITERATIONS=6
MENTOR_RATE_LIMIT_RPM=10
MENTOR_TEMPERATURE=0.1
```

### GitHub Webhook Setup

1. Go to your GitHub repository → **Settings** → **Webhooks** → **Add webhook**
2. Set **Payload URL** to `https://<your-public-url>/webhook`
3. Set **Content type** to `application/json`
4. Set **Secret** to the same value as `GITHUB_WEBHOOK_SECRET` in your `.env`
5. Select **Just the push event**
6. Click **Add webhook**

---

## Running the System

### Start the AutoGuide server

```bash
python main.py
```

The system will:
1. Start the Flask server on the configured host/port
2. Initialize the Shared Memory dataclass
3. Start the Coordinator scheduling loop in a background thread
4. Begin listening for GitHub webhook events at `/webhook`

### Upload a Project Proposal

```bash
curl -X POST http://localhost:5000/api/proposal \
  -F "file=@/path/to/proposal.pdf"
```

Accepted formats: `.pdf`, `.docx`, `.pptx`

### Trigger Manual Analysis (optional)

```bash
curl -X POST http://localhost:5000/api/analyze
```

The system will also trigger automatically on every GitHub push event.

### Open the Dashboard

Navigate to `http://localhost:5000` in a browser. The dashboard polls for updates and refreshes as new commits arrive.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/webhook` | Receives GitHub push events (HMAC-SHA256 verified) |
| `POST` | `/api/proposal` | Upload a proposal document (PDF/DOCX/PPTX) |
| `GET` | `/api/status` | Returns current Shared Memory state as JSON |
| `GET` | `/api/progress` | Returns the latest `progress_score` and sub-scores |
| `GET` | `/api/modules` | Returns `completed_modules` and `remaining_modules` |
| `GET` | `/api/diagnosis` | Returns the `diagnosis_report` and `risk_score` |
| `GET` | `/api/report` | Returns the full Mentor Agent Markdown report |
| `GET` | `/api/architecture` | Returns the proposal architecture graph |
| `GET` | `/api/commits` | Returns commit history with EWMA smoothed series |
| `POST` | `/api/analyze` | Manually triggers a full analysis cycle |

---

## Dashboard

The student-facing dashboard (served at `/`) provides a real-time view of:

- **Progress score** — overall weighted score (0–100%)
- **Architecture coverage** — Jaccard similarity bar
- **Code structure score** — AST complexity summary
- **Dependency coverage** — graph edge coverage
- **Development activity** — EWMA trend chart with status label
- **Module status table** — per-module implementation status (fully implemented / partially / stub)
- **Missing connections** — architecture gaps listed with source → expected target
- **Mentor report panel** — rendered Markdown of the latest eight-section mentor report
- **Risk assessment** — risk score with architecture deviation / development anomaly / complexity risk flags

The dashboard polls `/api/status` every 30 seconds and highlights changes since the last update.

---

## Mentor Report Format

The Mentor Agent produces a structured eight-section Markdown report saved to disk and displayed on the dashboard. Each section is generated from verified tool outputs — the agent is configured to never invent facts not supported by Shared Memory data.

```markdown
# AutoGuide Mentoring Report
**Project:** <project_title>
**Generated:** <timestamp>
**Progress Score:** <X>% (<weighted_score>/1.0)

---

## 1. Progress Summary
Overall completion percentage, development status (active/slowing/stalled),
trend direction, and a one-paragraph human-readable assessment.

## 2. Implemented Modules
List of modules detected in the repository with their implementation status
(fully implemented / partially implemented / stub or empty) and complexity scores.

## 3. Missing Modules and Architecture Gaps
Every missing module and every missing dependency edge, listed as:
  source_module → expected_target  |  Reason: <Module not implemented / stub / import missing>

## 4. Root Cause Analysis
For each gap: whether the likely cause is a skill gap, time management issue,
or structural complexity overrun, with evidence from tool outputs.

## 5. Step-by-Step Fix Instructions
A numbered, prioritized list of concrete actions specific to the student's technology stack.

## 6. Development Best Practices
Targeted recommendations based on detected anomalies (e.g., commit frequency advice
if activity is stalling; modular decomposition advice if stub count is high).

## 7. Risk Assessment Summary
Risk score with breakdown: architecture deviation flag, development anomaly flag,
complexity risk flag, and their individual contributions.

## 8. Priority Action List for the Next Two Weeks
Specific, time-boxed tasks the student should complete before the next review cycle.
```

---

## Evaluation Metrics

AutoGuide produces the following quantitative outputs on every analysis cycle:

| Metric | Range | Formula |
|---|---|---|
| Architecture coverage | [0, 1] | Jaccard similarity (expected vs detected modules) |
| Code structure score | [0, 1] | Mean AST sigmoid score across all modules |
| Dependency coverage | [0, 1] | Matched edges / expected edges |
| Activity score | [0, 1] | min(EWMA_final / 5.0, 1.0) |
| **Progress score** | **[0, 1]** | **Weighted linear combination of above** |
| Architecture deviation | [0, 1] | 1 − dependency_coverage |
| Risk score | [0, 1] | Sum of triggered risk flag weights |

---

## Research Background

AutoGuide is grounded in a literature survey covering nine research areas:

- **LLM-Based Multi-Agent Systems** — Gupta et al. (TOSEM 2025): multi-agent cooperation through iterative observe-plan-execute cycles
- **Multi-Agent Frameworks** — Alkhateeb et al. (IEEE Access 2025): orchestration layers, shared memory, modular agent design
- **Software Architecture Analysis** — Kazman et al. (TSE 2025): dependency graphs for architecture reasoning
- **AST Analysis and Code Complexity** — Romano et al. (TOSEM 2025): AST metrics for complexity and maintainability prediction
- **Similarity Measures** — Li et al. (IEEE TIFS 2025): efficient Jaccard similarity estimation via optimized hashing
- **AI-Driven Software Engineering** — Harman & Zhang (TOSEM 2025): agentic reasoning with sense-plan-act cycles
- **Secure Authentication** — Nguyen et al. (ACM Surveys 2025): HMAC-based webhook authentication
- **Commit Activity Analysis** — Zimmermann et al. (ESE 2025): commit patterns as indicators of software evolution
- **LLM-Assisted Code Analysis** — Chen et al. (ACM Surveys 2025): combining LLM reasoning with deterministic static analysis

**Research gap addressed:** Most existing tools analyze either source code or documentation in isolation. AutoGuide is one of the first systems to bridge natural language project proposals with repository code in a unified, continuously updating pipeline.

---

## References

[1] A. Gupta, R. Singh, and T. Chen, "LLM-Based Multi-Agent Systems for Software Engineering: Literature Review, Vision, and the Road Ahead," *ACM TOSEM*, 2025. https://dl.acm.org/doi/10.1145/3712003

[2] M. Alkhateeb, S. Alqahtani, and L. Wang, "Multi-Agent Systems: A Survey About Its Components, Framework and Workflow," *IEEE Access*, vol. 12, 2025. https://ieeexplore.ieee.org/document/10546975/

[3] R. Kazman, P. Avgeriou, and J. Klein, "ArchHypo: Managing Software Architecture Uncertainty Using Hypotheses Engineering," *IEEE TSE*, vol. 51, pp. 430–448, 2025.

[4] D. Romano, S. Di Penta, and G. Bavota, "The Good, the Bad, and the Monstrous: Predicting Highly Change-Prone Source Code Methods at Their Inception," *ACM TOSEM*, vol. 34, no. 7, 2025. https://dl.acm.org/doi/10.1145/3715006

[5] J. Li, X. Zhang, and Y. Wang, "Horse-MinHash: High-Performance and Secure Jaccard Similarity Estimation for Cloud Storage," *IEEE TIFS*, 2025. https://ieeexplore.ieee.org/document/11081461/

[6] M. Harman and Y. Zhang, "The Future of AI-Driven Software Engineering," *ACM TOSEM*, vol. 34, Article 1, 2025. https://dl.acm.org/doi/10.1145/3708477

[7] L. Nguyen, H. Kim, and P. Kumar, "IoT Authentication Protocols: Challenges and Comparative Analysis," *ACM Computing Surveys*, vol. 57, 2025. https://dl.acm.org/doi/10.1145/3703444

[8] T. Zimmermann, C. Bird, and N. Nagappan, "Information-Theoretic Detection of Unusual Source Code Changes," *Empirical Software Engineering*, vol. 30, no. 5, 2025. https://doi.org/10.1007/s10664-025-10644-y

[9] S. Newman, M. Fowler, and J. Lewis, "Refactoring Microservices to Microservices in Support of Evolutionary Design," *IEEE TSE*, vol. 51, pp. 484–502, 2025.

[10] K. Chen, Y. Liu, and A. Sharma, "LLMs in Software Security: A Survey of Vulnerability Detection Techniques and Insights," *ACM Computing Surveys*, 2025. https://dl.acm.org/doi/10.1145/3769082

---

*AutoGuide — Department of Information Science and Technology, College of Engineering Guindy, Anna University, Chennai 600 025*
