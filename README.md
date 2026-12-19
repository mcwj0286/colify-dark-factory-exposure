# Colify Dark Factory — Exposure Track Submission

> **Event:** Dark Factory Hackathon (Starfield Labs × BAND, Dec 14–21, 2026)  
> **Team:** `Colify Dark Factory` — John Mok (`Ching Wang Mok`), Colify  
> **Track:** `exposure` (`stage-1/` through `stage-4/` — all 4 stages verified in `--mode isolated`)  
> **License:** MIT

This repository contains the complete, unmodified 4-stage submission built autonomously by our **5-seat heterogeneous BAND Desktop + Antigravity ACP coding factory** (`3 × Gemini 4 Neon High` on Planner / Plan Reviewer / Optimizer Builder 2 + `2 × Gemini 4 Hydrogen High` on API/UI Builder 1 / Checker) running our empirically validated **Six-Step Scientific Method Loop + Epistemic Skepticism** workflow — with **zero human steering** after each stage's single initial dispatch.

See [`FACTORY.md`](./FACTORY.md) for the complete factory architecture, heterogeneous model routing rationale, three-stage controlled ablation evidence (`Phase A` topology ladder → `Phase B` mental-model ladder → `Phase C` homogeneous Hydrogen vs heterogeneous Neon+Hydrogen **`26/26` unanimous sweep**), measured delivery times (`8h 08m 45s`), `$0` incremental API spend, and full reproducibility instructions.

## Repository Layout

```text
.
├── AGENTS.md                 # Generic standing mandate router for BAND seats
├── FACTORY.md                # Full factory architecture, 3-phase ablations, catches, costs & standup guide
├── LICENSE                   # MIT License
├── README.md                 # This submission overview & judge quickstart
├── usage.json                # Generated via `python -m harness usage` (ACP disclosure in FACTORY.md)
├── room-1.json               # Unchanged Band Console full-session export — Stage 1
├── room-2.json               # Unchanged Band Console full-session export — Stage 2
├── room-3.json               # Unchanged Band Console full-session export — Stage 3
├── room-4.json               # Unchanged Band Console full-session export — Stage 4
├── mandates/                 # 100% generic, zero-track-vocab standing mandates (Gate 1 matched)
│   ├── factory-planner.md
│   ├── factory-plan-reviewer.md
│   ├── factory-builder.md
│   ├── factory-builder-2.md
│   └── factory-checker.md
├── stage-1/                  # Self-contained Stage 1 service (Exact Rolling-Horizon SSP + WAL SQLite)
├── stage-2/                  # Self-contained Stage 2 service (+ Submodular Shared-Bundle + Dashboard UI)
├── stage-3/                  # Self-contained Stage 3 service (+ Action-Hypergraph Cohort Budget-Split + as_of)
└── stage-4/                  # Self-contained Stage 4 service (+ Semi-Markov Bayes Hypergraph + Bitemporal UI)
```

## Verified Results Snapshot

| Verification Gate | Result | Highlights |
|---|---|---|
| **Offline `harness check`** | **PASS (`0 problem(s)`)** | All 5 mandates 100% generic, 4/4 unchanged full room logs, reciprocal `@handle` teamwork, 0 secrets |
| **Isolated `harness run --all`** | **4 / 4 Stages Claimed** | `stage-1`..`stage-4` all `claimed: true` (`share: 1.0`, `highest_contiguous: 1..4`, `32/32` Stage 4 checks) |
| **Stage 1 & 2 Unified Benchmark** | **All-Time #1 (`30.71M` / `22.78M`)** | `10/10` seeds won vs All-Hydrogen · `9/9` hidden probes · S2 max req **`0.0633s`** (`2.5×` faster) |
| **Stage 3 & 4 Stress Audit** | **`16/16` Quarters PASS (`16/16` wins)** | `207,205` HTTP calls, `0` errors · up to **`-18.24%`** vs All-Hydrogen · `largest()` `0.405s` (S3) / `0.337s` (S4) |
| **Stage 4 Dashboard UI** | **PASS (`0` external reqs)** | Self-hosted bitemporal (`As Of` + `Known`) enterprise UI verified on desktop & mobile viewports |
| **Git & Room Integrity** | **Clean & Unmodified** | `52.9%` Builder / `47.1%` Builder 2 / `0%` Planner app LOC · `1` dispatch/room · `0` follow-ups · `0` ACP drops |

## What We Reused

- **Official Kickoff Repo (`starfield-buildathon-2026`):** Specifications, `world_1..4` simulators, and conformance harness used unmodified.
- **Standard Open-Source Runtime:** Python 3.12 standard library (including `sqlite3`) and `uvicorn` (raw ASGI — zero FastAPI/Pydantic/ORM frameworks; see `stage-*/requirements.txt`).
- **Generic Band Mandates:** Our own track-agnostic 5-seat Scientific Method Loop mandates (`mandates/`). All code in `stage-1/` through `stage-4/` was generated autonomously from scratch inside the recorded Band rooms.

## Judge Quickstart

Run the official harness commands from the kickoff repository (`starfield-buildathon-2026`), passing the path to a fresh clone of this repo (`REPO=/path/to/colify-dark-factory-exposure`):

```bash
# 1. Offline compliance & hygiene check (Gates 1, 2, mandates, transcripts, secrets)
python -m harness check "$REPO" --track exposure

# 2. Full isolated offline container verification across all 4 stages (enforces zero outbound network)
python -m harness run --track exposure --repo "$REPO" --all --mode isolated

# 3. Manual Stage 4 container build & live UI inspection (http://127.0.0.1:8080/dashboard; see stage-4/RUN.md)
docker build -t exposure-stage-4 "$REPO/stage-4"
docker run --rm -p 8080:8080 -e PORT=8080 -v exposure_data:/data exposure-stage-4
```
