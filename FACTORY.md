# Colify Dark Factory

> **Event:** Dark Factory Hackathon (Starfield Labs x BAND, Dec 14–21, 2026)  
> **Builder:** John Mok (`Ching Wang Mok`) · Colify  
> **License:** MIT

## Architecture

This factory coordinates up to **five independent coding-agent seats** inside per-stage **BAND Desktop** rooms (`room-1.json` … `room-4.json`) using strict `@handle` routing, dynamic disjoint work partitioning, sibling `git worktree` parallel isolation, and **zero human steering** after job dispatch.

```text
[Human posts one self-contained stage dispatch in a fresh BAND Room]
                               │
                               ▼
                 ┌───────────────────────────┐
                 │      Factory Planner      │  Spec analysis, architecture,
                 │  (Design + Disjoint Plan) │  frozen interface contract &
                 └─────────────┬─────────────┘  non-overlapping file map
                               │ 1 bounded pre-exec review round
                               ▼
                 ┌───────────────────────────┐
                 │   Factory Plan Reviewer   │  Audits spec gaps & lane overlaps;
                 │ (S2-Lite + External Probe)│  writes external spec-gap probe
                 └──────┬─────────────┬──────┘  in parallel (zero idle time)
                        │ APPROVED    │ probe path -> Checker
          ┌─────────────┴─────────────┤
          ▼ (git worktree lane 1)     ▼ (git worktree lane 2)
┌───────────────────┐       ┌───────────────────┐
│  Factory Builder  │       │ Factory Builder 2 │  Identical generic worker pool
│ (Disjoint Lane 1) │       │ (Disjoint Lane 2) │  (zero persona fluff; dynamic
└─────────┬─────────┘       └─────────┬─────────┘   prompt-driven partitioning)
          └─────────────┬─────────────┘
                        ▼ (Planner merges branches + removes worktrees)
                 ┌───────────────────────────┐
                 │      Factory Checker      │  Blind verification: isolated
                 │ (S3-Lite Blind Gatekeeper)│  offline harness + spec-gap probe
                 └──────┬─────────────┬──────┘  + held-out baseline benchmark
                        │ FAIL        │ PASS
         (bounded <=2   │             ▼
          fix rounds -> │      [Stage Pass Certificate ->
          Planner)      │       Stage folder frozen forever]
```

### Core Design Principles

1. **No Unreviewed Single-Agent Change:** Every stage passes two independent gates — a bounded single-round pre-execution design/plan audit (`Factory Plan Reviewer`) before coding starts, and blind isolated post-integration verification (`Factory Checker`) before certification.
2. **Dynamic Work Partitioning Over Roleplay Personas:** `Factory Builder` and `Factory Builder 2` are identical generic implementation seats with zero rigid domain personas. For each stage, `Factory Planner` dynamically partitions non-overlapping modules (e.g., core persistence/API vs optimization/UI subsystems) behind a frozen interface contract, giving each builder its own sibling `git worktree` strictly outside the result repository and merging cleanly before handoff so zero nested `.git` directories ever enter a stage folder.
3. **Clean-Room Per-Stage Rooms (`room-1.json` … `room-4.json`):** Running each stage in a fresh BAND room physically enforces stage-spec isolation (no later stage spec is ever opened before the prior stage freezes) AND resets every seat's context window back to Turn-0 baseline (`~18K–38K` tokens), mitigating long-session `agy acp` turn-finalization drops (`0.943%/turn` measured across 742 turns).
4. **Swappable Generic Workflow Packs (`mandate-packs/`):** The same 5-seat roster runs three 100% generic, zero-track-vocabulary workflow variants via [`scripts/sync_seat_mandates.py`](./scripts/sync_seat_mandates.py):
   - **`combo-a-acos` (ACOS Substantial Change):** Research → Design + Disjoint Plan → S2-Lite Plan Review → Parallel `G3` Worktree Builders → S3-Lite Blind Verification → Bounded Repair (`<=2` rounds).
   - **`combo-b-scientific` (Six-Step Scientific Method Loop):** Observation & Question → Background Research → Causal Hypothesis (`IV -> DV`) → Controlled Experiment Design (Control baseline + Dev/Holdout split) → Parallel Experiment & Data Collection → Independent Analysis (`SUPPORTED` / `REFUTED`).
   - **`combo-c-hybrid` (Dual-Engine):** Deterministic Contract Track runs ACOS Substantial Change; Empirical Discovery Track (scored optimization objectives / latency bottlenecks) runs the six-step Scientific Method Loop.

## Seats & Generic Mandates

Every seat runs from a task-agnostic mandate under [`mandates/`](./mandates/) (exact seat-name matched for Gate 1), double-checked by [`scripts/check_mandate.py`](./scripts/check_mandate.py) and official `harness check`:

| Seat | Band Handle | Mandate File | Role & Non-Overlap Boundary | Active Runtime / Model |
|---|---|---|---|---|
| **Factory Planner** | `@johnmok0286/factory-planner` | [`mandates/factory-planner.md`](./mandates/factory-planner.md) | Stage decomposition, frozen interface contracts, sibling `git worktree` orchestration & merges. Never writes application source files. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |
| **Factory Plan Reviewer** | `@johnmok0286/factory-plan-reviewer` | [`mandates/factory-plan-reviewer.md`](./mandates/factory-plan-reviewer.md) | 1-round pre-execution design/contract audit; writes independent external spec-gap probe scripts outside the result repo while builders code. Never edits repo source files. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |
| **Factory Builder** | `@johnmok0286/factory-builder` | [`mandates/factory-builder.md`](./mandates/factory-builder.md) | Generic worker lane 1: disjoint modules, fast native unit tests, offline-safe container config, atomic scoped commits. Never self-certifies. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |
| **Factory Builder 2** | `@johnmok0286/factory-builder-2` | [`mandates/factory-builder-2.md`](./mandates/factory-builder-2.md) | Generic worker lane 2: parallel disjoint modules/UI/optimization experiments in isolated worktree, atomic scoped commits. Never self-certifies. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |
| **Factory Checker** | `@johnmok0286/factory-checker` | [`mandates/factory-checker.md`](./mandates/factory-checker.md) | Blind gatekeeper: isolated offline container harness, spec-gap falsification audit, held-out baseline vs candidate benchmark. Sole pass authority. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |

> **Usage & Cost Accounting Note:** Because Antigravity ACP (`agy acp`) runs outside Claude Code/Codex session logs (`harness usage` reports `0` sessions for ACP runtimes), measured wall-clock delivery times, turn counts, seat model/effort (`Gemini 4 Hydrogen High`, `high`), and subscription plan usage are recorded directly in this file per the participant guide.

## Mandate Delivery Architecture (3-Layer Fail-Closed Sync)

BAND Desktop `v0.6.3` does not natively inject custom owner instructions into `agy acp` runtimes (`instructions.supported = false`), and exposes 30+ host skills on Turn 0 (`86 KB`). [`scripts/sync_seat_mandates.py`](./scripts/sync_seat_mandates.py) enforces zero-drift parity across three layers after passing both local and official vocabulary checks:

1. **Repo Active Mandates & Router:** `mandates/factory-*.md` + [`AGENTS.md`](./AGENTS.md).
2. **Per-Seat BAND Skill Allowlist:** Dedicated folder skill (`factory-<role>-mandate`) synced to `~/.local/share/band/seat-skills/<slot>/` and locked via `band agent skills only <sha256>` (cutting Turn-0 context from `86 KB` to `~18K–38K` tokens).
3. **Antigravity ACP Agent Definitions:** Synced to `~/.gemini/config/agents/df-factory-<role>/agent.md` with least-privilege tool grants (`Factory Planner` has `read_file` + `run_command` only — physically blocked from `write_file`/`edit_file`).

## Empirical Calibration Summary

### Pre-Kickoff 16-Run Offline Calibration (`2026-12-12`)

Before kick-off, we calibrated the factory offline on **6 private multi-stage benchmarks** (`16` zero-steering end-to-end runs, `--network none` black-box grading) using single-factor ablation and a fresh-context Blind Skeptic audit:

| Variant | What Changed | Outcome | Disposition |
|---|---|---|---|
| `A0_baseline` | Canonical 3-seat mandates | `0` DQ across `7/7` runs; `100%` functional pass on every non-dropped run | Pre-kickoff control |
| `A1_s2_preexec` / `A2_s3_blind_negctrl` | Heavy multi-round ceremony on tiny tasks | Added turn overhead without functional lift on small tasks | Refactored into lean 1-round `Plan Reviewer` |
| **`A3_stage_branch_gate`** | Per-stage branches, `git diff` review, gated merge | **`100.00`**, `-17.8%` stage time, `-14.4%` Checker peak context, `41` commits / `0` git errors | **Promoted into `G3` worktree flow** |
| `A4_early_docker_qc` / `A6_acos_combined` | Mandatory per-step Docker rebuilds + stacked rules | Severe `A3 × A4` bloat (`41–68` rebuilds, `418K–517K` peak context, `2/2` timeouts) | **Explicitly banned** (native fast tests during iteration; 1 isolated Docker check per stage) |
| `A5_circuit_breaker` | Bounded repair cap + 5-field compact handoffs | `-31%` chat bytes, `313K` Builder peak context | **Promoted (2-round cap + 5-field packets)** |

**Primary Operational Hazard Identified:** Upstream `agy acp` silently dropped turns after `MCP Tool ProgressReport` in `7/16 (43.8%)` long single-room runs (`0.943%/turn`). Switching to **per-stage rooms (`room-1..4.json`)** cuts turns per room by ~4x and directly mitigates this hazard.

### Controlled Post-Kickoff Ablation Plan (`Phase A → Phase B → Phase C`)

All arms hold the model constant (`Gemini 4 Hydrogen High`) and are scored on an identical frozen external conformance + multi-seed simulator + UI rubric before selecting the winning architecture for the clean final 4-stage submission run:
- **Phase A (De-confounded Topology Ladder):** `T1 (1 seat: Builder)` → `T2 (2 seats: Builder + Checker)` → `T3 (4 seats: Planner + Plan Reviewer + Builder + Checker)` → `T4 (5 seats: T3 + Builder 2 parallel)`.
- **Phase B (Mental Model Ladder on Winning Topology):** `combo-a-acos` vs `combo-b-scientific` vs `combo-c-hybrid`.
- **Phase C (Final Clean Submission Run):** Brand-new fresh rooms (`room-1..4.json`), empty result repository, zero carried-over memory, zero human steering after dispatch, live BAND recording, and fresh-clone `--mode isolated` verification.

*(Measured Phase A, Phase B, and Phase C scoreboard tables will be populated here from raw observed runs after kick-off.)*

## Built-in Disqualifier Guards

1. **Generic Mandate Linter (`scripts/check_mandate.py`):** Fails if any mandate misses required headings or contains endpoint paths, HTTP status codes, backticks, superlatives, or secrets.
2. **Fail-Closed 3-Layer Sync (`scripts/sync_seat_mandates.py`):** Blocks syncing any pack unless both `check_mandate.py` and official `harness.check._mandates` report `0` problems.
3. **Offline Clean-Container Gate (`scripts/verify_offline_container.sh`):** Builds from `--no-cache` and verifies startup under `--network none`.
4. **Live Room Recording (`scripts/record_room.sh`):** Captures BAND Desktop live sessions for the mandatory `<=5 min` video.

## Reproducibility (Judge Quickstart)

```bash
# 1. Verify all active seat mandates are 100% generic (0 findings)
python3 scripts/check_mandate.py mandates/*.md

# 2. Switch and SHA-256 lock any generic workflow pack across all 5 BAND seats
python3 scripts/sync_seat_mandates.py --pack combo-a-acos

# 3. Validate a submission repository offline (Gates 1, 2, 4)
python -m harness check <RESULT_REPO> --track exposure

# 4. Run full isolated offline verification across all completed stage folders (Gate 3 + chain)
python -m harness run --track exposure --repo <RESULT_REPO> --all --mode isolated
```
