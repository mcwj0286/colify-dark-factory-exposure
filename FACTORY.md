# Colify Dark Factory

> **Event:** Dark Factory Hackathon (Starfield Labs × BAND, Dec 14–21, 2026)  
> **Team:** `Colify Dark Factory` — John Mok (`Ching Wang Mok`), Founder at Colify  
> **Track:** `exposure` (`stage-1/` through `stage-4/`, all 4 stages claimed in `--mode isolated`)  
> **License:** MIT

---

## 1. Executive Summary

**Colify Dark Factory** is a generic, task-agnostic **5-seat multi-agent coding factory** running on **BAND Desktop (`v0.6.3`)** and **Antigravity ACP (`agy acp`)** with **Heterogeneous Model Routing** (`Gemini 4 Neon High` for architecture, adversarial review, and mathematical optimization; `Gemini 4 Hydrogen High` for high-throughput deterministic systems, UI, and blind verification). Every stage of this repository (`stage-1/` through `stage-4/`) was designed, reviewed, implemented across parallel `git worktree` lanes, merged, and independently certified in its own clean-room BAND session (`room-1.json` … `room-4.json`) with **zero human steering after initial dispatch (`1` dispatch per room, `0` follow-ups)**, **zero ACP drops**, and **zero non-merge application code written by the Planner or human operator**.

This final submission architecture was **not** guessed upfront. It is the winning output of a **three-stage controlled empirical research program** (holding harness, rules, and external graders strictly constant at every fork):

1. **Phase A — Counter-Intuitive Failure Found (`T1 → T4` Topology Ladder):** Naively scaling from 1 agent (`T1`) to 5 agents (`T4`) under traditional upfront-design rules (`combo-a-acos`) caused **Authority Deference** — `Factory Planner` froze a static heuristic before running any simulator measurements, Builders obeyed without challenging it, and quantitative loss *degraded* by **+17.1%** on Stage 1 (`38.10M` vs `T1` `32.54M`) and **+12.5%** on Stage 2 (`27.09M` vs `24.09M`).
2. **Phase B — Causal Fix Proven (`Combo A` vs `Combo B` vs `Combo C` on `T4`):** Replacing static design prescriptions with our **Six-Step Scientific Method Loop + Epistemic Skepticism** (*Contract = Boundary, Never the Solver*, a **Dedicated Optimization Lane** running controlled `Control vs Hypothesis` ablations, and **Adversarial Verification**) reversed the 5-seat factory from worst-in-class to **#1 across every arm** — cutting Stage 1 loss by **-18.0%** (`31.25M`) and Stage 2 loss by **-11.8%** (`23.89M`), beating even unencumbered solo `T1` while preserving 5-seat parallelism, real review catches, and enterprise UI quality.
3. **Phase C — Heterogeneous Model Routing Proven (`All-Hydrogen` vs `3 Neon + 2 Hydrogen`, `26/26` Unanimous Sweep):** Running two complete, clean 4-stage builds with the exact same `combo-b-scientific` v2 mandates — first homogeneous (`5 × Gemini 4 Hydrogen High`) and then heterogeneous (**this repository**: `3 × Gemini 4 Neon High` on Planner / Plan Reviewer / Optimizer Builder 2 + `2 × Gemini 4 Hydrogen High` on API/UI Builder 1 / Checker) — proved that routing frontier reasoning strictly to the high-leverage architectural/optimization seats produces a **26-for-26 unanimous sweep ($p < 3 \times 10^{-8}$)** across all 4 stages, all profiles, and both `largest()` stress benchmarks:
   - Stage 1: **`30.71M`** (`-3.42%`, `5/5` seeds won)
   - Stage 2: **`22.78M`** (`-2.53%`, `5/5` seeds won, **`2.5×` faster** max HTTP latency `0.0633s`)
   - Stage 3: **`7/7` quarters won** — up to **`-18.24%`** on `shared`, **`-50.35M` (`-12.29%`)** on `largest("staggered")`
   - Stage 4: **`9/9` quarters won** — up to **`-17.86%`** on `standard`, **`-46.01M` (`-10.03%`)** on `largest("interrupted")`

---

## 2. Factory Architecture & Heterogeneous Seat Ownership

```text
[Human posts ONE self-contained stage dispatch in a fresh BAND Room]
                               │
                               ▼
                 ┌───────────────────────────┐
                 │      Factory Planner      │  [Gemini 4 Neon High]
                 │  (Boundary Contract Only) │  Spec analysis, module boundaries,
                 └─────────────┬─────────────┘  frozen interfaces & lane map;
                               │                NEVER freezes heuristics/solvers
                               ▼ (1 bounded pre-exec review round)
                 ┌───────────────────────────┐
                 │   Factory Plan Reviewer   │  [Gemini 4 Neon High]
                 │  (Skeptical Auditor +     │  Adversarial spec watchpoints &
                 │   External Probe Author)  │  counterexamples; writes external
                 └──────┬─────────────┬──────┘  probe strictly outside repo
                        │ APPROVED    │ probe path -> Checker
          ┌─────────────┴─────────────┤
          ▼ (sibling git worktree 1)  ▼ (sibling git worktree 2)
┌───────────────────┐       ┌───────────────────┐
│  Factory Builder  │       │ Factory Builder 2 │  Identical generic worker pool:
│[Gemini 4 Hydrogen]│       │ [Gemini 4 Neon]   │  Lane 1 = deterministic systems,
│ (Core API/DB/UI   │       │ (Dedicated Opt /  │  SQLite WAL, migration, UI;
│  & Throughput)    │       │  Sci-Loop Lane)   │  Lane 2 = Control vs Hypothesis
└─────────┬─────────┘       └─────────┬─────────┘  multi-seed/profile ablations
          └─────────────┬─────────────┘
                        ▼ (Planner merges branches, removes worktrees, 0 app LOC)
                 ┌───────────────────────────┐
                 │      Factory Checker      │  [Gemini 4 Hydrogen High]
                 │ (Independent Gatekeeper)  │  Blind gatekeeper: --mode isolated
                 └──────┬─────────────┬──────┘  + external probe + independent
                        │ FAIL        │ PASS    falsification + residual audit
         (bounded <=2   │             ▼
          fix rounds +  │      [Stage Pass Certificate ->
          scoped re-QC) │       stage-N/ frozen forever]
```

### Seat Roster & Non-Overlap Boundaries

All five mandates live under [`mandates/`](./mandates/), are exact seat-name matched for Gate 1, contain **zero track-specific vocabulary** (verified by both `check_mandate.py` and official `harness check`), and can be reused verbatim on any multi-stage software benchmark:

| Seat | Band Handle | Mandate File | Tool Boundary & Ownership | Active Harness / Model |
|---|---|---|---|---|
| **Factory Planner** | `@johnmok0286/factory-planner` | [`mandates/factory-planner.md`](./mandates/factory-planner.md) | `read_file`, `run_command` only (**physically blocked from `write_file`/`edit_file`**). Spec decomposition, interface-only contracts, sibling `git worktree` orchestration & pure merge commits (`0` app LOC). | Antigravity ACP (`agy acp` · `Gemini 4 Neon High` · `high`) |
| **Factory Plan Reviewer** | `@johnmok0286/factory-plan-reviewer` | [`mandates/factory-plan-reviewer.md`](./mandates/factory-plan-reviewer.md) | Writes strictly outside result repo under `/tmp`. 1-round adversarial pre-exec review, spec watchpoints & counterexamples, plus external black-box probe & benchmark harness authored in parallel with builders. | Antigravity ACP (`agy acp` · `Gemini 4 Neon High` · `high`) |
| **Factory Builder** | `@johnmok0286/factory-builder` | [`mandates/factory-builder.md`](./mandates/factory-builder.md) | Lane 1 generic worker (isolated sibling worktree): deterministic API, SQLite WAL durability, stage migration, offline container packaging, self-hosted UI, and early 150-req keep-alive throughput probe. Never self-certifies. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |
| **Factory Builder 2** | `@johnmok0286/factory-builder-2` | [`mandates/factory-builder-2.md`](./mandates/factory-builder-2.md) | Lane 2 generic worker (isolated sibling worktree): dedicated quantitative optimization lane executing the 6-step Scientific Method Loop (`C0` control baseline → `H1..H5` hypotheses → multi-seed/profile ablations & profiling). Never self-certifies. | Antigravity ACP (`agy acp` · `Gemini 4 Neon High` · `high`) |
| **Factory Checker** | `@johnmok0286/factory-checker` | [`mandates/factory-checker.md`](./mandates/factory-checker.md) | Blind gatekeeper & sole pass authority: runs official `--mode isolated` Docker verification, executes Plan Reviewer's external probe, writes independent edge-case/`SIGKILL`/Playwright UI/residual-error probes, and runs scoped re-verification after repairs. | Antigravity ACP (`agy acp` · `Gemini 4 Hydrogen High` · `high`) |

---

## 3. Core Design Choices & Rationale

1. **Contract = Boundary, Never the Solver (Anti-Authority-Deference):**
   `Factory Planner` freezes only module boundaries, function signatures, and correctness invariants. It is strictly forbidden from prescribing static scoring formulas or heuristics prior to empirical measurement. Builders hold explicit license — and duty — to falsify assumptions against real test/simulator runs.
2. **Heterogeneous Model Routing Over Uniform Brute Force:**
   Routing `Gemini 4 Neon High` strictly to the three high-leverage reasoning seats (**Planner**, **Plan Reviewer**, **Optimizer Builder 2**) while keeping deterministic API/SQLite/UI (**Builder 1**) and blind test execution (**Checker**) on fast `Gemini 4 Hydrogen High` delivered near-50/50 implementation balance (`52.9%` / `47.1%` non-merge LOC), frontier mathematical algorithms (Exact `(H+1)`-node Successive Shortest Path → Submodular Shared-Bundle → Action-Hypergraph Cohort-Amortized Budget-Split → Semi-Markov + Multi-Attempt Late-Scan Bayes Hypergraph Solver), zero post-merge defects across all 4 stages, and `26/26` wins over homogeneous Hydrogen without spending extra frontier quota on routine CRUD/test execution.
3. **Dynamic Work Partitioning & Sibling `git worktree` Isolation:**
   `Factory Builder` and `Factory Builder 2` are identical generic implementation seats with zero domain roleplay. Whenever a stage carries a scored quantitative objective, `Factory Planner` assigns Lane 1 exclusively to deterministic systems/API/DB/UI and Lane 2 exclusively to solver research inside isolated sibling `git worktree` checkouts strictly outside the result repository (`wt-phaseC-neon-mix-s<N>/{lane1,lane2}`). Both worktrees and lane branches are merged and deleted before `Factory Checker` starts, guaranteeing zero nested `.git` directories.
4. **Clean-Room Per-Stage Rooms (`room-1.json` … `room-4.json`):**
   Running one fresh BAND room per stage physically enforces stage-spec isolation (no seat ever reads Stage `N+1` before Stage `N` freezes) AND resets every seat to Turn-0 context (`~18K–38K` tokens), eliminating the upstream `agy acp` long-session turn-finalization drop hazard (`0.943%/turn` measured during pre-kickoff calibration). Across all 4 stages of this submission (`room-1..4.json`), ACP drop rate was **0/4**.
5. **3-Layer Fail-Closed Mandate Sync (`BAND v0.6.3` Hardening):**
   Because BAND Desktop `v0.6.3` reports `instructions.supported = false` for `agy acp` and exposes 30+ host skills by default (`86 KB` Turn-0 bloat), our factory syncs every seat across three verified layers only after both `check_mandate.py` and official `harness.check._mandates` return `0` problems:
   - Repository active mandates (`mandates/factory-*.md` + `AGENTS.md`).
   - Per-seat isolated BAND folder skill (`~/.local/share/band/seat-skills/<slot>/factory-<role>-mandate/SKILL.md`), pinned via `band agent skills only <sha256>`.
   - Per-seat Antigravity ACP agent definition (`~/.gemini/config/agents/df-factory-<role>/agent.md`) enforcing least-privilege tool grants (`Factory Planner` cannot call `write_file`/`edit_file`).
6. **Early 150-Request Keep-Alive Throughput Probe & Scoped Re-Verification:**
   Lane 1 benchmarks 150 sequential HTTP/1.1 keep-alive writes before merge (`3.82ms–4.18ms` p50 across S1–S4), catching OS/transport stalls (Linux Nagle + 40ms Delayed ACK, synchronous `fsync()` write amplification) in seconds rather than after 40 minutes. When `Factory Checker` rejects a localized defect, only the owning lane patches and Checker runs a scoped re-check plus isolated confirmation.

---

## 4. What We Tried That Failed (Three-Stage Controlled Ablations)

Every design rule above was earned by falsifying worse alternatives under controlled conditions.

### 4.1 Pre-Kickoff 16-Run Offline Calibration (`2026-12-12`)

Before kick-off, we ran **16 zero-steering end-to-end builds** across 6 private multi-stage benchmarks (`--network none` black-box grading) with a fresh-context Blind Skeptic reviewer:

| Variant | Hypothesis Tested | Observed Result | Decision |
|---|---|---|---|
| `A0_baseline` | Canonical 3-seat mandates | `0` DQ across `7/7` runs; `100%` pass on non-dropped runs | Baseline control |
| `A1_s2_preexec` / `A2_s3_blind_negctrl` | Multi-round ceremony on small tasks | Extra turn latency without functional lift | Trimmed to 1-round `Plan Reviewer` + parallel external probe |
| **`A3_stage_branch_gate`** | Per-stage branches, diff review, gated merge | **`100.00`**, `-17.8%` stage time, `-14.4%` Checker peak context, `41` commits / `0` git errors | **Adopted** (upgraded to sibling `git worktree` lanes) |
| `A4_early_docker_qc` / `A6_acos_combined` | Mandatory per-iteration Docker rebuilds + stacked rules | **Failed badly:** `41–68` Docker rebuilds, `418K–517K` peak context, `2/2` timeouts | **Explicitly banned** (fast native tests during iteration; 1 isolated Docker check per stage) |
| `A5_circuit_breaker` | Bounded repair cap (`<=2`) + 5-field compact handoffs | `-31%` chat bytes, `313K` Builder peak context | **Adopted** |

*Operational hazard exposed:* Long single-room `agy acp` sessions dropped turns after `MCP Tool ProgressReport` in `7/16 (43.8%)` runs (`0.943%/turn`) → **fixed permanently via clean-room per-stage BAND rooms.**

### 4.2 Post-Kickoff Phase A & Phase B Ablations (`2026-12-15`)

Holding model (`Gemini 4 Hydrogen High`), per-stage rooms (`0` ACP drops, `0` human steering), and unified external grader (`ablation_grade.py`: `--mode isolated` + 5 fixed seeds `[7, 13, 29, 42, 99]` on `world_1.py`/`world_2.py` + 9 hidden-spec probes + Playwright UI audit) strictly constant:

| Arm | Pack / Mental Model | Seats | Model Routing | Gate 1 | Hidden Probes | S1 Mean Loss (↓) | S2 Mean Loss (↓) | Max Req (S1 / S2) |
|---|---|---:|---|---|---|---|---:|---|
| `phaseA-T1` | `combo-a-acos` | 1 | Hydrogen | DQ | `9/9` | `32,536,526` | `24,088,062` | `0.064s / 0.076s` |
| `phaseA-T2` | `combo-a-acos` | 2 | Hydrogen | DQ | `9/9` | `32,152,919` | `24,417,814` | `0.028s / 0.044s` |
| `phaseA-T3` | `combo-a-acos` | 4 | Hydrogen | PASS | `9/9` | `37,558,317` | `27,407,309` | `0.051s` |
| `phaseA-T4` (`Combo A`) | `combo-a-acos` | **5** | Hydrogen | PASS | `9/9` | `38,104,077` *(worst)* | `27,087,782` *(worst)* | `0.029s / 0.039s` |
| `phaseB-hybrid` (`Combo C`) | `combo-c-hybrid` | **5** | Hydrogen | PASS | `9/9` | `31,776,894` (`-16.6%`) | `25,238,288` (`-6.8%`) | `0.375s / 0.492s` *(fsync)* |
| `phaseB-scientific` (`Combo B v1`) | `combo-b-scientific` | **5** | Hydrogen | PASS | `9/9` | `31,252,222` (`-18.0%`) | `23,894,153` (`-11.8%`) | `0.154s / 0.061s` |
| `phaseC-final` (All-Hydrogen) | `combo-b-scientific` v2 | **5** | `5 × Hydrogen` | PASS | `9/9` | `31,795,723` (`-16.6%`) | `23,368,263` (`-13.7%`) | `0.032s / 0.156s` |
| **`phaseC-neon-mix` (THIS REPO)** | **`combo-b-scientific` v2** | **5** | **`3 Neon + 2 Hydrogen`** | **PASS** | **`9/9`** | **`30,707,592` (#1 record)** | **`22,777,225` (#1 record)** | **`0.082s / 0.063s`** |

**Failures Diagnosed & Permanently Engineered Out:**
- **Authority Deference (`phaseA-T3/T4`):** Adding Planner + Plan Reviewer under static upfront design caused a **+5.5M S1 / +3.0M S2 loss regression** vs solo `T1`. Switching to `combo-b-scientific` reversed this across 4 consecutive independent runs (`Combo B v1`, `Combo C`, `Phase C Hydrogen`, `Phase C Neon-Mix`).
- **Custom Append-Only WAL `fsync()` Stall (`phaseB-hybrid`):** `Combo C` called synchronous `fsync()` per write (~16 req/s, `0.492s` max latency, `43m 45s` grade), creating timeout risk on Stage 3–4 load -> replaced by SQLite WAL + mandatory 150-req keep-alive throughput probe in `v2`.
- **Linux `TCP_NODELAY` Nagle + Delayed ACK Trap (`phaseB-scientific`):** Caught live by `Factory Checker` (`>1.0s` timeout), repaired in 8 min (`c537095`, 100× speedup), and prevented on all subsequent builds.

### 4.3 Phase C Head-to-Head Showdown: Homogeneous All-Hydrogen vs Heterogeneous `3 Neon + 2 Hydrogen` (`26/26` Sweep)

Holding the exact `combo-b-scientific` v2 mandates, 5-seat topology, Docker limits (`--cpus=2 --memory=3g`), and identical `world_1..4` + `sim.audit()` test harness constant:

| Stage & Scenario | All-Hydrogen (`phaseC-final`) | **Heterogeneous `3 Neon + 2 Hydrogen` (THIS REPO)** | Loss Reduction (↓ better) | Slowest Req (Cap `1.0s`) |
|---|---:|---:|---:|---:|
| **Stage 1 (5 seeds `[7,13,29,42,99]`)** | `31,795,723` | **`30,707,592`** | **`-3.42%` (`5/5` wins)** | `0.0818s` |
| **Stage 2 (5 seeds `[7,13,29,42,99]`)** | `23,368,263` | **`22,777,225`** | **`-2.53%` (`5/5` wins)** | **`0.0633s`** (2.5× faster) |
| **Stage 3 `standard` (`s=7` / `s=42`)** | `69.01M / 131.08M` | **`63.77M / 111.63M`** | **`-7.60%` / `-14.84%`** | `0.1917s` |
| **Stage 3 `shared` (`s=7` / `s=42`)** | `65.56M / 113.89M` | **`64.69M / 93.12M`** | **`-1.33%` / `-18.24%`** | `0.1960s` |
| **Stage 3 `staggered` (`s=7` / `s=42`)** | `64.78M / 119.17M` | **`59.80M / 103.74M`** | **`-7.68%` / `-12.95%`** | `0.1766s` |
| **Stage 3 `largest("staggered", s=101)`** | `409,738,464` | **`359,389,273`** | **`-50.35M` (`-12.29%`)** | `0.4048s` |
| **Stage 4 `standard` (`s=7` / `s=42`)** | `81.82M / 151.06M` | **`76.59M / 124.08M`** | **`-6.39%` / `-17.86%`** | `0.6785s` |
| **Stage 4 `shared` (`s=7` / `s=42`)** | `81.74M / 140.63M` | **`78.93M / 118.91M`** | **`-3.44%` / `-15.45%`** | `0.3050s` |
| **Stage 4 `staggered` (`s=7` / `s=42`)** | `83.93M / 147.62M` | **`76.68M / 126.43M`** | **`-8.64%` / `-14.36%`** | `0.2524s` |
| **Stage 4 `interrupted` (`s=7` / `s=42`)** | `92.11M / 151.12M` | **`89.21M / 135.20M`** | **`-3.14%` / `-10.53%`** | `0.3217s` |
| **Stage 4 `largest("interrupted", s=101)`** | `458,759,321` | **`412,753,998`** | **`-46.01M` (`-10.03%`)** | **`0.3368s`** |
| **Overall Head-to-Head** | `0 / 26` | **`26 / 26` (`100%`, $p < 3 \times 10^{-8}$)** | **Widens sharply on Stage 3–4** | `0` errors across `207,205` S3/S4 calls |

---

## 5. How the Factory Catches Bad Results (Pre-Exec & Post-Exec Evidence)

Our factory operates a two-layer safety net — **pre-execution adversarial counterexamples** (`Factory Plan Reviewer`) plus **independent post-integration falsification** (`Factory Checker`):

1. **Pre-Execution Defect Prevention in This Run (`room-1.json` … `room-4.json`):**
   - Across all 4 rooms, `Factory Plan Reviewer` (`Gemini 4 Neon`) audited every stage plan across two skeptical lenses *before coding began*, injecting explicit spec watchpoints (e.g., 6 Stage 3 watchpoints covering `requires`/`via` transitive graph semantics, `as_of` precedence, and Rule 3/4 bundles) and concrete algorithmic counterexamples (Stage 1 weekend bottleneck; Stage 3 `ce1_tight_slots5` & `ce2_hub_overlap`; Stage 4 semi-Markov outage avoidance & late-scan lock clearing), while authoring standalone external verification harnesses (`/tmp/phaseC-neon-mix-s{1..4}-probes/`) in parallel with Builders.
   - `Factory Checker` then independently executed `--mode isolated`, ran Plan Reviewer's external probe, *plus* wrote its own independent edge-case, `docker kill -s KILL` crash-restart durability, headless Chromium desktop/mobile UI, and residual-error concentration audits (`extra_probes.py`, `independent_probe.py`, `ui_and_edge_probes.py`, `residual_audit.py`, `checker_probes.py`) — even cross-checking probe assertions directly against `stage-4.md`.
2. **Live Post-Integration Repair Loop Proven Across Prior Calibration & Baseline Runs:**
   - **All-Hydrogen Baseline Run (`Stage 4`, prior repo before final Neon+Hydrogen run):** Plan Reviewer probe + Checker caught a genuine `Stage 3 → Stage 4` `POST /_test/import` `HTTP 500` (`sqlite3.IntegrityError` from hardcoded `accept_seq = 1`) missed by shipped sample tests → Lane 1 repaired with regression test in 2 min → Planner merged cleanly leaving Lane 2 & `stage-1..3/` untouched → Checker ran scoped re-verification + isolated sign-off.
   - **Workflow Ablation Run (`Scientific Loop v1`, prior repo):** Checker caught a Linux `TCP_NODELAY` `>1.0s` timeout bug → Builder 1 repaired in 8 min (100× speedup).
   - **Workflow Ablation Run (`Merged-Lane Hybrid`, prior repo):** Checker caught both a cross-lane `.store`/`._store` mismatch (1-min scoped re-check) and a false assertion inside Plan Reviewer's own probe script (mutual skepticism).

---

## 6. Verification, Delivery Time & Cost Accounting

### 6.1 Delivery Time, Git Provenance & Cost (`usage.json` Note)

> **Explicit Cost & Usage Disclosure:** `usage.json` at the repo root was generated by official `python -m harness usage` and reports `0 sessions` because **Antigravity ACP (`agy acp`)** executes outside Claude Code / Codex local session logs. Exact runtime, model routing, effort, delivery times, and billing details are reported directly below:

- **Harness & Heterogeneous Models:** Antigravity ACP (`agy acp`, `v1.5.31`) — `Gemini 4 Neon High` (`gemini-4-neon`, effort `high`) on `Factory Planner`, `Factory Plan Reviewer`, `Factory Builder 2`; `Gemini 4 Hydrogen High` (`gemini-4-hydrogen`, effort `high`) on `Factory Builder`, `Factory Checker`. *(Transparency note: the Band runtime routed `gemini-4-neon` on those three seats via `band runtime template set`, verified in pre-dispatch checks, while the cached Dec 15 skill markdown returned by `band_skill_read` inside `room-1..4.json` still displayed the prior `Model: Gemini 4 Hydrogen High` header line; all mandate rule prose is 100% byte-identical to `mandates/`.)*
- **What We Reused:** Official kickoff repository (`starfield-buildathon-2026` specs, `world_1..4` simulators, conformance harness) unmodified; Python 3.12 standard library (including `sqlite3`) and `uvicorn` (raw ASGI, zero FastAPI/Pydantic); and our own track-agnostic 5-seat mandate pack (`mandates/`). All code inside `stage-1/`..`stage-4/` was generated from scratch by our Band seats.
- **Incremental API Spend:** **`$0.00` incremental API credits** (executed under John Mok's existing Google AI consumer subscription plan; zero paid third-party API keys).
- **Zero-Steering Clean Execution:** **`1` initial dispatch per room (`0` human follow-ups)**, **`0` ACP drops**, **`0` retries**, **`6,908` agent events / `53` inter-seat text handoffs** across `room-1.json` … `room-4.json` (`6,932` raw JSON rows including 24 join/dispatch records).
- **Active Delivery Time (4 Fresh Rooms, exact `room-1..4.json` timestamps):** **`8h 08m 45s`** total agent activity (`65m 31.06s + 69m 59.64s + 224m 23.80s + 128m 50.74s = 8h 08m 45.24s`; Stage 3 includes Builder 2's autonomous 150-quarter 5-algorithm ablation + `cProfile` tuning; **`7h 50m 25s`** first-to-last agent text message).
- **Git Provenance (`stage-1/`..`stage-4/` strictly authored by BAND seats; never amended/rebased/squashed):**
  - `Factory Builder` (`Hydrogen`): **4 commits**, `27,277` insertions / `0` deletions (**`52.9%`** of non-merge application LOC).
  - `Factory Builder 2` (`Neon`): **4 commits**, `24,318` insertions / `0` deletions (**`47.1%`** of non-merge application LOC).
  - `Factory Planner` (`Neon`): **8 pure merge commits**, **`0` non-merge application LOC**.
  - `John Mok`: **1 initial bootstrap commit** (`b11a91a`, `0` LOC under `stage-1..4/`) + final root documentation/transcript metadata commit only.

### 6.2 Independent Verification Summary

- **Official Offline Check (`python -m harness check "$REPO" --track exposure` from kickoff repo):** **`ok — gates 1, 2 and the mandate part of gate 4 pass`** (`0 problem(s)`).
- **Official Isolated Harness (`python -m harness run --track exposure --repo "$REPO" --all --mode isolated`):** **`stage-1/`..`stage-4/` ALL 4/4 `claimed: true`** (`share: 1.0`, `highest_contiguous: 1..4`, `32/32` Stage 4 cumulative checks, `0` leaks, `0` fabrications).
- **Independent Multi-Profile + `largest()` Stress Audit:** `10/10` S1+S2 quarters (`9/9` hidden probes) + `16/16` S3+S4 quarters (`207,205` HTTP calls, `0` errors, all slowest requests well under `1.0s`), winning **`26/26`** head-to-head against our homogeneous All-Hydrogen Grand Slam.
- **Stage 4 Dashboard UI Visual Audit:** Verified on desktop (`1280×900`) and mobile (`390×844`) viewports with **`0` external network requests**, live `Ops Bearer Token` bar, `Ecosystem Filter`, bitemporal `As Of Day` + `Known Day` controls, 5 KPI cards, `VIA`/`ACCEPTED`/`STATE` table, and zero horizontal overflow.

### 6.3 Honest Scope & Trade-Offs

- **Compute/Time Trade-Off:** A solo seat (`T1`) finishes Stage 1+2 in ~30 minutes, and our All-Hydrogen 5-seat factory finished all 4 stages in `4h 59m`. This heterogeneous `3 Neon + 2 Hydrogen` run took `8h 08m` because `Gemini 4 Neon` on Lane 2 ran substantially deeper mathematical ablations (e.g., 150-quarter 5-algorithm comparisons + `cProfile` profiling on Stage 3, and 80-quarter multi-policy tests on Stage 4) — trading ~3 extra unattended hours for up to **-18.2% lower loss** across Stage 3–4 and a `26/26` sweep. For simple CRUD apps, 5 seats + Scientific Loops is unnecessary overhead; for high-complexity, multi-stage optimization and stateful systems, this methodology delivers large, reproducible gains.

---

## 7. Reproducibility: How Another Team Can Stand Up This Factory

1. **Install BAND Desktop (`v0.6.3+`) and Antigravity ACP (`agy`)** and authenticate your Band account + coding runtime.
2. **Create 5 Band-owned ACP seats** matching the exact display names in [`mandates/`](./mandates/) and configure model routing via `band runtime template set`:
   - `Factory Planner` (`gemini-4-neon`, tools: `read_file`, `run_command` only)
   - `Factory Plan Reviewer` (`gemini-4-neon`, tools: `read_file`, `write_file`, `edit_file`, `run_command`)
   - `Factory Builder` (`gemini-4-hydrogen`, tools: `read_file`, `write_file`, `edit_file`, `run_command`)
   - `Factory Builder 2` (`gemini-4-neon`, tools: `read_file`, `write_file`, `edit_file`, `run_command`)
   - `Factory Checker` (`gemini-4-hydrogen`, tools: `read_file`, `write_file`, `edit_file`, `run_command`)
3. **Lock each seat to its single generic mandate skill:** Place each [`mandates/factory-<role>.md`](./mandates/) into its own per-seat folder skill (`~/.local/share/band/seat-skills/<slot>/factory-<role>-mandate/SKILL.md`), register that folder as the seat's skill source, and pin its allowlist via `band agent skills only --as <handle> <sha256>`.
4. **Run per-stage clean rooms:** For each stage `N = 1..4`, create a fresh room with all 5 seats, post ONE self-contained dispatch pointing `@planner` to the stage spec and result repository path, and do not intervene.
5. **Verify this repository as a judge** (run from the official `starfield-buildathon-2026` kickoff repository with `REPO=/path/to/colify-dark-factory-exposure`):
   ```bash
   # Offline compliance check (Gates 1, 2, mandates, transcripts, hygiene)
   python -m harness check "$REPO" --track exposure

   # Full isolated offline verification across all 4 stages (Gate 3 + chain)
   python -m harness run --track exposure --repo "$REPO" --all --mode isolated
   ```
   Each stage folder (`stage-1/` … `stage-4/`) also contains its own standalone `Dockerfile` and `RUN.md` for manual container build and live Dashboard inspection (`docker build -t exposure-stage-4 "$REPO/stage-4" && docker run --rm -p 8080:8080 -e PORT=8080 -v exposure_data:/data exposure-stage-4`).
