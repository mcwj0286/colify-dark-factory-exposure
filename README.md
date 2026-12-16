# Colify Dark Factory — Multi-Agent Coding Factory on BAND

Standalone MIT-licensed repository for the **Starfield Labs x BAND Dark Factory Hackathon** (Dec 14–21, 2026).

See [`FACTORY.md`](./FACTORY.md) for the full multi-seat architecture, mandate design, empirical calibration history, and judge reproducibility instructions.

## Repository Layout

```text
.
├── AGENTS.md                           # Generic standing mandate router for BAND seats
├── FACTORY.md                          # Factory architecture, seat boundaries, calibration & judge quickstart
├── LICENSE                             # MIT License
├── mandates/                           # Active generic seat mandates (exact seat-name matched)
│   ├── factory-planner.md
│   ├── factory-plan-reviewer.md
│   ├── factory-builder.md
│   ├── factory-builder-2.md
│   └── factory-checker.md
├── mandate-packs/                      # Swappable generic workflow packs for controlled ablation
│   ├── combo-a-acos/                   # ACOS Substantial Change + G3 parallel worktrees
│   ├── combo-b-scientific/             # Pure 6-step Scientific Method loop
│   └── combo-c-hybrid/                 # Dual-Engine: ACOS Contract Track + Scientific Discovery Track
├── scripts/
│   ├── check_mandate.py                # Zero-dependency mandate linter (catches DQ leaks)
│   ├── sync_seat_mandates.py           # Fail-closed 3-layer mandate sync & BAND SHA-256 skill locker
│   ├── export_room.py                  # Paginated BAND room exporter with secret redaction
│   ├── verify_offline_container.sh     # Clean Docker build + --network none startup verifier
│   └── record_room.sh                  # Local X11 BAND Desktop room recorder (ffmpeg)
├── tests/
│   └── bad_mandate_fixture.md          # Negative control fixture for check_mandate.py
└── room-export/
    └── README.md                       # Destination for exported BAND Desktop room transcripts
```

## Pre-Submission Checklist

- [ ] `python3 scripts/check_mandate.py mandates/*.md` exits `0` with `0 findings`
- [ ] Official `python -m harness check <repo> --track exposure` exits `0` (`0 problem(s)`)
- [ ] Official `python -m harness run --track exposure --repo <fresh-clone> --all --mode isolated` claims all completed stages cleanly
- [ ] Unchanged Band Console `Download full session` room export(s) (`room.json` or `room-1..4.json`) committed with zero human steering after dispatch
- [ ] Zero API keys, `.env` files, symlinks, or nested `.git` directories committed
- [ ] Demo video (`<=5 min`) includes live BAND Desktop / Band Console room recording + handoff + working app
- [ ] PDF presentation deck exported and attached on Starfield Labs Event Hub under team `Colify Dark Factory`
