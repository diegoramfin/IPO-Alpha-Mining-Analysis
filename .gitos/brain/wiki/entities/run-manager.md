---
tags: [module, utils]
entity_type: module
maps_to: [src/utils/run_manager.py]
sources: [[README]]
created: 2026-06-29
updated: 2026-06-29
---

# Run Manager

Run-context utilities for reproducible pipeline execution.

## Responsibilities

- `RunContext` and `get_project_root()` — used by [[ML Pipeline]] to
  locate the project root and manage run output directories
  (`data/runs/compare/<timestamp>/`).

## Known constraints / invariants

- Fixed random seeds / deterministic behavior is a stated production
  feature (see [[README]]).
