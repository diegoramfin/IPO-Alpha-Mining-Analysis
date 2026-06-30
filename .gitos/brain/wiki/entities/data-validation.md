---
tags: [module, features, validation]
entity_type: module
maps_to: [src/features/data_validation.py]
sources: [[Data Leakage Analysis Report]]
created: 2026-06-29
updated: 2026-06-29
---

# Data Validation

Data-quality checks for the feature pipeline.

## Responsibilities

- Required-column checks and basic data-quality validation.

## Known constraints / invariants

- **GAP (flagged in [[Data Leakage Analysis Report]]):** lacks
  temporal-consistency checks, calendar edge-case handling
  (holidays/early closes), and news timestamp precision validation.
  Hardening this is a recommended work-order.

## Related decisions

[[Acceptance Gates Decision]]
