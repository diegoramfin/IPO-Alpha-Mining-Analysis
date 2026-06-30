---
tags: [module, utils, data]
entity_type: module
maps_to: [src/utils/io.py]
sources: [[Data Pipeline]]
created: 2026-06-29
updated: 2026-06-29
---

# IO Utils

Raw-data discovery and readers.

## Responsibilities

- `discover_raw_paths`, `read_offerings`, `read_prices` — consumed by
  [[Data Pipeline]] to load raw price and offering data.

## Dependencies

[[pandas]]
