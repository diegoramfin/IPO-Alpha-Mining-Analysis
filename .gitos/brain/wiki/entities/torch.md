---
tags: [dependency, ml, optional]
entity_type: dependency
maps_to: [pyproject.toml]
sources: [[README]]
created: 2026-06-29
updated: 2026-06-29
---

# torch / transformers

Optional dependencies (`[torch]` and `[finbert]` extras). torch is
platform-conditional (darwin arm64 vs x86_64 vs non-darwin). Powers
[[FinBERT]] sentiment and the GRU path attempted in [[Model Factory]].
A predecessor lesson: torch/transformers were "problematic dependencies"
— prefer the lean set, solve dep pain if possible.
