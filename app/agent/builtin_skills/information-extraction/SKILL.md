---
name: information-extraction
description: Extract specifically requested fields from authorized documents with per-document values, missing or uncovered states, and verifiable evidence. Not needed for an ordinary answer that uses a few facts.
---

# Information extraction

Extract only the fields requested for the relevant documents; do not add related metrics. Choose search, literal find or bounded reading to obtain each value, without rereading whole documents just to add citations. Submit `found` with a value and its supporting document citations; cite all inputs needed for combined or computed values and label calculations. In structured `citation_refs`, submit positive integers such as `[5, 11]`; use `[5] [11]` only in natural-language text. Submit `conflict` with at least two distinct candidates, each citing its own source. Use `not_found` only when the relevant document and requested fact have been sufficiently checked; a local search miss alone is `uncovered`. Omit inapplicable null and empty fields. Honor the selected-document scope and the existing extraction result schema.
