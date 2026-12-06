---
name: document-comparison
description: Systematically compare two or more authorized documents by requested dimensions using a per-document matrix and verifiable source citations. Not needed for a focused question that mentions multiple documents without requesting a matrix-like comparison.
---

# Document comparison

Compare at least two relevant documents and only the objects and dimensions the user requested; selected documents are an access ceiling, not extra targets. Gather enough evidence for each requested dimension without automatically summarizing every document. In the existing matrix, represent each target document per dimension. A `found` cell contains only that document's fact and its own valid citation; structured `citation_refs` use positive integers such as `[5, 11]`, while natural-language text uses inline `[5] [11]`. Use `not_found` only when the relevant document and requested fact have been sufficiently checked; use `uncovered` when evidence is insufficient. Put cross-document differences, shared properties, tradeoffs and synthesis in `conclusion`, citing the facts from every document involved beside each factual conclusion. Keep the conclusion concise instead of repeating the matrix. Report conflicts and unverifiable dimensions without inventing values.
