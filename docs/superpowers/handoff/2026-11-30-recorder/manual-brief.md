# Real-world AI systems manual — owner-authorised addition

Owner explicitly added a super-detailed visual manual to current work, explaining
real-world systems and common patterns, with things to try and links. Reuse Guides,
not a new knowledge-base product. No additional design decision is needed for this
additive documentation/entry-point work; owner chose the outcome and delegated how.

Own docs/real-world/ (index plus chapters), docs/glossary.md additions and
web/src/features/guides/guideCatalogue.json (one new group only). Leave runtime,
README/navigation/other docs and code untouched; controller integrates those later.
Produce manual-report.md in current handoff with exact evidence and reader audit.

Suggested chapter boundaries: system overview; data-to-model workflow; training and
fine-tuning patterns; embeddings/search; RAG chat; agents/tools; evaluation/experiments;
serving/operations; choosing a practical first project. Use existing app explanations
as links rather than reproducing their whole prose. This is substantial, detailed
reader material, not a few paragraphs per pattern. Aim for usable depth: complete
worked journeys, what each component receives/returns/retains, algorithm choices,
when to use/avoid, assumptions, failure cases, measurements and follow-up experiments.
Use diagrams generously where they explain flow, boundaries, loops or comparison;
only supported local Mermaid flowcharts plus accessible prose/tables. No fake charts
or invented observations. Label small computed arithmetic examples as examples and
verify their arithmetic. No personal career/job motivation in reader text.

Every common pattern needs: problem, diagram, step-by-step example, actual or runnable
code/source link, when appropriate and when not, failure modes, how to evaluate it.
Cover retrieve-then-answer, chunking/overlap, lexical+dense hybrid search, reranking,
query rewriting, citations/abstaining; agent tool loop, routing, plan-and-execute,
human approval, memory/context and bounded retries; train/validation/test separation,
baselines, batching, checkpoint/resume, LoRA; request/response streaming, queues,
observability, version/provenance and deployment boundaries. Clearly mark alternatives
not implemented by Outpost or this lab. No claim that these future labs exist.

Reader-facing labels: “Try in this lab” only for verified existing routes/features;
“Run outside the lab” for real existing examples or reproducible standard-tool
instructions; “Planned lab” for Beads-backed future work. Recorder is under construction
until verified, embedding/n-gram also not built yet. Do not link to unimplemented
routes. New manual chapters go in existing Guide catalogue and use valid relative
reader/source links. Respect strict local diagram renderer; no new dependencies.

Use first-party official docs/papers for current technical claims and links, verify
with web tools, record access date 30 November2026 and actual relevant source per
chapter. Read current code/docs to distinguish real app behaviours. Do not rely on
search summaries for niche claims. Avoid volatile blanket best-practice claims or
unverified timings/prices. Model lab may internet explicitly; Outpost stays offline
and uses Ollama only. Explain download/preparation versus offline inference.

Run relevant docs/catalogue focused checks only after notifying root (full server
must run alone); no commits, no broad suites, no subagents. Root owns full gates and
independent review. End with concise report, exact files, source checks, tests and
whether there are active edits/tests. File follow-up suggestions in report; root
files Beads. Preserve .beads and historical untracked Outpost design.
