# Independent review of the knowledge-base context inspector

Approved for the RAG context inspector. The segment table, selected source and first-window counts all use the saved input receipt. The browser's coverage compares each rendered count against the actual overlapping token byte spans and omitted-prefix length. The Unicode and shared-boundary test confirms that one token may occur in two segment rows. The explanation keeps the whole-input count distinct. [Segment counts](../../../web/src/features/knowledge/PromptEvidence.tsx#L76) · [Real input assertions](../../../e2e/knowledge-base.spec.ts)

The inspector keeps the exact submitted Ollama roles and leaves provider-internal counts unavailable. The selected passage can be followed back to its saved search. Existing comparison output, cited passages and measured timings remain available in Answers.

The first pass identified missing distinctions between stored application history, model weights and the attention cache. The corrected disclosure explains where each is used and links to Chat, the Outpost recorder and the context guide for multi-turn and tool evidence. This Knowledge-base comparison uses a single question. [Context disclosure](../../../web/src/features/knowledge/PromptEvidence.tsx#L138)

The controller reported four passing combined browser checks. The review compared the browser and component assertions with the saved receipt and read the corrected source. Broader novice comprehension remains part of the learner audit.
