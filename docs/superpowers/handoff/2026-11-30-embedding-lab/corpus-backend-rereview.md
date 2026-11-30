# Phase 4A backend correction review

Reviewed `/private/tmp/modellab-embedding-corpus-fix1.diff` against the four
accepted findings. Specification and quality pass this scoped rereview.
No actionable regression found in the correction.

| Accepted finding | Verdict | Verification |
| --- | --- | --- |
| Short exact question/passage copy across splits | ADDRESSED | `corpus.py:645–649` applies the exact-normalised combined-text check before the trigram heuristic. The focused test covers short text with case, fullwidth forms and whitespace differences as well as the original longer overlap. |
| Plain-text import drops markup-looking lines | ADDRESSED | `corpus.py:395–420` uses literal UTF-8 paragraph spans for .txt and the original filtering path for .md. The paired tests exercise quote-like, heading-like and HTML-looking literal text, BOM and CRLF handling, original source bytes, exact ID lookup and canonical reimport. |
| Corrupt row hides healthy catalogue | ADDRESSED | `routes.py:116–132` and `store.py:309–321` verify chosen IDs separately, return bounded messages with unavailable IDs and page both groups together. Healthy detail resolves. Corrupt detail and a publication into the same corrupt ID still refuse. The API report documents how the client continues a page with no healthy items. |
| Damaged stage gives ineffective retry hint | ADDRESSED | `outpost_docs.py:63–67,174–197` distinguishes missing and damaged stages and gives a backup-first remedy scoped to `embedding_corpora/staged/outpost-docs`. The CLI instructions give the same path. A disposable probe using verified staged bytes confirmed both preview and restaging refuse damage with the new hint, moving the lab copy aside preserves its bytes, and restaging recovers the original corpus ID. |

Independent focused run passed 6 selected tests with 41 deselected. Read the
implementer's separate 153-test regression log and real CLI recovery log.
The CLI output retains the verified pinned counts and original corpus IDs.
The independent recovery probe used only previously staged bytes, with no
Git invocation. No product edits, live runtime, owner data or sibling
writes were involved.
