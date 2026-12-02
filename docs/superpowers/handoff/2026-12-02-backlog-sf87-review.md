# Independent review of curated visual references

Reviewed the Resources cards, the Chat and Tiny guide additions, the README reference section, and the saved public source evidence for `lab-sf8.7`.

## Findings on the initial diff

- The Tiny guide described a row lookup in the external embedding example. The checked Bycroft walkthrough takes the second **column** of its token embedding matrix for B, token ID 1. Use “embedding-table lookup” for the external step, or explicitly compare its column convention with the lab's row convention.
- The authentic evidence categories can be clearer. The Polo Club page runs a live pretrained GPT-2 small in the browser. Bycroft's project describes the checked `nano-gpt` walkthrough as minGPT’s working A/B/C letter-sorting example. The checked overview and Embedding screenshots show that selected mode, with the fixed example `CBABBC` → `ABBBCC`. The author's documentation separately says its GPT-2 small view does not download the weights. Qualify the description by the checked mode and leave other modes unreviewed. [Polo Club explainer](https://poloclub.github.io/transformer-explainer/) · [Bycroft's project](https://github.com/bbycroft/llm-viz#llm-visualization)
- The Chat and Tiny guides named return actions in bold text but lacked direct links to the local activities. The Resources returns do target actual screens. `/chat` matches the Chat route, `/tiny-laboratory` opens Tiny and `/learn/follow` opens the connected example. Guide links to the last route need the reader's screen allowlist to admit it. The browser exercise should activate disclosures by keyboard and check exact paths, including the existing Polo Club card.

## Confirmed evidence and verification

- Dentro’s collection is a directory and the card correctly limits the claim to reviewed examples. The archived example HTML loads a `dataset.json` record with three runs at temperatures 0.5, 1 and 1.5. The record names `Qwen3.5-2B-MLX-8bit`, records scores and the chosen index, and supplies four candidates in scored rows. The HTML computes a softmax over those four scores for the bars. Its next displayed input comes from the same saved sequence with one more token. The existing card and guide honestly distinguish the bars from full-vocabulary probabilities and the illustrative motion from recorded scores. [Dentro collection](https://dentro.de/ai/visualizations/) · [Prediction graphic](https://dentro.de/ai/visualizations/next-word-prediction/graphic.html)
- The cards render literal HTTPS links with a new-tab label and `noreferrer`. The guides render ordinary anchors from Markdown. No remote images, scripts, frames, connection hints, private URL fields or fetch effects were added to Model lab. The static and interactive references leave the exact local Chat, Follow and Tiny evidence paths in place. The [first-use audit](2026-12-02-first-use-all-pages-review.md) records tests of those existing real model activities and tracks further architecture work separately.
- Independently ran the Resources, guide catalogue and Guide Markdown test files against the initial review state. All 26 tests passed. `git diff --check` passed. The full-width and narrow-browser check for these new cards belongs to the implementation gate. This review read the public source pages and captured evidence, without loading their models into Model lab.

## Rereview of corrections

All four local card destinations are now asserted exactly. The Chat, Tiny and Resources guides link directly to the relevant lab screens. The guide allowlist admits `/learn/follow`, and the guide link test checks that it resolves to a real route. The evidence descriptions identify live browser GPT-2 and Bycroft’s checked letter-sorting example. The Tiny guide describes the embedding lookup without assuming a row orientation. No further blocking findings in this scope.

All 26 focused tests passed on the corrected state. The Resources unit test checks anchor focusability and disclosure content. Native Enter activation, reduced motion and light/dark viewport checks remain with the separate browser run.
