# N-gram baseline independent integration review

Reviewed the six-task plan on `claude/friendly-edison-ja2seg`, from `a338b00` through `adb20c7`, for local release. I inspected the selected changes in the controller’s review package, the approved design, task reports and re-reviews, and the surrounding code that produces and consumes the input evidence. I used temporary local labs for the additional checks below.

### Strengths

- The count model carries history across chunks, keeps validation out of the fit and handles short and unseen trigram histories explicitly. Inspection, generation and the external example use the saved counts and tokeniser. The browser keeps the exact generated IDs through subsequent lookups.
- The evaluation uses the same immutable validation buffers, target range and digest for the standalone score and both GPT context policies. A single selected checkpoint supplies the evidence, tokeniser and weights. The read-only run catalogue and evaluation loader leave pending weight operations for ordinary recovery. Legacy GPT checkpoints remain usable through their existing screens.
- Publication and cancellation have one completion decision. The model operation slot protects an active evaluation or continuation from deletion, reset checks that slot, and the streaming response releases it on disconnect. The browser journey exercises the learner’s actual controls, exported file contents and both themes at phone width.
- I checked the controller’s frozen logs. They record **2,391 server tests passed, five skipped, 1,056 web tests passed**, successful typecheck and production build, and **21 browser journeys passed**. The full browser command took 60.93 seconds. The additional checks below exercise cases outside that coverage.

### Issues

#### Critical

None found.

#### Important

1. **A fresh verified fit can accept a local shard that disagrees with the encoder’s recorded checksum.** `server/modellab/datasets/encoded.py:241` checks local shard sizes and opens the reader. `server/modellab/datasets/token_location.py:86` checks the recorded hash’s syntax. `server/modellab/datasets/input_evidence.py:102` then fingerprints the IDs it reads. These checks never compare the actual shard bytes against the encoder’s recorded SHA-256 before accepting them as evidence. Both the N-gram fit and a new GPT can therefore acquire matching evidence for held-back IDs that contradict the selected text and tokeniser.

   I prepared the normal local cache with the existing service fixture, held-back text `baaa` and character IDs `a=1`, `b=2`. The original held-back targets were `[1,1,1]`. In the closed cache I changed one target to 2, preserving file length, source text and manifest. I independently confirmed the saved shard SHA-256 now disagreed with the file. A new fit completed, and solo evaluation reported `[2,1,1]`. A separate run with ID 99 in the same position published a fresh model and then failed evaluation because the vocabulary had only three entries.

   I also repeated the in-vocabulary case with the longer Task 4 fixture and a genuine new two-step Tiny GPT. The tokeniser gave validation index 1 the ID 1. After the cached ID changed to 2, both new fits succeeded and paired evaluation returned all three policies over indices 1–128 with ID **2** as the first example. This happens before either new model acquires evidence. Existing tests for a change after fit or queue admission cover a different sequence.

   For the new verified paths, check each actual opened shard against its encoder-recorded digest before admitting its IDs. Keep canonical token-ID digesting across shards and check the vocabulary range for both splits. Carry the same checksum protection into the read-only evaluation reopen, so two previously accepted records cannot endorse the same damaged cache. A refusal should identify the affected split and its remedy. Exercise a same-size pre-admission change in both splits, a new GPT and baseline, and retain the existing queue refusal before rewind.

2. **The fit API accepts a tokeniser from a different dataset while the saved privacy mark covers only the selected text.** The picker restricts tokenisers to the dataset that trained them at `web/src/features/ngram/FitModel.tsx:28`. The service reads the tokeniser catalogue entry at `server/modellab/ngram/service.py:26`, checks its ID, type and vocabulary size, and accepts it at line 201 without checking its recorded dataset. The saved model takes its private mark solely from the chosen dataset at line 235. Continuation relies on that saved mark at `server/modellab/ngram/routes.py:166`.

   In a temporary lab I used two public fixtures to check the discrepancy safely. An ordinary fit request completed with dataset `dada00000002`; the selected tokeniser’s own catalogue entry named `dada00000001`. The privacy consequence follows from the saved format and the sampler. A BPE tokeniser can contain whole pieces of its own training text. On a public count fit, an unobserved piece from a private tokeniser would still receive smoothing mass, while the export and continuation would carry only the public dataset’s mark. The public-fixture check establishes the input mismatch. The privacy consequence was assessed from code.

   Apply the picker’s dataset-ownership check to N-gram fit admission using the already opened tokeniser catalogue entry. Reject a mismatch with a specific remedy before encoding or publication. Cover a mismatched pair at the API and preserve the matching private model’s existing confirmation behaviour after source removal.

#### Minor

None recorded.

### Recommendations

Address both findings in the single final fix wave. Focus the shared shard change on paths that claim verified evidence and retain the existing handling of older GPT runs. Include a paired-score regression with an independently encoded expected target and confirm that a refused fit leaves the collection unchanged.

### Declined to judge

- The interleaved recorder, Outpost MCP dataset and code-context/colour features have separate reviews. This pass considered their shared navigation, dataset and teaching interfaces where the N-gram lesson uses them.
- The guide and task reports document the measured CPU, memory and file limits. The exact full-corpus fit with an 8,192-entry **trained** BPE tokeniser remains unmeasured under the owner’s recorded capacity ruling. I used the reviewed measurements.
- Authentication of externally modified checkpoints, manifests and matching metadata lies outside this local consistency mechanism. Finding 1 needs only a damaged cache file with its original manifest intact.
- GPU hardware, real touch devices and remote installations were outside this CPU-only local release review. The frozen browser gate covers the specified Chromium interactions and phone-width layout.

### Assessment

**Ready for local release with fixes.** Hold the preview rollout until both admission findings are corrected and independently rechecked. One currently permits a convincing three-score result for the wrong held-back token. The other permits a persisted count model whose privacy description omits the source of its vocabulary.
