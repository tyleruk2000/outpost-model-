# Manual practice panel implementation report

## Scope

`RunTrainingByHand` is a native, initially closed disclosure. Opening it mounts
local explanatory content and the existing illustrated flow. The first-time
installation instructions are collapsed separately. All three shell blocks
label the Terminal window and checkout, have independent copy buttons, and
retain selectable code on clipboard refusal. The guide links include the
evidence table, failure and repetition section, allowlisted source viewer and,
for training and comparison, the manual request recipes.

The disclosure follows the primary forms and actions. Dataset detail delegates
the Pipeline and Export tabs to their content. A ready dataset with no recorded
Pipeline stages still offers the exercise alongside the empty state. The GPT
training form, short lesson and guided experiments each own their active
page, including the guided empty-data state. The run view uses comparison
context for a short lesson run. Standalone run comparison and experiment
results share charts, with one disclosure on each page. A generic Compare
runs screen with no selected IDs can show the lesson. A selected encoder, an
encoder run and mixed or all-encoder comparisons keep their existing encoder
journeys. An experiment whose runs are all deleted has no run kind to teach
from. Dataset list/detail errors and unresolved run identities retain their
existing state views.

## Focused tests

- Component RED from `pnpm --dir web test src/components/RunTrainingByHand.test.tsx`
  failed to resolve the missing component. The initial route regression run
  produced 11 failures for the missing disclosure and 160 passing tests.
  Wiring RED log (local evidence: `/private/tmp/modellab-manual-batch2-ui-wiring-red2.log`)
- Final GREEN ran 192 passing tests across 12 files in 5.30 seconds. The
  component tests cover native closed/open state, no fetch or EventSource,
  stage copy, links, first-time setup, exact guide code and clipboard text,
  and a denied clipboard fallback. Route tests pin one disclosure on each
  wired surface and encoder exclusions on Train, Run, Compare and Experiment.
  Focused log (local evidence: `/private/tmp/modellab-manual-batch2-ui-focused-final.log`)
- Production build, including TypeScript validation, exited zero in the
  frozen browser candidate. Build log (local evidence: `/private/tmp/modellab-manual-batch2-ui-build.log`)

```sh
pnpm --dir web test src/components/RunTrainingByHand.test.tsx src/features/datasets/{Datasets,Pipeline,DatasetExport}.test.tsx src/features/tokenisers/Tokenisers.test.tsx src/features/learn/TokeniserLesson.test.tsx src/features/train/{Train,TrainingLesson,Experiments}.test.tsx src/features/runs/{Runs,CompareRuns,ExperimentPage}.test.tsx
pnpm --dir "$candidate/web" build
node /private/tmp/modellab-manual-batch2-ui-browser.cjs
```

One pre-existing continuation assertion read its query state before an
asynchronous notification during an intermediate parallel test run. The
unchanged assertion passed in the isolated training lesson suite and both
subsequent complete focused runs.

## Chromium checks

Browser plugin was unavailable, so the repository's Playwright Chromium ran
against `http://127.0.0.1:55701` with a frozen backend from `8f50c13`.
Current web code and guide assets were copied to `/private/tmp/modellab-manual-ui-candidate.cwuCwd`.
The frozen web files match the hashes below. The lab used network mode off
and `/private/tmp/modellab-manual-ui-practice.6Pah7v` for its data. The reviewed lifecycle script generated dataset
`9de04318a472`, tokeniser `225d11aa3826`, and run `3bed69566376` with
checkpoints 0, 12 and 24. The paired request from the guide generated experiment
`a77c957d8f98` and both comparison runs. The practice server stopped cleanly
with Ctrl-C after the checks. The data and build remain available as disposable
evidence.

| Check | Actual result |
| --- | --- |
| Main app identity | Each tested route loaded a visible page title. The representative short lesson title matched its exact URL. |
| Keyboard | From the primary start button, Tab reached the closed disclosure with visible focus. Enter expanded it. Tab and Space expanded first-time setup. Further Tab reached each copy button and code pane. Space closed the parent again. |
| Clipboard and requests | All three actual clipboard values matched the guide in every width/theme. Opening, expanding setup, scrolling and copying made zero requests during the keyboard sequence. |
| Desktop layout | At 1,440 × 1,050 in both themes, document width was 1,440 px. The server listing measured 1,219 px inside a 1,106 px scrollable pane. |
| Phone layout | At 390 × 844 in both themes, document width was 390 px with setup closed and open. The same listing scrolled inside a 312 px pane. ArrowRight moved code while page scrollX stayed zero. |
| Route coverage | Fifteen sample-backed and generic routes rendered a single initially closed panel at 390 px in dark mode, including all five dataset views, tokeniser detail and lesson, ordinary and guided Train, the actual saved GPT run, generic and actual comparison, and the actual paired experiment. The short-training route passed the full keyboard matrix. Encoder Train rendered its encoder form with no GPT panel. |
| Guide destinations | Both documents and the Python source view rendered. Each deep link focused its exact destination heading. |
| Browser health | Zero console warnings/errors, uncaught exceptions, framework overlays or requests outside the practice origin. |

Browser script (local evidence: `/private/tmp/modellab-manual-batch2-ui-browser.cjs`) ·
Browser log (local evidence: `/private/tmp/modellab-manual-batch2-ui-browser.log`) ·
Desktop screenshot (local evidence: `/private/tmp/modellab-manual-batch2-ui-desktop.png`) ·
Panel screenshot (local evidence: `/private/tmp/modellab-manual-batch2-ui-panel.png`)

## Owned files and frozen diff

The scoped patch relative to `8f50c1331876cfe1b1ed473f1b148da1e831ca6a` has SHA-256
`c51fe96495f1ebdf432b90955bb397c23abecb56e4acc8218cff71f924d8df70`. Its reverse-apply check and Git whitespace
check both exited zero. Scoped patch (local evidence: `/private/tmp/modellab-manual-batch2-ui.diff`)

| File | Git blob | SHA-256 |
| --- | --- | --- |
| `web/src/components/RunTrainingByHand.css` | `47d9ed9e30bd93ef0a24556f88d3f0421277de57` | `e194c990da9f2ca344c1095a8a6f20efc623a08c982befd0b83efe4407ff8a30` |
| `web/src/components/RunTrainingByHand.test.tsx` | `f7085097f1f7e5c3780cc808ef15cfcebdb34501` | `1b92283ff40d8ef9cc4d9510c84b5ad961a220e1bb7c260ccc5766c3ef91a900` |
| `web/src/components/RunTrainingByHand.tsx` | `b1629d7d40c7d1144a2fb6a8f2617be087cd564d` | `9d010741e1047f3707d8791477581cedb483bd201baaf652624ad5a3ccaffe06` |
| `web/src/features/datasets/DatasetDetail.tsx` | `db679532e6e5c817446ae5f7fd1ef532264b49e8` | `4b459063a926375cc4ffe2556936905e7c18b11f5adbfa9172f8c6184bf6d64d` |
| `web/src/features/datasets/DatasetExport.tsx` | `4d144e4d7008fde8d1f92679dd4ced4299b6ccba` | `9102d3e887ca2e83ea89461c280619d17f88956ca7e4950c1668b3e2298bb98e` |
| `web/src/features/datasets/DatasetList.tsx` | `441dc657fbc7244d24852df0a3638596dd778e7b` | `43aeecc88ca1d0275a02cb8688a149c2e2b75048f7e97507a1503f21c0a03150` |
| `web/src/features/datasets/Datasets.test.tsx` | `b3b6c86fc808fb90c1e8ba3099e7f810cfee2a99` | `02cb2729587bb0e681260271b75a84431ccd687ed4976678beea2865fa2ae839` |
| `web/src/features/datasets/Pipeline.tsx` | `a1faf573dc7d561335619f0e2729934cf61d4767` | `e470aadb93fc30c4aab0918fb01b48cc0ea7fb0b49188468257f6ef02787cc16` |
| `web/src/features/learn/TokeniserLesson.test.tsx` | `4c4e1be037c943708991efb86e05e916747b202d` | `9f3597d3b5b50bd097902203ee163ce4b122816421e5626d3c96b44b6340e55e` |
| `web/src/features/learn/TokeniserLesson.tsx` | `0a0282ad0928cbb0f3ee42ec0008348bac1c161b` | `0b2a1b3148f8a0573e33fd46760729efa705486729f641de851e3141f1a56648` |
| `web/src/features/runs/CompareRuns.test.tsx` | `3e0ee742c5701b525981f3bc3f78c568bed0d789` | `aa2ff2ddf2b0e289e38aca6f2211d416f0df950ff44d1d13445e5429894151c0` |
| `web/src/features/runs/CompareRuns.tsx` | `221eccba9710c8d7ad98e758e61f487c96bb728e` | `3338ac69acfc57cdc1989386e2490ff47fc5db51d0446366e790ced4e3b35c0d` |
| `web/src/features/runs/ExperimentPage.test.tsx` | `5d362599fc14076f6c1d0edabe810e3f22fd97bb` | `105ebe5eb039874734391a018b7862e5c0987d8ece2f86472439777c8679ec6d` |
| `web/src/features/runs/ExperimentPage.tsx` | `4488d0f5f05240f34a6d29fb25cd1e2ff686eafc` | `180a715863dd789a5ebe0b1706dd53743116ef9e4fcdfb81fc2edad215b17ff3` |
| `web/src/features/runs/RunView.tsx` | `b7fc1d0cff2ce91fafdfd58b3b8155d49f5e1633` | `52f643dc161b8a5af35f57108175ba4b24e0eed223f91bc44f5be4933ced41e5` |
| `web/src/features/runs/Runs.test.tsx` | `41cd35c846df9dabbf209084102d8380cf31fa6c` | `4f39ea2f2865a311d936c95e37140fc37df4dd8f9924ce16d8852e90ec7595e0` |
| `web/src/features/tokenisers/TokeniserDetail.tsx` | `354085f9e873248a44fe8135fcbe3d196ce06242` | `1010a1e79cb2007ff6c39ad0bc335d196dc8503f4c46cc54b9021f3a099980ba` |
| `web/src/features/tokenisers/TokeniserList.tsx` | `ebe3e9c5ac5e196642c118e2137c8ab879d8ebd7` | `d4024081de4fd1c4e0f130952a489339d8ea82e8aeccde2fe9a302c7d78f7144` |
| `web/src/features/tokenisers/Tokenisers.test.tsx` | `0aeb0f95c4296670feb0e27abaeaf36007ad2b4d` | `a103979a9d071473e44c1fa95a3b997652867a35e4527ecaf4068062a45176fb` |
| `web/src/features/train/Experiments.test.tsx` | `3127b31a45c6b8d228f29906b6b10a2ef6af419b` | `3452667148baa604df1736ce75074fd0824864dc3b209bcd56c3eec4c3c1a542` |
| `web/src/features/train/Experiments.tsx` | `9ca69d5001a7b2babd8c599bfb357d9bf3424852` | `0d3102c5f3d6eba8210ce291e4d262a75080be4ddd7528342fcfb719d90840a2` |
| `web/src/features/train/Train.test.tsx` | `c29bb963eda362d1e9f4e288e49ad9997d3bf9ad` | `d92739beef8023d8f21aff82b854adbb4926c5d740614d7b3226e9e072a8ffdd` |
| `web/src/features/train/TrainScreen.tsx` | `bce793674883c20774613d246f195e07ea6ba4bb` | `f8156e12b6fd34c2f150d45bf2d32cbf3a5330a066cacff3ad5a686d72eb3d57` |
| `web/src/features/train/TrainingLesson.test.tsx` | `3b95bea82a2766ff179726cbe7b1e126e0277ee0` | `50d659277afa69438c978b8393a8e973459477b5e405817befd66ae512e0047c` |
| `web/src/features/train/TrainingLesson.tsx` | `bdb3ee402be2e650ac12ff12b330fa299446b69f` | `2d1a9f2e1d5f999f7c2e582d70a9c3bb5d6b16bb3498999f182ff2ec4df6d01c` |

## Correction 1 after independent review

The block shared by the guide and web panel starts the server only after
`mktemp` succeeds, yields a nonempty path, and the shell resolves that path
with `pwd -P`. Creation and resolution failures return status 1 and print an
error. The follow-on guide supplies the exact shell expression to compare an
earlier aliased path with `data_dir`. It asks learners to verify network mode
and recover the path from Terminal 1 if needed.

- The component suite's RED run reported three new failures. The previous
  command returned success on a real creation failure and on a successful
  empty result. It printed an alias for a valid directory. The final run
  passed all 11 tests, including those three regressions and the exact
  display and clipboard comparison. RED log (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction-unit-red.log`) ·
  GREEN log (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction-unit-green.log`)
- An inert `uv` in both Bash and Zsh received zero calls after real
  `mktemp` failure, empty output or physical resolution failure. Each shell
  returned status 1. With an alias to a directory containing spaces and an
  apostrophe, the path printed by Terminal 1, received by the stub and
  resolved by the follow-on guide were identical and physical. The stub also
  verified port 18321, one thread, loopback bind, network mode off and
  offline invocation flags. Shell check (local evidence: `/private/tmp/modellab-manual-batch2-ui-shell-check.py`) ·
  Shell log (local evidence: `/private/tmp/modellab-manual-batch2-ui-shell-check.log`)
- The frozen copy's production build exited zero. Chromium tested the
  corrected command on the representative short training lesson at
  1,440 × 1,050 and 390 × 844 in both themes. It recorded byte-for-byte
  agreement between all three clipboard values and the guide in each case,
  zero requests during interaction, and keyboard scrolling inside the
  labelled pane. Document widths remained 1,440 and 390 px respectively.
  The server listing measured 1,247 px inside 1,106 and 312 px panes.
  No browser warnings, errors or external requests were recorded. This
  check reused the disposable practice records and ended with the local
  listener stopped. The startup recipe itself was exercised with the inert
  stub. Build log (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction-build.log`) ·
  Browser log (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction-browser.log`) ·
  Corrected desktop screenshot (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction-desktop.png`)

```sh
pnpm --dir web test src/components/RunTrainingByHand.test.tsx
python3 /private/tmp/modellab-manual-batch2-ui-shell-check.py
pnpm --dir "$candidate/web" build
node /private/tmp/modellab-manual-batch2-ui-correction-browser.cjs
```

### Corrected scope and hashes

The correction-only patch SHA-256 is `8646fe46b83bcd912e84b63e102b8ab59071e85cfd062d8b9a1f8d8a5e094333`.
The complete 27-file UI and guide patch against `8f50c1331876cfe1b1ed473f1b148da1e831ca6a` has
SHA-256 `41d146d7f02682b390cfa45f9f1b891cfc1a64dd792b926935f29ff58b4ef4d4`. Both reverse-apply checks and
the scoped whitespace check exited zero. Every listed file matches the
bytes in the browser candidate. Correction-only patch (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction1.diff`) ·
Complete corrected patch (local evidence: `/private/tmp/modellab-manual-batch2-ui-corrected-full.diff`)

| File | Git blob | SHA-256 |
| --- | --- | --- |
| `docs/manual-training-requests.md` | `6ff126ef977c43a4e06bbce37a42c3c875057fb4` | `22530f76b641f678fb8fcbacbc9bbe96447aaa46eed5dcd787f5cf4f316530eb` |
| `docs/run-a-training-lesson.md` | `e1941c2cd82cdc43663eeb5ecebe535ac4a5333b` | `5976f322a541f7e1bf3aa07ec07e1b9e1a69d2a6ecb46388096362cf48d2079e` |
| `web/src/components/RunTrainingByHand.css` | `47d9ed9e30bd93ef0a24556f88d3f0421277de57` | `e194c990da9f2ca344c1095a8a6f20efc623a08c982befd0b83efe4407ff8a30` |
| `web/src/components/RunTrainingByHand.test.tsx` | `baa3a2f070cb0de5adb4d9b5915df50ed8703632` | `92c0d2df4cbb8e165790324b0679a9bf3ce8bf36c3c97e8c345f8d145d1b26e3` |
| `web/src/components/RunTrainingByHand.tsx` | `1682bc7408a23109fb91a29ed8eb5d45ccc2064f` | `c6d01fbc1a63ce0a5b62b53b95a06e0f9a5890b78881b69f9188e5324f16a96b` |
| `web/src/features/datasets/DatasetDetail.tsx` | `db679532e6e5c817446ae5f7fd1ef532264b49e8` | `4b459063a926375cc4ffe2556936905e7c18b11f5adbfa9172f8c6184bf6d64d` |
| `web/src/features/datasets/DatasetExport.tsx` | `4d144e4d7008fde8d1f92679dd4ced4299b6ccba` | `9102d3e887ca2e83ea89461c280619d17f88956ca7e4950c1668b3e2298bb98e` |
| `web/src/features/datasets/DatasetList.tsx` | `441dc657fbc7244d24852df0a3638596dd778e7b` | `43aeecc88ca1d0275a02cb8688a149c2e2b75048f7e97507a1503f21c0a03150` |
| `web/src/features/datasets/Datasets.test.tsx` | `b3b6c86fc808fb90c1e8ba3099e7f810cfee2a99` | `02cb2729587bb0e681260271b75a84431ccd687ed4976678beea2865fa2ae839` |
| `web/src/features/datasets/Pipeline.tsx` | `a1faf573dc7d561335619f0e2729934cf61d4767` | `e470aadb93fc30c4aab0918fb01b48cc0ea7fb0b49188468257f6ef02787cc16` |
| `web/src/features/learn/TokeniserLesson.test.tsx` | `4c4e1be037c943708991efb86e05e916747b202d` | `9f3597d3b5b50bd097902203ee163ce4b122816421e5626d3c96b44b6340e55e` |
| `web/src/features/learn/TokeniserLesson.tsx` | `0a0282ad0928cbb0f3ee42ec0008348bac1c161b` | `0b2a1b3148f8a0573e33fd46760729efa705486729f641de851e3141f1a56648` |
| `web/src/features/runs/CompareRuns.test.tsx` | `3e0ee742c5701b525981f3bc3f78c568bed0d789` | `aa2ff2ddf2b0e289e38aca6f2211d416f0df950ff44d1d13445e5429894151c0` |
| `web/src/features/runs/CompareRuns.tsx` | `221eccba9710c8d7ad98e758e61f487c96bb728e` | `3338ac69acfc57cdc1989386e2490ff47fc5db51d0446366e790ced4e3b35c0d` |
| `web/src/features/runs/ExperimentPage.test.tsx` | `5d362599fc14076f6c1d0edabe810e3f22fd97bb` | `105ebe5eb039874734391a018b7862e5c0987d8ece2f86472439777c8679ec6d` |
| `web/src/features/runs/ExperimentPage.tsx` | `4488d0f5f05240f34a6d29fb25cd1e2ff686eafc` | `180a715863dd789a5ebe0b1706dd53743116ef9e4fcdfb81fc2edad215b17ff3` |
| `web/src/features/runs/RunView.tsx` | `b7fc1d0cff2ce91fafdfd58b3b8155d49f5e1633` | `52f643dc161b8a5af35f57108175ba4b24e0eed223f91bc44f5be4933ced41e5` |
| `web/src/features/runs/Runs.test.tsx` | `41cd35c846df9dabbf209084102d8380cf31fa6c` | `4f39ea2f2865a311d936c95e37140fc37df4dd8f9924ce16d8852e90ec7595e0` |
| `web/src/features/tokenisers/TokeniserDetail.tsx` | `354085f9e873248a44fe8135fcbe3d196ce06242` | `1010a1e79cb2007ff6c39ad0bc335d196dc8503f4c46cc54b9021f3a099980ba` |
| `web/src/features/tokenisers/TokeniserList.tsx` | `ebe3e9c5ac5e196642c118e2137c8ab879d8ebd7` | `d4024081de4fd1c4e0f130952a489339d8ea82e8aeccde2fe9a302c7d78f7144` |
| `web/src/features/tokenisers/Tokenisers.test.tsx` | `0aeb0f95c4296670feb0e27abaeaf36007ad2b4d` | `a103979a9d071473e44c1fa95a3b997652867a35e4527ecaf4068062a45176fb` |
| `web/src/features/train/Experiments.test.tsx` | `3127b31a45c6b8d228f29906b6b10a2ef6af419b` | `3452667148baa604df1736ce75074fd0824864dc3b209bcd56c3eec4c3c1a542` |
| `web/src/features/train/Experiments.tsx` | `9ca69d5001a7b2babd8c599bfb357d9bf3424852` | `0d3102c5f3d6eba8210ce291e4d262a75080be4ddd7528342fcfb719d90840a2` |
| `web/src/features/train/Train.test.tsx` | `c29bb963eda362d1e9f4e288e49ad9997d3bf9ad` | `d92739beef8023d8f21aff82b854adbb4926c5d740614d7b3226e9e072a8ffdd` |
| `web/src/features/train/TrainScreen.tsx` | `bce793674883c20774613d246f195e07ea6ba4bb` | `f8156e12b6fd34c2f150d45bf2d32cbf3a5330a066cacff3ad5a686d72eb3d57` |
| `web/src/features/train/TrainingLesson.test.tsx` | `3b95bea82a2766ff179726cbe7b1e126e0277ee0` | `50d659277afa69438c978b8393a8e973459477b5e405817befd66ae512e0047c` |
| `web/src/features/train/TrainingLesson.tsx` | `bdb3ee402be2e650ac12ff12b330fa299446b69f` | `2d1a9f2e1d5f999f7c2e582d70a9c3bb5d6b16bb3498999f182ff2ec4df6d01c` |

## Separate export lesson links

The Export stage and the training lesson's evidence section now lead to the
new Terminal export guide. This is part of the broader hands-on scope. The
new export programme and its guide registration are owned by the controller.

The new stage-specific assertion failed once for the absent link, then
passed in the final 38-test run across the panel, Datasets and GuideMarkdown.
The guide contents check passed all five tests after the controller
registered the unrelated Spark guide. The export-link build exited zero.
The final Chromium check repeated the four keyboard/clipboard scenarios,
then opened the new export guide by keyboard from both the Dataset Export
panel and the training lesson at 390 px. Both rendered the destination at
`/guides/export-a-dataset-by-hand` with zero write requests. The disposable
listener stopped after the checks. Focused test log (local evidence: `/private/tmp/modellab-manual-batch2-ui-export-link-final.log`) ·
Guide contents log (local evidence: `/private/tmp/modellab-manual-batch2-ui-final-guides.log`) ·
Browser log (local evidence: `/private/tmp/modellab-manual-batch2-ui-final-browser.log`) ·
Build log (local evidence: `/private/tmp/modellab-manual-batch2-ui-export-link-build.log`)

- Export links only, SHA-256 `8add5adb4261f2d98b0a5ccd63f00e124b6da9a7361e31f1d4f222c174a49059`. Patch (local evidence: `/private/tmp/modellab-manual-batch2-ui-export-links.diff`)
- Review correction and separate export links against the pre-review files,
  SHA-256 `a0119e0ece4e938e5ea66389c39822e66a472b9ced6541bc1478eee83b64891b`. Patch (local evidence: `/private/tmp/modellab-manual-batch2-ui-correction1-and-export-links.diff`)
- Final 27-file UI and guide scope against `8f50c1331876cfe1b1ed473f1b148da1e831ca6a`,
  SHA-256 `fdc9406a38548fecd3cbbfaa0f9437fc2fdc36a0769c6383b1ad6f8c3d382ca0`. Patch (local evidence: `/private/tmp/modellab-manual-batch2-ui-final-full.diff`) ·
  Complete file hashes (local evidence: `/private/tmp/modellab-manual-batch2-ui-final-hashes.tsv`)

All three final patches passed reverse-apply checks and the scoped
whitespace check exited zero. The 27 owned files match the browser build.
