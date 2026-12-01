# Model microscope fixed-reference numerical core

Author handoff for `lab-g3c.9`. This preparatory slice changes only the two listed repository files. It provides a pure NumPy calculation for later integration. The release still depends on source admission and exact revision claims, private consent, cache/cancellation, API/shell, terminal and browser evidence, and independent review. No commit, dependency, owner data, shared reader change or outbound request was made.

## Patch and identity

| File | SHA-256 |
| --- | --- |
| `server/modellab/inspect/model_projections_math.py` | `28d791afa2af07209789097b9e2edd6554473f58b4617d09c781e7325f65f352` |
| `server/tests/test_model_projections_math.py` | `ec65ea37b090f463ab60b0b623c6585e3160087d8d30bd2bb45e0ef4e8fad3cb` |
| `/private/tmp/modellab-microscope-projections-core.patch` | `9f35f4baaad7511b0113bbbe13f5d4d5529eafe2a645238b4c73866211d8ea67` |
| `/private/tmp/modellab-microscope-projections-core-receipt.json` | `de8b241a9db4b356c629f41396907ad20675344dc6a61ef14297cd53580af499` |
| `/private/tmp/modellab-microscope-projections-contract.md` | `169da0fe33ca1ea81aa6ff1c570bf1d5d6ab079db6c8e6c6b56484f3b0259c28` |

`git apply --reverse --check /private/tmp/modellab-microscope-projections-core.patch` succeeded against the two current working files. The contract's manual example now calls for deliberate `confirm_private:true` after identifying the isolated lesson lab.

## Integration interface

- Use `check_table_shape(V,C)` on verified checkpoint metadata before native decoding or copying. Shape limits are 4,096 IDs, 384 native numbers per ID, 524,288 table cells and 134,217,728 scalar multiply-accumulates for the reference scatter. Copy the complete row-major `tok_emb.weight` in ascending ID order as little-endian binary32 into `EmbeddingTable(V,C,bytes)`. Its frozen dataclass rejects writable containers and wrong payload lengths. The module imports neither Torch nor any app/reader service. Callers establish matching source authority, vocabulary and tokeniser identity.
- `project_frames(tuple_of_tables, reference_index=...)` accepts one to four shape-compatible tables. It applies the one selected saved reference's Float64 mean and basis, preserves input order and returns all raw projected coordinates. `Projection.frames` is in input order. `Projection.basis.axes` contains active unit axes as native-width rows. Each frame's coordinate row is an immutable XYZ tuple. Use the first two columns for 2D. Rank-deficient display positions are padded to XYZ while the rank and axes fields explicitly describe which axes exist. Zero numeric radii are returned as measured. A default window for a zero extent belongs to the renderer.
- Use Float64 symmetric `eigh` on the reference scatter matrix. Numerical threshold is `64*eps64*max(V,C)*max(top_eigenvalue,0)`. The orientation of isolated axes is pinned by the largest absolute native loading with lowest feature index for numerical ties. Active adjacent near-tied eigenvalues are grouped. A tied block chooses an orthonormal orientation using its full subspace projector, ascending native feature anchors and two re-orthogonalisation passes. Half-open zero-based `tied_blocks` describe ties touching the first three axes, and can extend beyond index 3. Threshold behaviour and near-tied orientation are floating-point conventions, with no portable bitwise promise across LAPACK implementations.
- Each frame supplies `spread_2d` and `spread_3d` as full squared variation, shown squared variation and fraction. Variation uses that frame's own centre, measured directly along the fixed basis. Zero denominator yields `None` and positive denominator with zero retained variation yields numeric zero. Coordinates preserve translation in the reference coordinate system. One radius per dimensionality encloses the complete cohort and every orthographic rotation. The method fits every accepted token row and contains no sampling.
- `token_neighbours(table, token_id, limit=12)` discloses the original native row, its norm and scope counts. It orders defined scores in Float64 across the full native width by decreasing score then increasing ID when scores are exactly equal. Zero-norm candidates and self are omitted. A zero-norm selected row yields no ranked list and all otherwise eligible IDs count as undefined. Opposite/perpendicular cosine remain numerical minus one/zero. `returned` is a property of `TokenNeighbours`. Include it explicitly if using generic dataclass serialisation.
- `ProjectionBudget`, `ProjectionValues` and `ProjectionCalculation` are separate error boundaries for later API mapping. A malformed source or cohort supplies no partial result. The numerical core has no asynchronous side effects or jobs. Source-specific failures, check stages, thread/process cancellation and live rechecks belong to the caller.

## Tests and numerical receipt

The focused tests were written first. Direct pytest initially failed collection with the expected missing numerical module. The project wrapper's cache path was unwritable under the current permissions. The installed environment, current checkout on `PYTHONPATH`, no network and no environment changes gave the following final result:

```sh
env MODELLAB_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest \
  -c server/pyproject.toml -n 0 --basetemp=/private/tmp/modellab-projections-numerical-core-fixture \
  server/tests/test_model_projections_math.py
```

**24 passed in 1.02 s.** Coverage includes the hand-calculated translated/compressed comparison, a tied four-direction subspace that crosses the view boundary, nearly tied order, rank 0–2, a single token, fewer native columns, zero versus undefined spread, native float32 extremes, non-finite hidden IDs, work and shape limits, immutable output, zero/perpendicular/opposite cosine and exact versus display-rounded ties. The ordinary authored test trained a CPU GPT, loaded its files separately with `torch.load(weights_only=True,map_location="cpu")`, verified actual 0/2/3 and matching frozen tokeniser bytes, checked reference directions and all frame values against independent NumPy SVD, reconstructed individual cosine scores directly and checked file digests and Torch's CPU RNG unchanged after the analysis.

The receipt includes the full projected arrays and each complete selected native row. Test run `537c3b02aef2` has vocabulary 32, width 32, reference rank 31 and frozen-tokeniser digest `74c3aa27aebde49d8903b3e6b8d616e5960abbf3d5e5f7509e16617b968e152e`. Its SHA-256 source file digests in the receipt are independent fixture digests. App-level descriptor revisions are intentionally outside this pure numerical fixture.

| True saved source | 2D fraction | 3D fraction | Native ID 7 values, columns 0–2 | Neighbour IDs, first three |
| --- | ---: | ---: | --- | --- |
| Checkpoint 0 | 0.2172040651 | 0.3172968145 | 0.0246960260, 0.0355623662, 0.0504621156 | 21, 20, 15 |
| Snapshot 2 | 0.2164653857 | 0.3168489282 | 0.0213955399, 0.0385694392, 0.0537058339 | 15, 20, 21 |
| Checkpoint 3 | 0.2162637354 | 0.3162531122 | 0.0211071502, 0.0387648642, 0.0538126826 | 15, 20, 21 |

Common radius was 0.09580234228878604 in 2D and 0.10098217523669717 in 3D. These are numerical properties of the saved fixture.

## Measurements and scope

Measured in separate runs on macOS 15.6.1, Darwin arm64, Python 3.15.2, NumPy 2.5.5 with Accelerate, and the four thread environment settings above set to 1. Peak RSS uses macOS `getrusage` bytes, baseline is after fixture allocation/imports and before first calculation. Eleven repetitions per run, with the warm median/max over ten. Cosine timings are one query for each frame combined. These are local pure-core measurements. Native load shown for the authored run is direct CPU Torch load. The numbers contain neither the production exact archive decoder, job/HTTP/serialisation and browser overhead, nor a measurement while training is active.

| Fixture | Native load ms | Projection first / warm median / warm max ms | Cosine warm median ms | Process peak RSS before / after, bytes |
| --- | ---: | --- | ---: | --- |
| Authored 3 × (32 × 32) | 7.333 | 0.492 / 0.205 / 0.269 | 0.0745 | 216,645,632 / 216,989,696 |
| Synthetic 4 × (1,024 × 362), 134,193,152 reference scatter operations | — | 18.580 / 17.2285 / 20.326 | 2.036 | 45,760,512 / 104,841,216 |
| Synthetic 4 × (4,096 × 128), maximum copy and output sizes | — | 15.762 / 14.3675 / 17.305 | 3.3855 | 47,824,896 / 139,657,216 |

The near-limit peak includes numerical-library and allocator overhead, and rose by 91,832,320 bytes in the largest-output process. This is why the coarse table/receipt budgets cannot be represented as total RSS. Cancellation latency, production decode cost and training coexistence still need a measured integrated run. The reproduction helper is `/private/tmp/modellab-microscope-projections-core-profile.py`. The authored and synthetic raw profiles are `/private/tmp/modellab-projections-profile-authored.json`, `/private/tmp/modellab-projections-profile-scatter.json` and `/private/tmp/modellab-projections-profile-output.json`.

The parent requested focused gates only while shared code is changing. Full server/web and browser release gates were not run in this slice.

## Review correction 1

The reviewer found that a permissible floating-point overshoot could win against an equal cosine score before both values were displayed as 1. The new regression first failed with full ordering [2, 1] on the proportional native rows [-60,24], [-180,72], [-300,120]. After validation of the maximum allowed overshoot, the core now corrects the endpoint on every score before sorting and truncating. Query ID 0 returns exactly [(1,1.0),(2,1.0)]. A limit of one retains ID 1. The earlier test covering genuinely distinct scores with equal rounded display values is unchanged and passes.

- Targeted red: **1 failed, 24 deselected**, with [(2,1.0),(1,1.0)] instead of [(1,1.0),(2,1.0)].
- Targeted green: **2 passed, 23 deselected**, checking both corrected endpoint ordering and the existing rounded-display case.
- Final scoped gate: **25 passed in 1.04 s**, using the same Python invocation above and a fresh `--basetemp=/private/tmp/modellab-projections-numerical-core-round1`.
- Reopened the three original disposable CPU saves, verified their file digests and re-ran the corrected core. All coordinate, spread and cosine values matched the original authored receipt exactly. The receipt and original performance measurements retain their initial hashes.

| Final candidate or correction artifact | SHA-256 |
| --- | --- |
| `server/modellab/inspect/model_projections_math.py` | `42362ea746ba687dc5b8b2b7e4a4568b0064bcb346f3632ffe033bf1f10f0e6a` |
| `server/tests/test_model_projections_math.py` | `3ad3056e03599c5bce537e2ec8fbb9578ca86f057ce3fa9e561169a2b148cdc2` |
| `/private/tmp/modellab-microscope-projections-core-fix-round1.patch` | `065815254c4602a193e6e1fc520ce0d06cc797dd1f4aa854a71c76a48ad667c1` |

The fix-only patch applies after the original submission patch. Its reverse check passed on the current working files. Independent re-review is pending.
