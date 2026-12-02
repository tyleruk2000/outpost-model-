# Task 2 retrieval worker

The worker searches the immutable snapshot selected by the caller. It seals a
`SearchReceipt` with the snapshot ID and digest, original question, all candidate
rows, default selected IDs, no-match reason and elapsed wall time through scoring.
The shared store reopened the exact receipt in the focused tests. The catalogue
summary has no question or chunk text.

## What is measured

- Word search counts letters and numbers with attached Unicode marks after NFKC
  normalisation and case folding. The version identifies the Unicode database.
  The snapshot keeps the ordered chunk lengths, average and document frequencies.
  The receipt records distinct query terms in first-appearance order, their
  counts and document frequencies, positive BM25 IDF and each matching term's
  contribution. Missing sparse entries contribute zero. Repeating a term records
  its query count and gives it one contribution. Scores of zero stay unranked.
- Dense search opens and rechecks a full scratch encoder step at its expected
  descriptor revision. The same checked reader powers `pin_encoder`, which
  returns the real tokeniser and step identity without running a forward pass.
  Search encodes the actual first 64 Unicode characters in evaluation mode and
  with gradients disabled, with at most 32 rows per forward. It saves the
  prefixes, token IDs, unknown positions, omitted counts, pooled norms, 32
  coordinates, coordinate products, vector norms and the native dot product of
  the already normalised vectors. The native function uses this value as cosine.
  Empty and near-zero vectors retain their observed encoding and receive no
  score. Valid signed cosine values are similarity measurements.
- Equal scores use ascending chunk ID. The worker copies no text from the
  request into a candidate. A private snapshot or encoder makes a private
  receipt. A changed or damaged checkpoint produces an actionable error.
  Cancellation is checked between batches and before returning the receipt, and
  final publication belongs to the shared job service.

## Verification and integration

For each of the three phases, the relevant tests first failed on the missing
implementation. The focused check then passed 12 tests in 5.29 seconds.

```sh
cd server
UV_CACHE_DIR=/private/tmp/modellab-rag-uv uv run --offline --no-sync pytest -n 0 -q tests/test_knowledge_retrieval.py
```

The focused suite uses native arithmetic and real one-update scratch checkpoints
in temporary directories. It also checks identical replacement during scoring,
stale revision before file decoding, private refusal before reading broken
weights, strict input bounds and an actual store round trip. Route wiring,
shared admission, cancellation during publication and the full repository gates
remain part of root integration and independent review.

## Saved two-axis view

Dense searches now save a principal component analysis (PCA) view with the
receipt. It centres the valid, normalised 32-coordinate passage vectors on
their mean and finds the two directions of greatest spread with a singular
value decomposition in float64. The question uses those same directions and
that same mean. Its vector is held out of the fit. Each axis is reported with
its share of the full passage variance. For each axis, the largest absolute
loading takes a positive sign, fixing the orientation for a given basis. Coordinates
are keyed by chunk ID and the original 32-coordinate cosine scores still
determine ranks and the default top passages. The two-axis distances provide
an approximation of the full space.

The fit uses at most 512 passage vectors. With too few valid passages, no
variation or only one varying direction, the saved view gives the reason and
omits coordinates. An invalid question can leave a valid passage map with no
question point. Saved word searches and older dense receipts omit the optional
view, preserving canonical bytes and digests. The measured search duration
now also includes the map calculation.

The eight new cases first failed without the implementation. The combined
focused run passed 27 tests in 13.50 seconds. It checked hand-calculated
coordinates and variance shares, input order independence, degenerate fits,
cancellation, historical decoding and a real saved checkpoint through the
search and reopen endpoints. Full-space ranks and scores agreed with the
native dot product on the stored unit vectors.

```sh
cd server
UV_CACHE_DIR=/private/tmp/modellab-rag-uv uv run --offline --no-sync pytest -n 0 -q tests/test_knowledge_projection.py tests/test_knowledge_retrieval.py tests/test_knowledge_workflow.py
```

## Browser acceptance

The Playwright test trains one real scratch encoder update from the authored
corpus, saves a dense search over separately imported notes and opens the saved
search in Chromium. It compares the SVG transforms, question point, numeric
table, ranks and selected vector to the actual saved receipt. It exercises
successive arrow-key selection, numeric-table selection and reload. It checks
page width at 1,440 and 390 pixels in both themes and attaches four screenshots.
The test requires the runner's disposable data directory and checks that opening
or reloading the receipt causes no browser write or external request.

The Browser plugin was unavailable. The repository's Chromium test passed in
10.8 seconds and its temporary server shut down.

```sh
pnpm --dir e2e exec playwright test knowledge-vectors.spec.ts --trace off
```
