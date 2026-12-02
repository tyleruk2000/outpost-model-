# Independent comparison review

Reviewed exact 26-path r2 patch SHA-256
`76a813a3efee1a1c0792b2ba0924a70ea4e72c0e232df5b59d265f400c47dddd`.
Verified every before/result digest and strict application to current main.

Read the native scorer, shared scorer extraction, route/admission dispatch,
source/consent handling, client response checks, same-vocabulary/retained-position
alignment, independent tensor panels, initial-save links and metric-population
conditions. No remaining blocking correctness finding in this scope.

The matched scorer verifies both exact saves, private consent, real held-back
text/ID digests and frozen vocabulary before forwarding either model. It uses
bounded CPU evaluations and sequential model lifetimes. It does not substitute
sampled training-loss series for a matched evaluation or align independently
learned feature coordinates just because their shapes agree.

Requested and verified plain-English target withholding and lower-loss meaning,
a real selected probability-to-loss calculation with rounded display disclosure,
bounded-prefix wording, and underflow handling. The final r2 also distinguishes
two retrieval encoders from a mixed decoder/encoder comparison and discards old
verified cards permanently when consent/selection changes.

Independent native scorer and teaching documentation: **26 passed, 9.39 s**.
Independent actual Chromium: **1 passed, 13.0 s** (test body 8.0 s), including
real initial/trained differences, matched validation against a separate native
oracle, unlike vocabulary/width, scratch encoder handoff, saved-byte preservation,
keyboard and 390-pixel light/dark layouts. An initial reviewer browser invocation
omitted PYTHONPATH and served the shared editable baseline; the missing new link
correctly failed that invocation. Rerun explicitly bound the isolated candidate
source; no product correction was needed for that environment error.

Logs: `/private/tmp/modellab-comparison-root-review.log` and
`/private/tmp/modellab-comparison-root-browser-final.log`. The full integrated
release gates remain pending; this review does not claim human comprehension.
