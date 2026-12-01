# Saved tokenisers and measured frequencies — lab-g3c.8

Owner requirement 2; continue the current teaching batch after the higher-priority
input and captured-step slices. Read plan task 8 and the real tokeniser source.
This adds comparison and actual occurrence counts to the existing visual
construction lesson. It does not replace that lesson or fit new tokenisers on
page load. Larger embedding/RAG integrations stay parked.

## Existing reusable evidence

- `server/modellab/tokenisers/routes.py`: vocabulary, merges and encode routes
  optionally return the actual saved tokeniser revision. `read_ready_tokeniser`
  supplies immutable fitted rules for one read. The present two separate encode
  calls do not by themselves establish a rechecked paired observation.
- `web/src/features/tokenisers/EncodeBox.tsx`, `TokeniserOrigin`, `VocabTable.tsx`,
  `VocabularyOverview.tsx` and `MergeReplay.tsx`: coloured IDs, saved construction,
  byte/code-point detail, search and filtering. Existing vocabulary-length charts
  count entries; merge counts describe a fitting step. Neither is a count of
  occurrences in a selected training stream.
- Task 6's reviewed inputs-only observation and protected token reader are the
  preferred source for a saved run's actual ID stream and frozen tokeniser.
  `datasets/encoded.py` has background encoding lifecycle, while `tasks.py` is a
  read-only board of existing task registers. Listing tasks must not start work.

## Compare identical submitted text

Let the learner select two existing fitted tokenisers, enter one exact string,
and explicitly compare. Display the same input bytes on both sides, coloured
pieces, IDs, unknown positions, exact decoded text and counts of Unicode code
points, UTF-8 bytes and tokens. Explain ratios with their numerator/denominator;
empty input has no invented efficiency score. A smaller number of tokens is not
proof that a model is more accurate. IDs from different vocabularies are labels,
not comparable meanings. Show that a new spelling can change the cuts without
changing either saved vocabulary.

Pin both fitted files before returning a paired result and recheck both before
publication. A changed or missing tokeniser must not leave one new result beside
one old result under the same comparison heading. Clear stale output on text,
selection, consent or source changes. If a side cannot encode a character, show
the actual unknown ID and decoded loss of information; do not substitute a
Unicode character that the actual tokeniser could not recover. Partial UTF-8
BPE pieces keep their byte representation. Define request, vocabulary, output and
work caps before computation; reuse current bounds where suitable.

The complete vocabulary remains searchable/paginated, with a selected ID linked
to its actual construction/origin evidence. Do not claim the current dataset is
the original fitting text when that identity was never recorded; lab-jz6 tracks
that older provenance gap separately.

## Count actual occurrences

Start counting only after an explicit action naming a saved run/input source,
split and exact or sampled scope. Use actual verified stored IDs with the frozen
vocabulary. Do not recreate a missing stream implicitly, decode and re-encode
small excerpts, or use merge counts as occurrences. If another supported mode
counts current text, it must be a separately named operation with its own
identity and encoding boundary policy.

Use a cancellable background job outside the training loop. Reuse task 6's
verified stream/lease/digest guarantees; do not give each visual its own weaker
file reader. Count in bounded chunks, validate IDs and stop/deadline checks,
and retain a small count vector of vocabulary size. A cache key includes exact
source identity, split ID digest, frozen tokeniser revision and count scope.
Recheck permission and identity on cache reads as well as first computation.
Cancel/evict/reset/shutdown releases buffers and source leases. Do not retain
corpus text in job metadata, URLs or logs. Named storage disappearing, missing
source evidence, malformed shards and changed privacy produce actionable states.

If a bounded sample is offered, document its deterministic selection before
counting and show observed positions versus whole-stream size. Sample absence
means not observed in that sample, not absent from the dataset. An exact result
must satisfy sum(counts) = actual stream token count. Frequency is count divided
by that same denominator. Show zero-count vocabulary entries honestly; a token
can exist in a vocabulary without occurring in the selected split.

Show most/least common pieces as bars, an inspectable distribution and a complete
searchable count table. Clicking a bar selects that same vocabulary ID. Do not
use token length or token ID ordering as a frequency measurement. Explain why
training and validation distributions may differ without calling that difference
proof of leakage or model quality. Keep the main visual readable, with full
numeric scope and reproducible commands in disclosures.

## Acceptance and completion

Use authored Character and BPE tokenisers on the same bytes, including whitespace,
accented text, an emoji, unseen Character input, a merge crossing a selected
excerpt boundary and empty input. Independently compute expected IDs/decoding
using the actual saved rules. Include replacement of either side during pairing.

Independently count real saved shards and compare every vocabulary count, sum,
frequency and selected bars. Test zero counts, unknown IDs, invalid IDs, private
refusal before read, large bounded fixtures, cancellation, cache identity/revision
changes, two concurrent requests, named/offline input and reset/shutdown cleanup.
Do not claim asynchronous work is harmless to training without measuring its
scope and resource use on the supported fixture.

Browser a real authored private fixture, inspect exact paired pieces/counts and
keyboard table/chart selection, both themes at 1440 and 390 pixels. No page-level
horizontal overflow. Provide a runnable terminal procedure naming environment,
application, files, command and actual outputs; verify it verbatim. New terms go
in the glossary. Independent review, source/hash report, appropriate full gates,
README actual figures and Bead status are required before closing the ticket.
