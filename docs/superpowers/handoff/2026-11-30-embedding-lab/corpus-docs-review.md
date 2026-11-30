# Phase 4A learner documentation review

Reviewed the new corpus guide and the scoped concept, glossary, architecture and
README additions against the verified corpus backend. Deferred provisional UI
labels, links into the planned interface and screenshots to interface acceptance.

## Corrections

- `docs/architecture.md:183–184` implies every imported source folder is
  protected from reset. Reset deletes the contents of its allowlisted lab
  collections. If someone stores an original underneath one of those collections,
  selecting it as an import source does not exempt it. Say reset does not follow
  import paths, and distinguish the lab-owned copies from originals kept outside
  the reset collections. `server/modellab/reset_data.py:27–38,219–224`.
- `docs/embedding-lab.md:90–98,197–207` makes passage identity look like a
  function of text alone in the first diagram and promises a new passage ID
  after any source edit in the second. The exact ID binds the source identity,
  ranges and retained text. Edits outside those ranges can change the corpus ID
  while leaving individual passage IDs unchanged. Show ranges and text feeding
  the ID, and make the changed-passage step conditional on its retained bytes or
  source locations changing. `server/modellab/embeddings/corpus.py:523–529`.
- `docs/embedding-lab.md:186–189` should give the concrete eligibility rule.
  A train question needs at least one grade 2 or 3 passage in its own training
  family and an eligible explicit grade 0 passage from a different training
  family. Weak-heading labels supply a positive signal and cannot supply a
  training negative. Flagged overlap with any known positive can exclude a
  candidate. `server/modellab/embeddings/corpus.py:570–593,641–645`.

In the same sections, define “inventory” as the set of passages checked for a
question. Complete coverage can apply to a selected split. The guide can also
state the existing private export confirmation before explaining that local text,
questions and judgements are included. A direct question-to-snapshot arrow in
the opening diagram would show that a question can be saved with no per-passage
grades, consistent with the later no-answer explanation.

The guide accurately separates token lookup rows, passage vectors and search
evaluation. Its examples match the two BRINE-410 passages, BRINE-401 near
identifier, and explicit CHART-116 no-answer while exact lookup still returns
passages. The source-format treatment, literal .txt behaviour, authored and
weak provenance labels, family split limitation and current lack of trained
ranking are all accurate. No other technical or teaching findings in scope.
