# Saved-state read contract — independent scoped review

Accepted the additive root DTO/generation/hash change. SavedReadRequest permits only exact lineage revision and strict explicit private acknowledgement; SavedState binds step0..40 to publication-receipt revision; SavedStateInfo requires matching-shaped run/lineage/privacy metadata and <=41 states exactly consecutive from0 (empty is valid before step0). No paths, optional imports, model work or generic hash inference added. Revision meaning is documented distinctly from file SHA256.

Independently ran test_gpt2_contracts.py:60passed in0.16s, including malformed/coercive/extra fields, bounds, gaps and duplicates. Independently compared generated TypeScript byte-for-byte with render_typescript() and checked contract source bytes against current source-lock entry. No confirmed finding in this narrow change.

Route/service authority, all-committed-byte verification, current privacy, no-store and actual saved-read browser integration remain parent implementation checks; this DTO review does not claim them implemented. No root edits or model jobs.
