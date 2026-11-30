# Phase 4A corpus documentation correction review

All three original findings and both requested clarity points are addressed.

- `docs/architecture.md:181–188` now explains that reset deletes its lab-owned
  collections and does not follow import paths. Originals physically stored in
  such a collection remain within the deletion scope.
- `docs/embedding-lab.md:90–98,199–215` ties passage identity to source identity,
  retained byte ranges and text digest, and distinguishes the new corpus version
  from a passage that retains its ID.
- `docs/embedding-lab.md:188–192` gives the actual same-family grade-2/3
  positive and eligible other-family grade-0 negative rule, including the
  weak-heading exclusion and the overlap check.
- `docs/embedding-lab.md:159–162,223–227` defines the passage inventory for one
  question and explains confirmation before a private export.

The Guides API list adds exactly the six registered corpus GET paths shown in
`server/modellab/embeddings/routes.py:114–115,158–194`. The slash alias is
excluded from the schema and the list contains no POST methods. Read the
implementer's targeted server log with two passing tests.

The standalone Guide catalogue check confirmed its only current failure is the
provisional README link to `/embeddings`. The route is part of the in-progress
interface integration. The correction and API list are approved. No corpus
tests were rerun and no product files were edited.
