# Outpost MCP dataset implementation plan

> **For agentic workers:** Use subagent-driven-development and focused TDD.

**Goal:** Import explicitly previewed Outpost passages into real local datasets.

**Architecture:** Fixed server MCP client; durable upload receipts; a new local
receipt source integrated with the existing dataset pipeline; address/search/read
controls within Outpost library.

**Tech stack:** Existing Python/FastAPI, React/TypeScript and local test fixtures.

**Spec:** `docs/superpowers/specs/2026-11-30-outpost-mcp-datasets-design.md` and its
adopted `dataset-investigation.md`.

## Global constraints

- No Outpost changes, chat/inference or Internet calls; user actions alone contact
  the specified local Outpost. No changes to public URL fetch policy.
- Fixed three operations, strict address/protocol/body bounds from the spec.
- Preserve exact preview bytes and trusted source provenance through dataset build,
  cleaning, split, export and reimport; no claim of whole documents or whole library.
- Existing private-data confirmation, reservation, reset and file safety apply.
- Plain British text, both themes, keyboard and 390 px without page overflow.
- Root owns Beads, commits, independent review and full gates; no worker subagents.

## Review focus

- Changed endpoint or query while a request finishes: discard stale UI results.
- Redirects, proxies, trickling/oversize responses: no unexpected connection or hang.
- Hostile/malformed tool text: inert rendering and no invented passage IDs.
- Receipt tampering, ordinary uploads and concurrent deletion: no false provenance.
- Outpost goes offline after preview: actual dataset build still uses exact bytes.

## Task 1: Complete the fixed MCP passage import

Use the ownership table in `dataset-investigation.md`. Route registration stays
inside datasets/routes.py; n-gram work owns app.py/reset_data.py. Coordinate narrow
additional ownership before edits. Code-context work owns shared teaching panels
and code rendering, so dataset-specific form and origin presentation stay separate.

- [ ] Add failing normal-route tests against a synthetic local Outpost-shaped
  server for connect/search/read, exact headers, IDs and metadata.
- [ ] Implement fixed transport and parsers in new `outpost_mcp*.py` modules with
  deadlines, cancellation, rate/concurrency and streamed-byte enforcement.
- [ ] Add tampering, interrupted publication, reservation/expiry/delete/reset and
  offline dataset build tests, then implement durable receipts and source integration.
- [ ] Test and implement URL-first connection/search/read/add UI, privacy default,
  source provenance and stale response cancellation. No network on mount or typing.
- [ ] Document the actual flow and limits in data-pipeline.md and register new
  teaching terms. Check source export/reimport and source counts in the UI.
- [ ] Run focused server/web suites and typecheck; report exact commands, results,
  interfaces, changed files and remaining concerns; freeze for independent review.
- [ ] Root arranges browser checks, full gates, explicit-path commit and deployment.
