# Integrated UI and Outpost check

The final candidate combines reviewed application-context diagrams, collapsible coloured source, section colours, the MCP dataset importer and the reviewed n-gram service. It excludes the later n-gram evaluation work.

- Full server gate: 2,347 passed, 5 skipped, 150.84 seconds. `/private/tmp/modellab-handoff-gates-ma_n2zht`.
- Full web gate: 1,037 passed; typecheck and build passed. `/private/tmp/modellab-handoff-gates-5k3bukv0`.
- Existing real browser suite: 19 passed in 52.7 seconds. `/private/tmp/modellab-model-assets-browser-sbztlj5i`.
- Additional real browser flow: 1440 and 390 px, explicit light/dark and Auto under each system preference. Exact source selection/copy; Enter/Space disclosure; repeated arrow navigation with delayed block source and retained summary focus; no page overflow or runtime errors. `/private/tmp/modellab-ui-mcp-browser-Oopn4J`.
- MCP: actual read-only connection to the owner's server confirmed the required library tools. A synthetic loopback Outpost response then exercised Connect → Search → Read → Add → Make. The full returned text stayed inert and its SHA-256 matched the saved source. Adding marked the dataset private. Making it succeeded with Outpost unavailable and sent no further MCP call. No private live passage was read or imported.
- The final dataset CSS follow-up was rebuilt and checked at 390/1440 in both themes. Names have a readable minimum width, the Private badge stays on one line and the source column wraps normally. The test rows are at most 48.5 px tall on the phone, with no page overflow. The table itself scrolls by keyboard. `/private/tmp/modellab-final-table-OYdevz`. Root inspected the narrow screenshot and approved the nine-line dataset-scoped CSS change.

Browser plugin not available; the installed Playwright/Chromium and repository tests were used. Private test apps exited cleanly. Owner data and the existing owner preview were not used by these tests. Safari, Firefox and physical touch gestures were not tested.
