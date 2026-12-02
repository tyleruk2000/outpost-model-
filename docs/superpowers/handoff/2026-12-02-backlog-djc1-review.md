# Review of the Knowledge model-input provenance table

Independent review of the Context panel, its focused tests and the disposable Knowledge browser path.

- The boundary math uses UTF-8 byte overlap with recorded input pieces. A token that crosses a segment boundary can contribute to both segment rows. Tokens located after the first effective window count towards the prompt but stay out of that window’s per-segment count. The whole-input totals remain distinct from the per-row counts.
- Unknown first-window evidence stays unknown. The reviewed input depends on the current saved search, chosen passages, model and settings. Changing those controls invalidates the preview. This panel reads the existing receipt and adds no automatic model request.
- Initial review found two copy issues. The explanation described zero previous conversation as unavailable, and described a tail retained after cutting a passage as a cut after the start. The revision uses explicit no-earlier-conversation wording and explains which part survives.
- Initial review found the wide table hard to scan at phone width. The revision wraps text in a keyboard-scrollable table with a scoped 42 rem minimum and repeats the chosen segment’s counts beside its explanation and text. The expanded reading path remains available to keyboard users.

The revised source and focused test assertions resolve the findings. The latest Knowledge browser run belongs to the integration owner, who is recording the actual fixture and screenshots separately.
