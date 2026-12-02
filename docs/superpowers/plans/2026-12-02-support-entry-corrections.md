# Support entry corrections

Continue the approved learning-first design and the recorded F9/F11 findings in
`../handoff/2026-12-02-backlog-sf81-audit.md`. This is a bounded part of the
existing teaching work, not completion of its all-page parent tickets.

1. Downloads must show the current loading/refusal state before the general
   teaching card. Reuse LearningGuide directly in DownloadsOverview; keep the
   independent task board usable. Add a regression that fails for the old DOM
   order, then verify actual keyboard recovery and first-viewport visibility.
2. Make the downloads first action conditional in plain language: a transfer can
   be opened only when one exists. Otherwise return to Datasets to choose a
   source. No extra request or automatic download.
3. Explain coding cleanup as waiting for the previous Python process to stop;
   retain the editable file and deliberate Check runner action. Describe all
   three existing Settings jobs in its subtitle. These are wording corrections,
   with no change to execution, access or deletion boundaries.
4. Run affected component tests and the existing real beginner-state browser
   scenario at 390 px. Review the change independently, then include it in the
   next complete web/typecheck/build gate. Preserve measured versus controlled
   browser evidence and do not claim human comprehension from automation.
