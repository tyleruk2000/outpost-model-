# Task 2 palette follow-up review

**Unknown paths can announce the wrong section — addressed.** `web/src/app/nav.ts:15`
through `:40` use React Router to match complete paths. The standalone recorder
path and the one-segment experiment detail pattern match the actual app routes.
The invalid descendants from the original review leave the main navigation
unselected and use the utility accent. `web/src/app/Layout.test.tsx:177` exercises
the real Not found page for five invalid addresses and checks both behaviours.

Valid detail, source and timeline routes retain their section accents. The wildcard
patterns correspond to existing Train, Explore and Chat handling. I found no new
issue in the two-file fix. Task 1 integration fix 2 remains approved.

I ran `pnpm --dir web exec vitest run src/app/Layout.test.tsx -t 'accent'`.
All 11 matching tests passed. `git diff --check -- web/src/app/nav.ts
web/src/app/Layout.test.tsx` completed without whitespace errors.

**Fix round approved.** The original finding is closed.
