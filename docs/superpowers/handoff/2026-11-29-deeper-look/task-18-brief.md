### Task 18: Explore — Attribution and switching off

**Files:** Create `web/src/features/explore/{Attribution,SwitchOff,ablation.ts}.tsx`; modify `OddsPanel`, `StepThrough`, Explore state (`off=` in the URL), explain topics `attribution`, `ablation`; tests.

**Behaviour:** Attribution panel (ability `components`): candidate picker (default the top guess; any candidate from the odds list), a signed bar per component grouped by layer (embeddings, each head, each MLP), sorted or in model order, with the sum and the stated approximation. Switch-off control: a layers × heads grid of toggles plus an MLP toggle per layer and a "whole block" toggle, zero or average mode; with anything off, the odds panel shows before and after bars and the change in the candidate's probability, a banner says the model is damaged and lists what is off, and step-through generates from the damaged model. State lives in the URL (`off=h0.1,m2&mode=mean`). `ablation.ts`: `parseOff`, `formatOff`, `toggle`, pure.

- [ ] **Step 1: Failing tests:** `parseOff`/`formatOff` round-trip; toggling a head adds it to the URL and the odds request carries the ablation; the odds panel shows baseline against damaged; the banner lists components; step-through's generate request carries the ablation; clicking a bar in Attribution toggles that component; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

