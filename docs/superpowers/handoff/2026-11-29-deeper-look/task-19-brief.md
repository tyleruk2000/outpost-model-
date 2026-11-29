### Task 19: Explore — Surprise and Neurons

**Files:** Create `web/src/features/explore/{Surprise,Neurons}.tsx`; explain topics `surprise`, `neurons`; tests.

**Behaviour:** Surprise: a text box (default: a passage of the run's validation text if the dataset is available, else the prompt), the text drawn as tokens shaded by loss on the heat scale with a legend in nats and as probability, the mean ("this is the loss"), a selected token's probability, rank and what was expected, notes on windows and truncation, and a second-checkpoint picker that switches the shading to the difference on the diverging scale. Neurons: status and a "Build the index" button with progress from `neurons.progress`; a layer picker and a neuron picker ordered by "most active at the chosen token"; for a neuron its firing rate, its top passages with the activation drawn across each, and the tokens it raises and lowers; the honest note that most neurons here have no tidy meaning.

- [ ] **Step 1: Failing tests:** submitting text posts it and shades tokens by loss; the first token is drawn as "nothing to predict from"; choosing a second checkpoint requests with `step2` and uses the diverging scale; `text_too_long` shows the limit; Neurons shows the build button when `none`, progress when building, the picker when ready; choosing a neuron requests it; panels absent without the abilities; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

