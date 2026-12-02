# Learning-first model workspace implementation plan

Implement the [approved design](../specs/2026-12-02-learning-first-design.md) with React, TypeScript and the native saved evidence readers. The first question uses a real training example. Learn, Explore and Inspect change how an authorised recording is read. The existing Tiny, Follow and microscope readers retain ownership of all data access.

## Global constraints and review focus

- No request, execution or new training from a mode switch or operation playback. Test counts at the normal screen entry point.
- Hold private text and IDs only in the existing authorised visit. Expiry, changed identity and revocation retire the selection, any pins and its evidence.
- Treat each repeated piece as a separate occurrence. Preserve line breaks and spaces. Render incomplete byte pieces separately from a verified continuous decode.
- Historical weights, a training capture, an isolated update and a prompt observation have different capabilities. Show missing operands explicitly. Do not manufacture a historical activation.
- Use pre-update parameters for calculations on a training forward pass. Bound all table indexes to the recorded shape. Compare derived arithmetic to its native captured result.
- Preserve expert links, keyboard controls, existing design tokens, mobile width and UK English. Do not deploy or change the live data.

## Tasks and verification

1. **A shared example and reading controls** in `web/src/features/learning/`. Write tests for repeated IDs, final targets, whitespace, partial pieces, guesses, reveal and keyboard selection. Build the example from the actual inputs, targets and piece metadata supplied by each reader. Use a common three-button mode picker. Keep navigation beside the source identity.
2. **Follow** in `web/src/features/follow/{FollowScreen,StageEvidence,session,ArithmeticReadout}.*`. Test mode round-trip preserves occurrence and deadline, sends no requests and keeps pinned values attached to their original coordinate. Start at a verified window, show the next-piece exercise, and retain deliberate read/capture/generate controls. Tie the active operation, schema and exact operands to one lesson. Playback only advances the reading cursor.
3. **Tiny** in `web/src/features/tiny/{TinyEvidence,TinyOperations,TinyTeaching,TinyRelationships,TinyVisualsTensor}.*`. Begin in Learn on captured examples. Explore follows the configured map, Inspect exposes exact arrays. Preserve the chosen parameter, token and feature across modes. Bind independent operations to actual saved tensors. Reuse the existing completed Q/K/V products, mask, value sum, MLP products and AdamW readouts. Test residual addition, normalisation and output projection against recorded values, including absent evidence.
4. **General microscope** in `web/src/features/microscope/{MicroscopeScreen,ProcessDiagram}.*`. Preserve exact expert deep links and existing revision checks. For the stage workspace add local reading controls on the same verified manifest. Provide links to the explicit prompt, training-input, tensor and evolution readers. Verify a mode change performs no new read.
5. **Guide and handoff**. Update the corresponding learner guide and log exact verification in `docs/superpowers/handoff/2026-12-02-learning-first-workspace-progress.md`. Run focused web tests and typecheck. Coordinate full repository gates and independent review with the integrating agent. A live learner must supply the final comprehension evidence.

## Self-review

The source adapter consumes the established TargetRow and Tiny Trace representations. Both support IDs and shifted targets. Byte-piece alignment needs a provenance check separate from the display strings. The stage workspace can only describe a checkpoint until an explicit calculation supplies temporary values. The application-wide rollout and independent Coding laboratory are separately owned. Record any remaining course or instrumentation requirements against their design sections in the handoff.
