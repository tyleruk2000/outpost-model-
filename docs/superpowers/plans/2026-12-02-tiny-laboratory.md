# Tiny model laboratory implementation plan

Build the approved second increment on the existing GPT training worker. Every published update uses the native batch draw, forward, backward, AdamW and full checkpoint writer. The source and destination saves and the evidence file are bound by SHA-256 digests.

1. Exercise the ordinary worker on temporary data. Prove that initialisation performs zero forwards, a requested single update performs exactly one AdamW step, and its complete arrays match the reopened checkpoints. Exercise continuation, final step, duplicate IDs, stale revisions, partial publication and budget refusal.
2. Add a server-owned typed operation and a versioned journal. Admit a fixed recipe or a matching ready pair within the vocabulary limit. Reserve bounded space before launch. Check the pending intent in the worker; stop at the exact requested boundary, save every step and never advance a lesson through the unbounded Continue route.
3. Capture inputs, full activations, prediction, gradients and optimiser arrays from that same live model. Publish immutable per-step receipts. Reconcile a saved result when its trace is missing. Leave unverifiable state blocked.
4. Expose authenticated local run/evidence routes with private-data confirmation. Provide a durable run chooser, editable horizon at creation, exact controls, replay with paginated arrays, and a numerical comparison of predictions and weights.
5. Verify the focused server and component tests, type checking and a temporary-data browser journey. Record measured numerical evidence, limits and review status in the handoff. Integration and complete gates belong to the batch coordinator.
