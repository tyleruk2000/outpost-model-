# Coding laboratory implementation plan

> **For agentic workers:** use executing-plans for the implementation and retain an independent review before release.

**Goal:** Edit, execute and debug one complete small language model in the browser.

**Architecture:** A dedicated loopback helper serves the built editor and one authenticated debugger session. The helper transfers source and debugger commands through standard streams to a fresh, isolated Docker container. Python's pdb owns the active frame and stepping.

**Tech stack:** CodeMirror 6, React, CPython pdb, CPU PyTorch and Docker.

**Spec:** [Coding laboratory](../specs/2026-12-02-coding-laboratory-design.md)

## Global constraints

Use the resource, network, origin and privacy limits in the specification. Preserve MIT. Do not publish a general executor on the teaching server. Use the learner's exact edited source.

## Review focus

Check adjacent or invalid breakpoints, stepping over native operations, missing images and syntax errors, stopping while waiting for output, and isolation from other pages or host data.

## Tasks

- [x] Write a real debugger regression in server/tests/test_coding_laboratory.py. Run the worker in a fresh process against an authored file, edit an input, hit a breakpoint, step, inspect a tensor, finish and compare results.
- [x] Implement the educational model and pdb worker in runtime/coding-laboratory. Verify actual predictions, gradients, changed weights and bounded frame previews.
- [x] Implement the dedicated helper in server/modellab/coding_laboratory and the preparation/launch commands in scripts. Test rejection before process launch, fixed container policy, deadline and clean-up. Build the dedicated image and exercise a real isolated run.
- [x] Add a dedicated browser entry and the shared component in web/src/features/coding-laboratory. Verify user-event run/stop/step, keyboard access and correct error/empty labels. Keep the regular LAN entry free of executable operations.
- [x] Check the ordinary route, a breakpoint in the edited fixture, actual values after a step and a clean return. Add the learning guide and record verification evidence and remaining checks in the handoff.
