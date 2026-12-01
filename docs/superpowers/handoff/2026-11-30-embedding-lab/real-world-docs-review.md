# Independent review of runnable real-world guides

**Spec verdict: changes required for the optional local-service exercises in `lab-tu7.1`.** The eight standalone Python programmes, exact guide sources and first-project framing satisfy their scoped requirements.

**Quality verdict: approved for the eight standalone examples and the exact allowlist.** The remaining finding covers omitted setup and cleanup instructions for separate optional service exercises.

## Findings

- **Important · Optional service exercises still omit the session lifecycle explicitly requested by the audit and Bead.** `docs/real-world/serving.md:43–66` and `docs/real-world/search.md:139–162` identify the installed local model and contain loopback calls at `127.0.0.1:11434`, but prerequisite prose does not say the local service must already be running or explain how to stop a foreground practice-only session. `docs/real-world/rag.md:165–203` describes a separate offline Outpost with local Ollama, two fictional notes and the optional loopback context request at `127.0.0.1:8080`, but omits an already-installed selected chat model for the Chat portion and how to stop the optional practice instances or clear the fixture. Add concise conditional wording for prepared services, their expected local addresses and the launch-appropriate stop/cleanup. The standalone calculations are runnable without these apps, and the conditional services need no live execution against existing installations.
- **Minor · Browser evidence contains a runner environment warning.** The existing guide runs and temporary probe both pass. Their logs report that `NO_COLOR` is ignored because `FORCE_COLOR` is also set. This is tool output before and around the journeys, rather than a browser page error.

## Verified scope and limits

- Independently checked scoped patch SHA-256 `6b555bee4485da0903c593f41600067745018af971b3333e75f7adeec956c94b`, all seven frozen file hashes, all eight Python fence hashes and the literal Terminal commands against the recorded success receipts. Each recipe has a filename, a local Python 3 interpreter, quoted temporary path, explanatory inputs/outputs and cleanup. Supplied execution receipts cover paths containing spaces and an apostrophe and log exit 0 for all eight. I did not rerun the eight programmes.
- Outputs match their shown calculations. Family split is 1/1/1, smoothed `tool` and `return` are 0.6/0.2 with loss 0.511/1.609, cosine ranks at 1.00/0.80/0.00, rank fusion puts B at 0.1667, the budget leaves 220 with marker 9 unresolved, the host and booking examples yield the documented refusals and one idempotent booking, and both ranking means are 0.75. The prose distinguishes illustrative inputs and scripted proposals from calls to a trained model. `first-project.md:20–27,105–121,139–149` names the runnable file and explicitly places the later Python fragment inside `records`. `docs/real-world/README.md:35` points to its existing heading.
- All seven source additions are exact existing files linked in `examples/README.md:43–51`. `guideAssets.ts:1–13,44–45` admits discrete names. `links.ts:65–95` and `Guides.tsx:85–109` preserve relative source resolution, exact loading and unsupported-source behaviour. Reported browser evidence opens all seven at 390 and 1440, in both themes, and covers 24 article visits with setup copied by keyboard and widths checked. Supplied logs record 21 docs tests, 22 guide tests and a successful build. No owner data or live Outpost calls form part of this review.

## Fix round 1

**Spec verdict: approved for `lab-tu7.1`.**

**Quality verdict: approved.** The local-service finding is addressed. No new breakage found in the three-file prose fix.

- **Optional service lifecycle — addressed.** `docs/real-world/serving.md:43–75` and `search.md:139–168` name the installed model, prepared and running loopback service, Terminal working context, stdout, and launch-appropriate stop action for dedicated sessions. `rag.md:165–179,196–220` names the prepared test Outpost, port, offline local Ollama connection and installed Chat model, differentiates the context-only Terminal response and uses a disposable library. It limits stopping and cleanup to instances and data prepared for practice. The existing service commands and standalone code are unchanged.
- **Browser runner warning — addressed for this rerun.** The four targeted Chromium journeys completed in 33.8 seconds with no colour-variable warning in the recorded log. The probe report covers 28 article visits and 28 exact source views in both themes and widths, plus keyboard copying and no horizontal overflow. The frozen docs log records 21 passing tests. No optional service calls or shutdowns form part of this evidence.
- Independently verified fix patch SHA-256 `f46e089e59c2dfbdde2def1bee1e1b040e3894843b2dd9172f2ff5aa92b0b4a3` and all eight final file hashes. Compared each code fence in the three edited files against the previous freeze byte for byte, and confirmed the other five files match the previous freeze. Did not rerun broad tests or use a live Outpost or Ollama service.
