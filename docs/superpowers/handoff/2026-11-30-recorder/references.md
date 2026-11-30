# Preparation references

Checked 30 November 2026. These references explain the mechanism; actual runtime
checks must still prove the shipped setup follows it.

- Docker none driver: https://docs.docker.com/engine/network/drivers/none/ — only
  loopback is created, no ordinary external interface.
- Docker container network sharing: https://docs.docker.com/engine/network/ —
  container:<ID> shares that container's networking stack. A relay can therefore
  expose a loopback listener to Outpost without publishing a host port.
- Ollama local-only option: https://github.com/ollama/ollama/blob/main/docs/faq.mdx
  — OLLAMA_NO_CLOUD=1 disables cloud features. Network isolation remains required;
  this environment flag alone is not our offline proof.

Source baseline captured at /private/tmp/modellab-recorder-baseline-3by7swmf/.
Sibling checkout's existing staged .beads/issues.jsonl is preserved.
Local Docker inventory before work had no containers; existing image tags are
not cleanup targets. There were no default local Ollama model weights.

## Candidate for later explicit model preparation

Checked official sources on 30 November 2026, without downloading assets:
[Ollama qwen3:0.6b](https://ollama.com/library/qwen3:0.6b) lists a 523 MB
Q4_K_M model (tag digest shown as 7df6b6e09427), Apache 2.0, and tool/thinking
capabilities. This is a small candidate for a CPU acceptance exercise, not an
answer-quality recommendation. The actual installed manifest and model identity
must still be recorded if the owner selects it. [Ollama Docker documentation](https://docs.ollama.com/docker) documents CPU operation with the official image.
The recorder deliberately uses its own isolated topology, not the host-published
example in that page. Runtime image size and concrete image digest are not yet
verified. No pull or model download has been authorised by this source check.
