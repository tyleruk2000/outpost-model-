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
