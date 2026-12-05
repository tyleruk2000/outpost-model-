### Model tag (Ollama tag, model:tag)

The name Ollama gives one version of a model, written `model:tag`, such as
`qwen3:0.6b`. Ollama's API documentation says: "Model names follow a `model:tag`
format, where `model` can have an optional namespace such as `example/model`", and
"The tag is optional and, if not provided, will default to `latest`." The recorder
requires the tag. Source: Ollama API documentation
(https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md); the lab's side is
`server/modellab/recorder/worker.py`.
