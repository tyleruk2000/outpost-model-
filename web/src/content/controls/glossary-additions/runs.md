### Prompt

The text a language model is given to read before it predicts or writes what comes
next. In this lab a prompt is cut to the model's context length, keeping its last
tokens (`server/modellab/inspect/service.py` `resolve_prompt`). Source: Hugging Face
Transformers documentation, "Text generation"
(https://huggingface.co/docs/transformers/llm_tutorial): "A LLM is trained to generate
the next word (token) given some initial text (prompt)".
