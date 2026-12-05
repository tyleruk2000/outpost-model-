### Prompt

The text given to a language model for it to read before it predicts or writes the
next tokens. In the model microscope it is the text in "Text for the model", turned
into token IDs by the run's tokeniser. Source: Hugging Face Transformers
documentation, "Generation strategies"
(https://huggingface.co/docs/transformers/main/en/generation_strategies), which
speaks of padding "before the prompt".

### Multinomial sampling (seeded draw)

Choosing the next token at random in proportion to its probability, so that every
token with a probability above zero can be chosen, as opposed to greedy search,
which always takes the most likely one. The lab's Seeded draw does this with a fixed
seed so the draw can be repeated (`server/modellab/model/sampling.py` `sample`).
Source: Hugging Face Transformers documentation, "Generation strategies"
(https://huggingface.co/docs/transformers/main/en/generation_strategies), section
"Sampling".
