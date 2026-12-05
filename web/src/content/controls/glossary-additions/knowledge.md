### Retrieval top-k (top passages, `top_k`)

The number of highest-ranked passages a search keeps as its selection. In the
knowledge-base lab it is the **Top passages** field (1 to 10), sent as `top_k`
in the search request; every passage is still scored and ranked, and only the
first `top_k` ranked passages are selected. It is a different setting from
sampling [top-k](#top-k), which limits the candidate tokens when generating.
Source: this repository, `server/modellab/knowledge/retrieval.py`
(`search_snapshot`) and `server/modellab/knowledge/retrieval_types.py` (`SearchInput`).

### Truncation (context truncation)

Cutting an input that is longer than a model's context window so that it fits.
The lab GPT keeps the last `block_size` tokens of a longer input, so the start
is dropped (`server/modellab/model/sampling.py`, `generate`). The knowledge-base
lab's **Keep input through output** policy avoids this by leaving out passages
that would not fit. For Ollama, the lab sends the request option `truncate`
set to false for the model and Ollama version it has checked
(`server/modellab/knowledge/ollama.py`, `_chat_payload`), so an input that is
too long is refused rather than cut.
