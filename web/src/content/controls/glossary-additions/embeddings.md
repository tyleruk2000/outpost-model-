### Dynamic quantisation (quantisation, q8, per-channel quantisation)

Storing a model's matrix weights as 8-bit integers with scaling values, while the
inputs are scaled as the model runs. With one scale per output channel each channel
of a matrix has its own scale; with one scale per matrix all its channels share one.
The lab's ONNX export calls `quantize_dynamic` from ONNX Runtime's
`onnxruntime.quantization` module with `weight_type=QuantType.QInt8` and its
`per_channel` argument (`examples/embeddings/minilm/export.py`). See
[the exported encoder check](embedding-training.md#check-the-exported-encoder-in-the-worker).

### Top-k results (`top_k`)

How many of the highest-ranked passages a search returns for one question. Every
candidate is still scored; `k` only limits how many rows come back. In the lab's
saved-rank comparison it is the `top_k` field of the evaluation request
(`server/modellab/embeddings/scratch_inspect.py`). Sampling's [top-k](#top-k) is a
different setting with the same letter.

### Token position

The place of a token in one input sequence, counted from 0. In MiniLM's trace,
position 0 is the `[CLS]` marker and the word pieces start at 1, within a stretch of
up to 256 positions (`server/modellab/embeddings/minilm_routes.py` `TracePosition`).
