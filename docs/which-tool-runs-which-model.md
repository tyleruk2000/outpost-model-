# Which tool runs which model

A trained model is a file of numbers. On its own it does nothing: a program has to read
the file, build the model's layers and do the arithmetic. That program is the
**runtime**. Which runtime can run a model depends on two things: the **file format**
(how the numbers are laid out on disk) and the **architecture** (which layers to build
and in what order). A runtime that reads the format but does not know the architecture
cannot run the model.

This guide lists the formats you meet in the lab and on the Hugging Face Hub, the
programs that run them, and what goes in and comes out. Each claim comes from the
tool's own documentation, opened on 6 December 2026 and linked, or from the lab's code.

```mermaid
flowchart LR
  gpt[Lab GPT checkpoint .pt] --> labcode[The lab's PyTorch code] --> ids1[Token IDs in, next-token scores out]
  st[Safetensors + config + tokeniser] --> hf[transformers on PyTorch] --> any[Depends on the model: text, scores, masks]
  gguf[GGUF file] --> llama[llama.cpp, Ollama] --> text[Text in, text out]
  onnx[ONNX graph] --> ort[ONNX Runtime] --> vec[Here: text in, one vector per token out]
  adapter[Adapter file] --> base[Loaded on top of its base model]
```

Read each row left to right: the file, the program that runs it, and what it takes and
gives back.

## The matrix

| File | Runs in | Takes | Gives | In the lab |
| --- | --- | --- | --- | --- |
| The lab's GPT checkpoint (`step_N.pt`, written with `torch.save`) | The lab's own PyTorch code | Token IDs from the run's tokeniser | One score per vocabulary entry for the next token | Every run; `server/modellab/model/gpt.py` builds the layers, `training/loop.py` writes the file |
| Safetensors weights, plus a config file and a tokeniser or processor | Hugging Face transformers on PyTorch, for an architecture it knows | Whatever the model's processor makes: token IDs for text, pixel arrays for images | Whatever the model's head gives: next-token scores, a class, masks | The standard-tools examples, with transformers 4.57.6 and PEFT 0.18.1 pinned in `examples/standard_tools/pyproject.toml`; the GPT-2 product reads FP32 safetensors |
| The model tree's safetensors files | Read back by `model_tree/files.py read` | | | Written by hand in `server/modellab/model_tree/files.py`; no runtime in the lab loads them as a model yet |
| GGUF | llama.cpp; Ollama | Text (and, for vision models, images) | Text | The lab reads the settings at the start of the GGUF files Ollama runs, to count tokens as the model does (`server/modellab/outpost_chat/tokeniser.py`); an experiment ran converted lab GPTs in llama.cpp ([export experiment](export-for-ollama.md)) |
| ONNX | ONNX Runtime | Here: token IDs, an attention mask and token type IDs | Here: one vector per input position | The MiniLM example exports to ONNX and checks it in ONNX Runtime 1.31.1 (`examples/embeddings/minilm/export.py`) |
| An adapter (LoRA) | The same runtime as its base, with the base loaded first | As the base | As the base, changed by the adapter | The model tree's `adapter.safetensors`; the standard-tools example's `adapter_model.safetensors` from PEFT |

## Each format

### Safetensors

A file of named tensors. The format's README describes the whole layout: 8 bytes giving
the header's length, a JSON header with each tensor's "dtype", "shape" and
"data_offsets", then the bytes
([safetensors README](https://github.com/huggingface/safetensors), read 6 December
2026). It holds numbers only: to run them, a program also needs the architecture (a
`config.json` on the Hub) and the tokeniser or processor. The lab's model tree writes
its files in this format by hand ([the model tree](concepts/model-tree.md#the-files)).

### GGUF

One file that holds the weights and the settings a runtime needs to read them,
including, in the Qwen3 files Ollama runs, the whole tokeniser (see the glossary's
GGUF entry). Ollama imports a GGUF model with a `Modelfile` line `FROM
/path/to/file.gguf`, and "does not quantize GGUF models during import": it says to
quantise first "with a GGUF tool such as llama.cpp's llama-quantize"
([Ollama, importing a model](https://docs.ollama.com/import), read 6 December 2026).
llama.cpp's `llama-quantize` "takes a GGUF input model file" and converts it to a
quantised type such as Q8_0 or Q4_K_M
([llama.cpp, tools/quantize/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md),
read 6 December 2026).

### ONNX

A graph of standard operations with the weights inside. "ONNX Runtime is a
cross-platform machine-learning model accelerator" that "can be used with models from
PyTorch, Tensorflow/Keras, TFLite, scikit-learn, and other frameworks"
([ONNX Runtime documentation](https://onnxruntime.ai/docs/), read 6 December 2026). The
lab's MiniLM example exports the encoder from PyTorch and also makes an 8-bit copy with
ONNX Runtime's `quantize_dynamic` (`examples/embeddings/minilm/export.py`).

### Adapters

An adapter is a small file of extra numbers for some layers of one particular base
model. It cannot run alone: the runtime loads the base, then the adapter on top, and
the base must be exactly the one it was trained on. Or the adapter is merged into the
base to make one ordinary model ([the model tree](concepts/model-tree.md#merge)).

## Why a language model in GGUF runs in Ollama and SAM does not

Ollama's documented interfaces take text, and for vision models images, and give text
back: its vision page says such models "accept images alongside text so the model can
describe, classify, and answer questions about what it sees", and its examples print the
reply's text ([Ollama, vision](https://docs.ollama.com/capabilities/vision), read
6 December 2026). Ollama's import page describes importing a GGUF file or a folder of Safetensors
weights with a `Modelfile`; it does not list which architectures it can build
([Ollama, importing a model](https://docs.ollama.com/import), read 6 December 2026).

SAM 3 is a different kind of model. Its model card lists its task as mask generation:
"promptable concept segmentation" on images and videos with text or visual prompts. Its
answer is a set of masks, the pixels that belong to each thing found, not text. The card
names two ways to run it: transformers (`Sam3Model` and `Sam3Processor`) and Meta's own
`sam3` package. It says the model has 0.9B parameters stored as F32, that access is
gated ("You need to agree to share your Hugging Face information to access this
model"), and mentions neither GGUF nor Ollama
([facebook/sam3 on the Hub](https://huggingface.co/facebook/sam3), read 6 December
2026). None of the Ollama pages read for this guide describes a mask output. So the
route for SAM 3 is transformers or the `sam3` package on PyTorch, not Ollama.

Not every model outside GGUF runs in transformers either: the lab's GPT runs only in the
lab's own code, and the MiniLM export runs in ONNX Runtime.

## Where the lab is small

The lab's GPT is tens of thousands to a few million numbers, runs on one machine and is
read only by the lab. Published models are millions to billions of numbers, shared on
the Hub with a config, a tokeniser and a licence, and run by whichever runtime knows
their architecture. The lab now runs one published model, CLIPSeg
(`CIDAS/clipseg-rd64-refined`), with transformers 4.57.6 on the CPU, in
[use a model from the Hub](use-a-model-from-the-hub.md): it takes a picture and a phrase
as SAM 3's text example does, and that lesson explains SAM 3's code beside it. SAM 3
itself still does not run here: it needs transformers 5.0.0 or later and a Hub token for
gated access, which the lab does not handle; that is a separate piece of work, not built.

## See it

- [The model tree](concepts/model-tree.md) and its screen, **Model tree**.
- [Export experiment](export-for-ollama.md), [standard tools](standard-tools.md),
  [pretrained encoders](pretrained-encoders.md).
- [Use a model from the Hub](use-a-model-from-the-hub.md) and its screen, **Use a model
  from the Hub**: CLIPSeg run with transformers, and SAM 3's code explained.
