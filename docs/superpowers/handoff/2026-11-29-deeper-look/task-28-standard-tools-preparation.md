# Standard-tool guides: source preparation

This is preparation for Task 28, not a claim that external training workflows have
been implemented or verified. Owner priorities are recorded in lab-hny.28.6–.8.
The guides must include runnable, tested examples and explain how the lab's own
calculations correspond to those tools. Merely linking to a tutorial is insufficient.

Primary documentation checked on 29 November 2026:

| Workflow | Primary reference | Verification to do when writing examples |
| --- | --- | --- |
| Train and inspect a tokeniser | [Hugging Face Tokenizers quicktour](https://huggingface.co/docs/tokenizers/en/quicktour) | Pin a working stable version and test training, saved vocabulary, actual pieces/IDs and decode. The current unversioned page has an rc0 capability warning: do not copy an unsupported example blindly. |
| Train/fine-tune a causal language model | [Transformers training](https://huggingface.co/docs/transformers/main/training) | The page distinguishes main/source installs from stable 5.24.1. Use matching pinned docs and packages, local test assets, correct label shifting and held-out evaluation. |
| Low-rank fine-tuning | [PEFT LoRA reference](https://huggingface.co/docs/peft/package_reference/lora) | Test which parameters change, saving/loading the adapter and its required base model/tokeniser. Do not imply an adapter alone is a complete model or promise a quantised backend works on this Mac. |
| Train/evaluate embedding models | [Sentence Transformers training](https://www.sbert.net/docs/sentence_transformer/training_overview.html) | Distinguish query/document relevance from text generation. Validate an evaluator suited to the actual retrieval task, not training loss alone. |

Keep pretrained weights and their matching tokeniser together. Training a fresh
vocabulary belongs to a from-scratch workflow unless the guide explicitly explains
and verifies an embedding-table adaptation. A GGUF file, an architecture name,
a learned checkpoint and a serving runtime are different parts of the system.

For each guide include purpose, prerequisites, input files, where outputs go,
commands that actually run, an observable result, a controlled experiment, how to
interpret it, and the limits of the verification. Use real local small-model smoke
tests without implying they prove performance at large scale. Downloads and larger
runs must remain explicit user actions. Existing exercises and NumPy/PyTorch
examples should be connected to these workflows rather than replaced with opaque
wrappers.

## Existing introductory examples to replace under the latest direction

`LearningPath.tsx` currently has `ToyNeuron`, an illustrative `[4, 2, 9]` token-ID
flow and a footer separating those examples from checkpoints. `docs/learning-path.md`
has illustrative vocabulary IDs, embedding coordinates and loss examples. For the
final revision, use actual tokeniser output and selected-checkpoint calculations
for model values, with loading/empty/error states and a clear first-training link.
Keep conceptual diagrams and mathematical definitions, but avoid invented values
standing in for the model being explained. Update the existing lesson and browser
tests to exercise the real model path rather than retaining the toy calculation.
