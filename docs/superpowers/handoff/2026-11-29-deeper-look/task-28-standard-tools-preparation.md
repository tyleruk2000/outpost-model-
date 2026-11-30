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

## Checkpoint-backed introductory arithmetic

Current LearningPath still contains ToyNeuron, an illustrative token-ID flow and
its teaching-aid disclaimer. Replace those in Task 28 as ruled by the owner; do
not silently relabel invented values as measurements. The current Walkthrough
trace already computes full normalised input, widened MLP and GELU vectors from
the loaded model, but does not expose a chosen neuron's complete weight row and
bias. A one-neuron lesson needs that row, the actual input, all products, their
sum, bias, pre-activation and actual GELU output, checked against the module's
forward result. Keep empty/loading/error states until a real saved model is
chosen, and honour models without an MLP. A diagram can explain the structure
without inventing example IDs. Concept diagrams remain useful.

## Real tokenisers, without changing old models

Character tokenisation is a real modelling choice, although it uses longer token
sequences than typical subword approaches. Explain why the existing character
model shows letters; do not call its trained weights a simulation. The lab's
hand-written byte-pair implementation is also real, but its chunking rule is not
a claim of exact compatibility with every production tokeniser. A pre-trained
model must keep the exact tokeniser and ID mapping it was trained with. Make the
practical byte-pair route prominent for new experiments and show actual encoded
words, fragments, spaces, punctuation and bytes from the selected tokeniser.

## A bounded, verifiable outside-app workflow

Prefer an independent example with its own pinned optional environment, rather
than adding standard-tool dependencies to the teaching server. It should take
local text files, keep a document-level evaluation split, train a real small
causal language model with a standard tokeniser/model/training stack, save it,
reload it in a separate process and generate from the saved files. Read charts
and examples from actual run records; no embedded claimed measurements. Show
how the same steps generalise to a larger configuration without claiming that
more data alone makes a useful model.

For adapter fine-tuning, preserve the loaded model's tokeniser and explain the
difference from training a new vocabulary from scratch. A small independently
verified example may use a local saved model to avoid requiring gated model
access; the guide can then identify where a compatible pre-trained checkpoint
goes. Explain task evaluation versus training/validation loss, saving/loading
adapters, hardware and deployment-format constraints. Keep future tuning/
embedding application screens clearly marked as not yet built. Verify exact
package versions and APIs during Task 28; these are implementation directions,
not claims that the external examples have already been tested.

Teaching audit detail: the global header currently says Device with the preferred
processor, while a saved run can have used another device. Task 35 now identifies
the recorded device in its timing charts. In the final whole-app wording audit,
label defaults and actual run choices distinctly so a beginner does not infer
that every calculation ran on the header's processor. Do the same for configured
limits versus actual stop reasons, estimated values versus measurements, and
training loss versus held-out/task evaluation.
