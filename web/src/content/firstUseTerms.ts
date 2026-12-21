/**
 * Words a beginner meets on the first screens before anything explains them (the
 * beginner review of 6 December 2026 listed them), each with the glossary entry it
 * stands for. `expectGlossaryAtFirstUse` (web/src/test/glossaryFirstUse.ts) fails a
 * screen's test when the first visible use of one of these words on that screen is
 * neither a glossary link nor part of a control whose explanation is one action away.
 *
 * `term` is a glossary heading or one of its bracketed names; `words` are the forms
 * the screen may show, matched whole and ignoring case.
 */
export interface FirstUseTerm {
  term: string;
  words: readonly string[];
}

export const FIRST_USE_TERMS: readonly FirstUseTerm[] = [
  { term: "Language model", words: ["language model", "language models"] },
  { term: "Dataset", words: ["dataset", "datasets"] },
  { term: "Tokeniser", words: ["tokeniser", "tokenisers"] },
  { term: "Token", words: ["token", "tokens"] },
  { term: "Parameter", words: ["parameter", "parameters"] },
  { term: "Checkpoint", words: ["checkpoint", "checkpoints"] },
  { term: "Batch", words: ["batch", "batches"] },
  { term: "Warm-up steps", words: ["warm-up"] },
  { term: "Attention heads", words: ["head", "heads"] },
  { term: "Width", words: ["width"] },
  { term: "CPU", words: ["CPU"] },
  { term: "Loss", words: ["loss"] },
  { term: "Nat", words: ["nat", "nats"] },
  { term: "Perplexity", words: ["perplexity"] },
  { term: "Uniform level", words: ["uniform guess"] },
  { term: "Context length", words: ["context"] },
  { term: "Gradient", words: ["gradient", "gradients"] },
  { term: "Logarithmic scale", words: ["log scale", "logarithmic scale"] },
  { term: "Logit", words: ["logit", "logits"] },
  { term: "Softmax", words: ["softmax"] },
  { term: "Unembedding", words: ["unembed", "unembedding"] },
  { term: "Feed-forward layer", words: ["feed-forward"] },
  { term: "Layer norm", words: ["layer norm", "final norm"] },
  { term: "Top-k", words: ["top-k"] },
  { term: "Temperature", words: ["temperature"] },
  { term: "Tensor", words: ["tensor", "tensors"] },
  { term: "Vector", words: ["vector", "vectors"] },
  { term: "Manifest", words: ["manifest"] },
  { term: "Revision", words: ["revision"] },
  { term: "Block", words: ["transformer", "transformer block", "transformer blocks"] },
  { term: "Kibibyte", words: ["KiB"] },
  { term: "Safetensors", words: ["safetensors"] },
  { term: "Hugging Face Hub", words: ["Hugging Face Hub"] },
  { term: "BM25", words: ["BM25"] },
  { term: "ReAct", words: ["ReAct"] },
  { term: "Ollama context window", words: ["num_ctx"] },
  { term: "Embedding", words: ["embedding", "embeddings"] },
  // The Machines screen (a fleet of machines).
  { term: "Control lab", words: ["control lab"] },
  { term: "Fleet access", words: ["fleet access"] },
  { term: "Fleet key", words: ["fleet key"] },
];
