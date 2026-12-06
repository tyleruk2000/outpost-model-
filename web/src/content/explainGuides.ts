import { guideHref } from "../features/guides/guideSlugs";
import type { ExplainTopic } from "./explain";

function guide(path: string, label: string, anchor?: string) {
  return { href: guideHref(path, anchor), label };
}

const pipeline = guide("docs/data-pipeline.md", "Read how text becomes training data");
const experiments = guide("docs/experiments.md", "Read the guided experiments and their measurements");
const forwardPass = guide("docs/concepts/following-one-token.md", "Read how one token moves through the model");
const oneStep = guide("docs/concepts/one-training-step.md", "Read how one training step changes the weights");
const gradients = guide("docs/concepts/loss-and-gradients.md", "Read how loss and gradients are calculated");
const optimiser = guide("docs/concepts/optimiser-and-learning-rate.md", "Read how AdamW and the learning rate work");
const sampling = guide("docs/concepts/sampling.md", "Read how the model picks a token");
const ablation = guide("docs/concepts/attribution-and-ablation.md", "Read how switching off a part changes the odds");
const attention = guide("docs/concepts/attention.md", "Read how attention mixes information between positions");
const embeddings = guide("docs/concepts/embeddings.md", "Read how tokens become vectors");
const runs = guide("docs/walkthrough.md", "Read how to use Runs", "4-runs-watching-it-learn");

export const explainGuides = {
  network_access: guide("docs/running-on-another-machine.md", "Read how to reach the lab from another machine"),
  lab_overview: guide("README.md", "Read how to start the lab and train a first model"),
  application_stack: guide("docs/the-stack.md", "Read how the application layers fit together"),
  engineering_patterns: guide("docs/engineering-patterns.md", "Read every pattern and how its status was decided"),
  resources: guide("docs/resources.md", "Browse resources by topic"),
  the_model: forwardPass,
  datasets: pipeline,
  datasets_sources: guide("docs/data-pipeline.md", "Read which dataset sources the lab can use", "1-sources"),
  downloads: guide("docs/downloads-and-tasks.md", "Read how to manage transfers and background work"),
  storage: guide("docs/storage-and-timing.md", "Read where the lab keeps its files"),
  storage_speed: guide("docs/storage-and-timing.md", "Read what the storage measurements count", "what-the-measurements-count"),
  data_formats: guide("docs/data-pipeline.md", "Read about document formats and sources", "1-sources"),
  training_on_your_own_writing: guide("docs/data-pipeline.md", "Read how folders and files become datasets", "1-sources"),
  parquet: guide("docs/data-pipeline.md", "Read how Parquet stores dataset records", "3-records-the-dataset-on-disk"),
  hub_datasets: guide("docs/data-pipeline.md", "Read about large datasets and the Hub", "large-datasets"),
  tokens_char: guide("docs/concepts/tokens.md", "Read how character tokenisation works", "one-token-per-character"),
  tokens_word: guide("docs/concepts/tokens.md", "Read how whole-word tokenisation works", "whole-word-tokenisation"),
  tokens_bpe: guide("docs/concepts/tokens.md", "Read how byte-pair merges are learned", "byte-pair-encoding"),
  tokens_bpe_encode: guide("docs/concepts/tokens.md", "Read a measured example of tokenisation", "read-a-real-tokenisation"),
  ngram_fit: guide("docs/concepts/ngram-baseline.md", "Read how counting fits a language model"),
  ngram_probability: guide("docs/concepts/ngram-baseline.md", "Work through the count arithmetic"),
  ngram_score: guide("docs/concepts/ngram-baseline.md", "Read how held-back targets are compared"),
  classic_table: guide("docs/concepts/classic-models.md", "Read how the table is built", "the-table"),
  classic_logistic: guide("docs/concepts/classic-models.md", "Read how logistic regression learns", "logistic-regression"),
  classic_tree: guide("docs/concepts/classic-models.md", "Read how a decision tree chooses its questions", "decision-trees"),
  classic_boosting: guide("docs/concepts/classic-models.md", "Read how gradient boosting adds trees", "gradient-boosting"),
  classic_compare: guide("docs/concepts/classic-models.md", "Read what the comparison can and cannot show", "comparing-them"),
  classic_kmeans: guide("docs/concepts/classic-models.md", "Read how k-means groups rows", "k-means-clustering"),
  classic_linear: guide("docs/concepts/classic-models.md", "Read how least squares fits run timings", "linear-regression-on-run-timings"),
  model_tree_adapter: guide("docs/concepts/model-tree.md", "Read how an adapter is made", "adapter-lora"),
  model_tree_merge: guide("docs/concepts/model-tree.md", "Read how an adapter is merged", "merge"),
  model_tree_average: guide("docs/concepts/model-tree.md", "Read about averaging two fine-tunes", "merge"),
  model_tree_quantise: guide("docs/concepts/model-tree.md", "Read how the weights are quantised", "quantisation"),
  training_loop: oneStep,
  loss: gradients,
  learning_rate: optimiser,
  gradients,
  checkpoints: runs,
  hardware: guide("docs/concepts/gpu-infrastructure.md", "Read what compute and memory the lab measures"),
  bottlenecks: guide("docs/storage-and-timing.md", "Read where the time goes during training", "what-the-measurements-count"),
  break_it: experiments,
  snapshots: runs,
  experiments,
  compare_runs: experiments,
  one_step_batch: oneStep,
  one_step_forward: oneStep,
  one_step_backward: oneStep,
  one_step_update: oneStep,
  one_step_after: oneStep,
  timeline: runs,
  timeline_map: embeddings,
  embeddings,
  position: embeddings,
  attention,
  residual_stream: guide("docs/concepts/residual-stream.md", "Read how blocks add to the running representation"),
  logit_lens: guide("docs/concepts/residual-stream.md", "Read how an intermediate layer is scored"),
  next_token_odds: sampling,
  temperature: sampling,
  top_k: sampling,
  generation_loop: guide("docs/chat-and-generation.md", "Read how the lab generates a continuation"),
  sampling,
  kv_cache: guide("docs/concepts/kv-cache.md", "Read how the key-value cache reuses work"),
  compare: guide("docs/walkthrough.md", "Read how to compare saved models in Explore", "5-explore-inside-one-checkpoint"),
  walkthrough: forwardPass,
  walk_embeddings: embeddings,
  walk_attention: attention,
  walk_mlp: guide("docs/concepts/neurons.md", "Read how the feed-forward layer uses neurons"),
  walk_unembed: forwardPass,
  attribution: ablation,
  ablation,
  surprise: guide("docs/concepts/surprise.md", "Read how the lab scores surprise"),
  neurons: guide("docs/concepts/neurons.md", "Read how the lab measures a neuron"),
  reproduce: guide("docs/build-your-own.md", "Read how to try the calculations in Python"),
  chat_is_continuation: guide("docs/chat-and-generation.md", "Read how Chat continues a script"),
  context: guide("docs/concepts/context.md", "Read how the context window works"),
  chat_api: guide("docs/chat-and-generation.md", "Read how to call the chat API", "call-the-chat-api"),
  data_pipeline: pipeline,
  shards: guide("docs/data-pipeline.md", "Read how token ids are stored in shards", "4-token-shards"),
  data_versioning: guide("docs/data-pipeline.md", "Read how the lab identifies training data", "6-data-versioning-what-a-run-trained-on"),
} satisfies Record<ExplainTopic, ReturnType<typeof guide>>;
