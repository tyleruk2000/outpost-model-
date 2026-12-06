/**
 * The teaching text: what each screen shows, in plain words down to the arithmetic,
 * and which excerpt of the code does it.
 *
 * Every screen shows one or more topics with `<ExplainPanel topic="…" />`. The text
 * itself lives in `explain/<group>.ts`, one file per part of the lab, and is loaded
 * the first time a panel asks for one of its topics: the prose grows with every
 * screen, and the app's first load should not wait for text of screens not yet open.
 * To add a topic: add its name to its group's list below and its entry to that
 * group's file; TypeScript then refuses a group file that lacks one of its topics and
 * a panel for a topic that has no text. An `excerpt` must be a name the server lists
 * in `source/excerpts.py` `TITLES`.
 *
 * Bodies are Markdown, of the small kind `components/Markdown.tsx` renders:
 * paragraphs, `-` and `1.` lists, `code`, **bold** and *emphasis*.
 */

import type { ExcerptName } from "../api/types";
import type { ExcerptContext } from "./explain/contexts";

export interface ExplainEntry {
  title: string;
  body: string;
  excerpt?: ExcerptName;
}

// Each group's topics, in the order its file lists them.
const START = ["network_access", "lab_overview", "application_stack", "engineering_patterns", "resources", "the_model", "datasets", "datasets_sources", "downloads", "storage", "storage_speed", "data_formats", "training_on_your_own_writing", "parquet", "hub_datasets", "tokens_char", "tokens_word", "tokens_bpe", "tokens_bpe_encode"] as const;
const TRAINING = [
  "ngram_fit", "ngram_probability", "ngram_score",
  "classic_table", "classic_logistic", "classic_tree", "classic_boosting", "classic_compare", "classic_kmeans", "classic_linear",
  "model_tree_adapter", "model_tree_merge", "model_tree_average", "model_tree_quantise",
  "training_loop",
  "loss",
  "learning_rate",
  "gradients",
  "checkpoints",
  "hardware",
  "bottlenecks",
  "break_it",
  "snapshots",
  "experiments",
  "compare_runs",
  "one_step_batch",
  "one_step_forward",
  "one_step_backward",
  "one_step_update",
  "one_step_after",
  "timeline",
  "timeline_map",
] as const;
const EXPLORE = [
  "embeddings",
  "position",
  "attention",
  "residual_stream",
  "logit_lens",
  "next_token_odds",
  "temperature",
  "top_k",
  "generation_loop",
  "sampling",
  "kv_cache",
  "compare",
  "walkthrough",
  "walk_embeddings",
  "walk_attention",
  "walk_mlp",
  "walk_unembed",
  "attribution",
  "ablation",
  "surprise",
  "neurons",
  "reproduce",
] as const;
const CHAT = ["chat_is_continuation", "context", "chat_api"] as const;
const PIPELINE = ["data_pipeline", "shards", "data_versioning"] as const;

export type StartTopic = (typeof START)[number];
export type TrainingTopic = (typeof TRAINING)[number];
export type ExploreTopic = (typeof EXPLORE)[number];
export type ChatTopic = (typeof CHAT)[number];
export type PipelineTopic = (typeof PIPELINE)[number];
export type ExplainTopic = StartTopic | TrainingTopic | ExploreTopic | ChatTopic | PipelineTopic;

type Group = { entries: Partial<Record<ExplainTopic, ExplainEntry>> };

// Written out one by one so the bundler makes each file a chunk of its own.
const GROUPS: [readonly ExplainTopic[], () => Promise<Group>][] = [
  [START, () => import("./explain/start")],
  [TRAINING, () => import("./explain/training")],
  [EXPLORE, () => import("./explain/explore")],
  [CHAT, () => import("./explain/chat")],
  [PIPELINE, () => import("./explain/pipeline")],
];

const loaderOf = new Map<ExplainTopic, () => Promise<Group>>(GROUPS.flatMap(([topics, load]) => topics.map((topic) => [topic, load] as const)));

/** Every topic there is, for tests that check each has its text. */
export const allTopics: ExplainTopic[] = GROUPS.flatMap(([topics]) => [...topics]);

/** The teaching text of `topic`, loading its group's file the first time it is asked for. */
export async function loadExplain(topic: ExplainTopic): Promise<ExplainEntry & { context?: ExcerptContext; contextNote?: string }> {
  const load = loaderOf.get(topic);
  const entry = load ? (await load()).entries[topic] : undefined;
  if (!entry) throw new Error(`The lab has no teaching text called ${topic}.`);
  if (!entry.excerpt) return entry;
  const { excerptContexts, excerptTopicNotes, topicContexts } = await import("./explain/contexts");
  return { ...entry, context: { ...excerptContexts[entry.excerpt], ...topicContexts[topic] }, contextNote: excerptTopicNotes[topic] };
}

/** The query for `topic`'s text: loaded once, kept for as long as the app is open. */
export function explainQuery(topic: ExplainTopic) {
  return {
    queryKey: ["explain", topic] as const,
    queryFn: () => loadExplain(topic),
    staleTime: Infinity,
    gcTime: Infinity,
  };
}
