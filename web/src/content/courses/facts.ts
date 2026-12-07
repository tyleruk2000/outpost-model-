/**
 * Numbers the course text states that come from the lab's code. Each step that quotes
 * one names it in `facts`; `courses.test.ts` checks the step's text holds the number as
 * written here, and `server/tests/test_courses.py` checks the value against the constant
 * named in the comment, through the manifest.
 */
import type { FactId } from "./types";

export const FACTS: Record<FactId, { value: number; written: string }> = {
  /** `server/modellab/training/routes.py` `start_training_lesson`: "steps": 24. */
  training_lesson_steps: { value: 24, written: "24" },
  /** `server/modellab/model/sampling.py` `GREEDY_BELOW`. */
  greedy_below: { value: 0.0001, written: "0.0001" },
  /** `server/modellab/model/sampling.py` `CANDIDATE_COUNT`: how many candidates a generation step reports. */
  candidate_count: { value: 20, written: "20" },
  /** `server/modellab/tokenisers/bpe.py` `BYTE_COUNT`: byte IDs are 0 to 255, joins start here. */
  bpe_first_join_id: { value: 256, written: "256" },
  /** `server/modellab/model/gpt.py` `PRESETS["tiny"]["block_size"]`. */
  tiny_context: { value: 64, written: "64" },
  /** `server/modellab/tokenisers/bpe.py` `DEFAULT_VOCAB_SIZE`. */
  bpe_default_vocab_size: { value: 1024, written: "1,024" },
  /** `server/modellab/training/routes.py` `start_training_lesson`: "batch_size": 4. */
  training_lesson_batch_size: { value: 4, written: "4" },
  /** `server/modellab/training/lesson.py` `EVAL_BATCHES`: batches each evaluation averages. */
  eval_batches: { value: 20, written: "20" },
  /** `server/modellab/training/schedule.py` `FINAL_FRACTION`: the learning rate ends at this share of its peak. */
  lr_final_fraction: { value: 0.1, written: "0.1" },
  /** `server/modellab/datasets/store.py` `VALIDATION_FRACTION`: the share of a dataset held back. */
  validation_fraction: { value: 0.1, written: "0.1" },
  /** `server/modellab/knowledge/lexical.py` `K1`: how fast repeats of a word stop adding to a passage's score. */
  bm25_k1: { value: 1.2, written: "1.2" },
};
