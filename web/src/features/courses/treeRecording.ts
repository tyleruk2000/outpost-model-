/**
 * A recorded model tree, for the fine-tuning lesson when the person's lab has none yet:
 * the tree measured on the owner's Mac on 6 December 2026 and written up in
 * `docs/concepts/model-tree.md` ("Measured on this computer"). It is the Model tree
 * screen's test fixture; `treeRecording.test.ts` checks it against the guide's table.
 */
import type { Tree } from "../modelTree/api";
import recorded from "../modelTree/treeFixture.json";

export const RECORDED_TREE = recorded as unknown as Tree;

/** What the course says about where the recorded numbers came from. */
export const RECORDED_TREE_SOURCE = "Recorded on 6 December 2026 on the owner's Mac (Apple M2 Max, one CPU thread), not this computer: a GPT of 2 blocks, 32 wide, 28,480 weights, trained 120 updates on a short story and fine-tuned 200 updates on a practice text.";
