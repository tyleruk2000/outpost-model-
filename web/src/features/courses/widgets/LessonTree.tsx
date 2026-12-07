/**
 * The model tree the fine-tuning lesson reads: the person's newest tree that is not private
 * (`GET /api/model-tree/trees/{id}`), or, when the lab has none, the recorded tree
 * (`../treeRecording.ts`, labelled with its machine and date). `tree-model` says what the
 * tree was grown from before the person predicts; `tree-layer` draws the adapter's
 * low-rank change to one real layer beside its shape. The predictions are revealed by
 * `treeView` (`exercises/handsonReveals.tsx`).
 */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../../api/client";
import { ErrorState, Loading } from "../../../components/StateViews";
import type { Tree, TreeSummary } from "../../modelTree/api";
import { ChangePicture } from "../../modelTree/TreeView";
import { formatAnswer } from "../compute";
import { RECORDED_TREE, RECORDED_TREE_SOURCE } from "../treeRecording";

export interface LessonTree { tree: Tree; recorded: boolean; private?: boolean }

/** The person's newest tree that is not private, else the recorded one. */
export async function readLessonTree(signal?: AbortSignal): Promise<LessonTree> {
  const trees = await api.get<TreeSummary[]>("/api/model-tree/trees", { signal });
  const newest = trees.find(tree => !tree.private);
  if (!newest) return { tree: RECORDED_TREE, recorded: true, private: trees.length > 0 };
  return { tree: await api.get<Tree>(`/api/model-tree/trees/${encodeURIComponent(newest.id)}`, { signal }), recorded: false };
}

export const lessonTreeQuery = { queryKey: ["courses", "lesson-tree"] as const, queryFn: ({ signal }: { signal: AbortSignal }) => readLessonTree(signal), retry: false };

export function treeSource({ tree, recorded, private: hidden }: LessonTree): string {
  if (recorded) return `${RECORDED_TREE_SOURCE} ${hidden
    ? "Your model trees were grown from private data, so they are shown only on the Model tree screen, after you confirm."
    : "Your lab has no model tree yet; the build at the end of this course grows one, and then these steps read yours."}`;
  const made = new Date(tree.made_at).toLocaleString("en-GB", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit" });
  return `From your newest model tree, grown ${made} from fine-tune ${tree.fine_tune_run}${tree.dataset ? ` on “${tree.dataset}”` : ""}.`;
}

const node = (tree: Tree, id: string) => tree.nodes.find(each => each.id === id);
export const bytes = (value: number) => `${formatAnswer(value)} bytes`;

export function TreeWidget({ show }: { show: "model" | "layer" }) {
  const query = useQuery(lessonTreeQuery);
  if (query.isPending) return <Loading label="Reading your model tree" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const { tree } = query.data;
  const base = node(tree, "base");
  return <figure className="course-widget course-tree-lesson">
    {show === "model" ? <dl className="course-facts">
      <div><dt>Weights in the model</dt><dd className="num">{formatAnswer(tree.parameters)}</dd></div>
      <div><dt>The base's file</dt><dd className="num">{base ? bytes(base.file_bytes) : "?"}</dd></div>
      <div><dt>Fine-tuned for</dt><dd className="num">{formatAnswer(tree.recipe.steps)} updates</dd></div>
      <div><dt>Adapter</dt><dd>rank {tree.recipe.rank}, on {tree.recipe.adapted_layers.join(" and ")} in each of {tree.architecture.n_layer} blocks</dd></div>
    </dl> : <>
      <dl className="course-facts">
        <div><dt>Layer</dt><dd className="course-token">{tree.layer.name}</dd></div>
        <div><dt>Its weight matrix</dt><dd className="num">{tree.layer.shape[0]} outputs × {tree.layer.shape[1]} inputs</dd></div>
        <div><dt>Adapter rank r</dt><dd className="num">{tree.recipe.rank}</dd></div>
      </dl>
      <ChangePicture tree={tree} which="adapter" />
    </>}
    <figcaption>{treeSource(query.data)}</figcaption>
  </figure>;
}
