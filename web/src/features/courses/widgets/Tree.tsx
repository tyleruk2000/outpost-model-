/**
 * The newest model tree's models and each one's loss on the fine-tune's held-back text
 * (`GET /api/model-tree/trees/{id}`), as bars: the base (the fine-tune's step 0, before)
 * beside the full fine-tune (after) and the adapter, merge, average and quantised copies.
 */
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { BarList } from "../../../components/BarList";
import { ErrorState, Loading } from "../../../components/StateViews";
import { treeQuery, treesQuery } from "../../modelTree/api";

/** Short names that fit beside a bar at 390 px; the Model tree screen has the full ones. */
const SHORT: Record<string, string> = {
  base: "Before: base", fine_tune: "After: fine-tune", adapter: "Adapter", merged: "Adapter merged", average: "Average", int8: "8-bit copy", int4: "4-bit copy",
};

export function Tree() {
  const trees = useQuery(treesQuery);
  const newest = trees.data?.[0];
  const tree = useQuery({ ...treeQuery(newest?.id ?? "", false), enabled: !!newest && !newest.private });
  if (trees.isPending || (newest && !newest.private && tree.isPending)) return <Loading label="Reading your model tree" />;
  if (trees.isError) return <ErrorState error={trees.error} retry={() => void trees.refetch()} />;
  if (!newest) return <p className="course-missing">This step uses your model tree, and the lab has none yet. <Link to="/model-tree">Open Model tree</Link></p>;
  if (newest.private) return <p className="course-missing">Your newest tree was grown from private data, so it is shown only on its own screen, after you confirm. <Link to="/model-tree">Open Model tree</Link></p>;
  if (tree.isError) return <ErrorState error={tree.error} retry={() => void tree.refetch()} />;
  const nodes = tree.data!.nodes;
  const base = nodes.find(node => node.id === "base");
  const tuned = nodes.find(node => node.id === "fine_tune");
  return <figure className="course-widget">
    <BarList label="Held-back loss of each model in your tree" format={value => value.toFixed(3)}
      items={nodes.map(node => ({ key: node.id, label: SHORT[node.id] ?? node.label, value: node.held_back_loss }))} />
    <figcaption>Each model's loss on the same held-back text of your fine-tune's dataset; lower means it gave the real next tokens more chance.
      {base && tuned ? ` Before (the base, the fine-tune's step 0): ${base.held_back_loss.toFixed(3)}. After (the full fine-tune): ${tuned.held_back_loss.toFixed(3)}.` : ""}
      {" "}<Link to="/model-tree">Open the whole tree</Link></figcaption>
  </figure>;
}
