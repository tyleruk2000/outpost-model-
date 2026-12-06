/**
 * The newest model tree's models and each one's loss on the fine-tune's held-back text
 * (`GET /api/model-tree/trees/{id}`): the base (the fine-tune's step 0, before) beside the
 * full fine-tune (after) and the adapter, merge, average and quantised copies, each drawn as
 * its change from the base, since losses close together would otherwise draw bars of one length.
 */
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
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
  if (!base) return <ErrorState error={new Error("Your newest tree has no base model to compare with.")} />;
  // Every loss is close to the others, so bars from 0 would all look the same length. Each
  // row draws its loss minus the base's instead, from a line at "no change", on a scale
  // set by the largest change in this tree; the scale's ends are written underneath.
  const rows = nodes.map(node => ({ node, change: node.held_back_loss - base.held_back_loss }));
  const widest = Math.max(...rows.map(row => Math.abs(row.change)));
  const share = (change: number) => (widest > 0 ? Math.abs(change) / widest : 0) * 50;
  const signed = (value: number) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(3)}`;
  return <figure className="course-widget">
    <div className="course-tree">
      <p className="course-tree__row course-tree__axis" aria-hidden="true"><span /><span className="course-tree__ends"><span>← lower</span><span>higher →</span></span><span>Loss (change)</span></p>
      <ol className="course-tree__list" aria-label="Held-back loss of each model in your tree, and its change from the base">
      {rows.map(({ node, change }) => <li key={node.id} className="course-tree__row">
        <span className="course-tree__label">{SHORT[node.id] ?? node.label}</span>
        <span className="course-tree__track" aria-hidden="true">
          <span className={change < 0 ? "course-tree__bar course-tree__bar--lower" : "course-tree__bar course-tree__bar--higher"}
            style={change < 0 ? { insetInlineEnd: "50%", inlineSize: `${share(change)}%` } : { insetInlineStart: "50%", inlineSize: `${share(change)}%` }} />
        </span>
        <span className="course-tree__value">{node.held_back_loss.toFixed(3)} <span className="course-tree__change">({node.id === "base" ? "before" : signed(change)})</span></span>
      </li>)}
      </ol>
    </div>
    <figcaption>Each model's loss on the same held-back text of your fine-tune's dataset; lower means it gave the real next tokens more chance.
      The bars show each loss minus the base's, from the centre line (no change); the longest bar is a change of {widest.toFixed(3)}, so small differences are drawn large. The numbers are the losses themselves.
      {tuned ? ` Before (the base, the fine-tune's step 0): ${base.held_back_loss.toFixed(3)}. After (the full fine-tune): ${tuned.held_back_loss.toFixed(3)}, a change of ${signed(tuned.held_back_loss - base.held_back_loss)}.` : ""}
      {" "}<Link to="/model-tree">Open the whole tree</Link></figcaption>
  </figure>;
}
