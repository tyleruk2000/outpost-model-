import { useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { BarList } from "../../components/BarList";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Heatmap } from "../../components/Heatmap";
import { partNumber } from "../../components/partNumbers";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../../content/guideSlugs";
import { formatLearningRate } from "../../components/format";
import { bytes, figure, type NodeId, type Tree, type TreeNode } from "./api";

export const treeGuide = guideHref("docs/concepts/model-tree.md");

/** What each kind is called on the Hub's model tree, and in plain words. */
const kindNames: Record<TreeNode["kind"], string> = {
  base: "Base", finetune: "Fine-tune", adapter: "Adapter", merge: "Merge", quantized: "Quantisation",
};

/** Where each node hangs in the drawn tree. A merge has two parents; it is drawn under the first and names the other. */
const layout: { id: NodeId; children: NodeId[] }[] = [
  { id: "base", children: ["fine_tune", "adapter"] },
  { id: "adapter", children: ["merged"] },
  { id: "merged", children: ["int8", "int4", "average"] },
];

function childrenOf(id: NodeId): NodeId[] {
  return layout.find(entry => entry.id === id)?.children ?? [];
}

const count = (value: number) => value.toLocaleString("en-GB");
/** Short names for the bar charts, where a long label would be cut off. */
const shortNames: Record<NodeId, string> = {
  base: "Base", fine_tune: "Fine-tune", adapter: "Adapter", merged: "Merged", average: "Average", int8: "8-bit", int4: "4-bit",
};

/** One node of the drawn tree: a button showing the node's kind, size, numbers changed and held-back loss. */
function NodeCard({ node, tree, under, selected, onSelect }: { node: TreeNode; tree: Tree; under: NodeId | undefined; selected: boolean; onSelect: (id: NodeId) => void }) {
  // A merge has two parents; it is drawn under one, and the card names the other.
  const other = node.parents.filter(id => id !== under).map(id => tree.nodes.find(n => n.id === id)?.label).filter(Boolean);
  return <button type="button" className="tree-node selectable" data-kind={node.kind} aria-pressed={selected} data-no-explain="selection"
    onClick={() => onSelect(node.id)}>
    <span className="tree-node__kind">{kindNames[node.kind]}</span>
    <span className="tree-node__label">{node.label}</span>
    {other.length > 0 && <span className="tree-node__meta">also from: {other.join(", ")}</span>}
    <span className="tree-node__meta">{bytes(node.file_bytes)} file · {node.kind === "adapter" ? `${count(node.learned)} numbers learned` : node.kind === "quantized" ? `${count(node.changed)} numbers rounded` : `${count(node.changed)} numbers changed`}</span>
    <span className="tree-node__meta">held-back loss {figure(node.held_back_loss)}</span>
  </button>;
}

function Branch({ id, under, tree, selected, onSelect }: { id: NodeId; under?: NodeId; tree: Tree; selected: NodeId; onSelect: (id: NodeId) => void }) {
  const node = tree.nodes.find(n => n.id === id);
  if (!node) return null;
  const children = childrenOf(id);
  return <li>
    <NodeCard node={node} tree={tree} under={under} selected={selected === id} onSelect={onSelect} />
    {children.length > 0 && <ul>{children.map(child => <Branch key={child} id={child} under={id} tree={tree} selected={selected} onSelect={onSelect} />)}</ul>}
  </li>;
}

/** The person's own tree: base at the root, each descendant labelled with its kind and measurements; choosing one shows its evidence. */
export function TreeView({ tree, node, onNode }: { tree: Tree; node: NodeId; onNode: (id: NodeId, focus: boolean) => void }) {
  const byId = Object.fromEntries(tree.nodes.map(n => [n.id, n])) as Record<NodeId, TreeNode>;
  const base = byId.base;
  return <div className="tree-view">
    <section aria-labelledby="tree-drawing-heading" className="tree-section">
      <h2 id="tree-drawing-heading">Your tree</h2>
      <p>Grown from fine-tune <Link to={`/runs/${tree.fine_tune_run}`}>{tree.fine_tune_run}</Link> on “{tree.dataset ?? "a dataset"}”. Its base is run <Link to={`/runs/${tree.native_fine_tuning.source.run_id}`}>{tree.native_fine_tuning.source.run_id}</Link> at step {tree.native_fine_tuning.source.step}: a GPT of {tree.architecture.n_layer} blocks, {tree.architecture.n_embd} numbers wide, with {count(tree.parameters)} <GlossaryTerm term="Parameter">weights</GlossaryTerm>. Every number below was measured on this computer when the tree was grown ({tree.made_at.replace("T", " ").replace("+00:00", " UTC")}, {figure(tree.seconds, 3)} s). Choose a model to see how it was made and the evidence.</p>
      <ul className="tree-drawing" aria-label="The model tree: base at the top, each model under the one it was made from">
        <Branch id="base" tree={tree} selected={node} onSelect={id => onNode(id, true)} />
      </ul>
    </section>

    <section aria-labelledby="tree-compare-heading" className="tree-section">
      <h2 id="tree-compare-heading">Size and quality side by side</h2>
      <p>A file’s size is what it costs to store and to load; the held-back loss is how surprised the model is by text it never trained on (lower is better). Both are measured on the files and models in this tree.</p>
      <div className="tree-pair">
        <div>
          <h3>File size</h3>
          <BarList label="File size of each model" items={tree.nodes.map(n => ({ key: n.id, label: shortNames[n.id], value: n.file_bytes }))} format={bytes} />
        </div>
        <div>
          <h3>Held-back loss</h3>
          <BarList label="Held-back loss of each model" items={tree.nodes.map(n => ({ key: n.id, label: shortNames[n.id], value: n.held_back_loss }))} format={value => figure(value)} />
        </div>
      </div>
      <TableScroll label="Every model in the tree">
        <table className="data-table">
          <caption className="tree-caption">What it takes to run each model, and what changed. “Changed” counts the numbers that differ from the base ({count(base.parameters)} in all); for a quantised copy, from the merged model it was made from.</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">Kind</th><th scope="col">Files needed to run it</th><th scope="col" className="data-table__num">File size</th><th scope="col" className="data-table__num">Learned</th><th scope="col" className="data-table__num">Changed</th><th scope="col" className="data-table__num">Held-back loss</th></tr></thead>
          <tbody>{tree.nodes.map(n => <tr key={n.id}>
            <th scope="row">{n.label}</th><td>{kindNames[n.kind]}</td><td className="tree-files">{n.files.join(" + ")}</td>
            <td className="data-table__num">{bytes(n.file_bytes)}</td><td className="data-table__num">{count(n.learned)}</td>
            <td className="data-table__num">{count(n.changed)}</td><td className="data-table__num">{figure(n.held_back_loss)}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </section>

    <NodeDetail tree={tree} node={byId[node] ?? base} byId={byId} />
  </div>;
}

/** The evidence for one chosen model. Its heading takes focus when the person chooses a model, before the screen is painted. */
function NodeDetail({ tree, node, byId }: { tree: Tree; node: TreeNode; byId: Record<NodeId, TreeNode> }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const first = useRef(true);
  useLayoutEffect(() => {
    if (first.current) { first.current = false; return; }
    heading.current?.focus();
  }, [node.id]);
  return <section aria-labelledby="tree-node-heading" className="tree-section tree-detail">
    <h2 id="tree-node-heading" ref={heading} tabIndex={-1}>{node.label}: how it was made</h2>
    <p>{node.how}</p>
    <dl className="tree-facts">
      <div><dt>File size</dt><dd>{bytes(node.file_bytes)}</dd></div>
      <div><dt>Held-back loss</dt><dd>{figure(node.held_back_loss)}</dd></div>
      <div><dt>Numbers learned</dt><dd>{count(node.learned)}</dd></div>
      <div><dt>Numbers changed</dt><dd>{count(node.changed)}</dd></div>
      <div><dt>To run it, load</dt><dd className="tree-files">{node.files.join(" + ")}</dd></div>
    </dl>
    {node.id === "base" && <BaseDetail tree={tree} />}
    {node.id === "fine_tune" && <FineTuneDetail tree={tree} byId={byId} />}
    {node.id === "adapter" && <AdapterDetail tree={tree} byId={byId} />}
    {node.id === "merged" && <MergedDetail tree={tree} byId={byId} />}
    {node.id === "average" && <AverageDetail byId={byId} />}
    {(node.id === "int8" || node.id === "int4") && <QuantDetail tree={tree} bits={node.id === "int8" ? 8 : 4} byId={byId} />}
  </section>;
}

function BaseDetail({ tree }: { tree: Tree }) {
  return <p>The model everything else starts from. Its weights are step 0 of fine-tune {tree.fine_tune_run}, which the lab copied unchanged from run {tree.native_fine_tuning.source.run_id} at step {tree.native_fine_tuning.source.step} when the fine-tune began. Its held-back loss is measured on the new dataset’s held-back text, which it never trained on, so it is the number every descendant is trying to beat.</p>;
}

export function ChangePicture({ tree, which }: { tree: Tree; which: "full" | "adapter" }) {
  const values = which === "full" ? tree.layer.full_change : tree.layer.adapter_change;
  const singular = which === "full" ? tree.layer.full_singular_values : tree.layer.adapter_singular_values;
  const largest = singular[0] ?? 0;
  const directions = singular.filter(v => v > largest * 1e-6).length;
  const [rows, cols] = tree.layer.shape;
  const shown = tree.layer.shown;
  return <div className="tree-change">
    <h3>The change to one real layer: {tree.layer.name}</h3>
    <p>Each square is one weight of the first block’s attention output layer ({rows} × {cols} numbers{shown[0] < rows || shown[1] < cols ? `, the top-left ${shown[0]} × ${shown[1]} shown` : ""}): its value after minus its value in the base. Red went up, blue went down, grey did not move. {which === "full"
      ? "The full fine-tune moved each weight on its own."
      : "The adapter’s change is B @ A: every row is a mix of the same few rows of A, so the picture has a striped look."}</p>
    {/* Rows and columns are the weight's own indexes in the saved tensor, from 0 (DESIGN.md, numbering). */}
    <Heatmap values={values} scale="diverging" label={`Change to ${tree.layer.name}, ${which === "full" ? "full fine-tune" : "adapter"}`} maxCell={8} strongest={3}
      rowLabels={values.map((_, index) => `Row ${partNumber(index)}`)} colLabels={(values[0] ?? []).map((_, index) => `Column ${partNumber(index)}`)} drawLabels={false} />
    <h4>How many independent directions the change has</h4>
    <p>The <GlossaryTerm term="Singular values">singular values</GlossaryTerm> of the change, largest first, measure how much of it lies along each independent direction. {which === "full"
      ? `The full fine-tune’s change has ${directions} directions above one millionth of the largest${directions >= Math.min(rows, cols) ? ": it is full rank, as many as the layer allows." : `, out of at most ${Math.min(rows, cols)}.`}`
      : `The adapter’s has ${directions}, never more than its rank of ${tree.recipe.rank}: that is what “low-rank” means.`}</p>
    <BarList label={`Singular values of the ${which === "full" ? "full fine-tune" : "adapter"}’s change, largest first`}
      items={singular.slice(0, 12).map((value, index) => ({ key: index, label: `Direction ${index + 1}`, value }))} format={value => figure(value, 3)} />
    {singular.length > 12 && <p className="tree-caption">The first 12 of {singular.length} are shown.</p>}
  </div>;
}

function FineTuneDetail({ tree, byId }: { tree: Tree; byId: Record<NodeId, TreeNode> }) {
  const node = byId.fine_tune;
  return <>
    <p>A <GlossaryTerm term="Fine-tuning">full fine-tune</GlossaryTerm> trains every weight. {count(node.changed)} of the model’s {count(node.parameters)} numbers differ from the base, so the result is a new full-size file ({bytes(node.file_bytes)}, the same as the base’s). Its held-back loss went from {figure(byId.base.held_back_loss)} to {figure(node.held_back_loss)}: this equals the run’s own last validation loss, because it is measured on the same held-back windows.</p>
    <ChangePicture tree={tree} which="full" />
  </>;
}

/** W0 drawn as a square and B and A as thin strips, to scale: what the adapter stores instead of a full change. */
export function LowRankPicture({ tree }: { tree: Tree }) {
  const [out, inp] = tree.layer.shape;
  const r = tree.recipe.rank;
  const unit = 120 / Math.max(out, inp);
  const w = inp * unit, h = out * unit, thin = Math.max(r * unit, 3);
  return <figure className="tree-lowrank">
    <svg viewBox={`0 0 ${w + thin + w + 70} ${h + 24}`} role="img" aria-label={`A ${out} by ${inp} weight change equals B, ${out} by ${r}, times A, ${r} by ${inp}`} className="tree-lowrank__svg">
      <rect x={0} y={0} width={w} height={h} className="tree-lowrank__full" />
      <text x={w / 2} y={h + 16} className="tree-lowrank__text" textAnchor="middle">change {out} × {inp}</text>
      <text x={w + 12} y={h / 2} className="tree-lowrank__text" textAnchor="middle">=</text>
      <rect x={w + 24} y={0} width={thin} height={h} className="tree-lowrank__thin" />
      <text x={w + 24 + thin / 2} y={h + 16} className="tree-lowrank__text" textAnchor="middle">B {out} × {r}</text>
      <text x={w + 34 + thin} y={h / 2} className="tree-lowrank__text" textAnchor="middle">@</text>
      <rect x={w + 44 + thin} y={0} width={w} height={thin} className="tree-lowrank__thin" />
      <text x={w + 44 + thin + w / 2} y={thin + 14} className="tree-lowrank__text" textAnchor="middle">A {r} × {inp}</text>
    </svg>
    <figcaption className="tree-caption">To scale: a full change to this layer is {count(out * inp)} numbers; B and A together are {out} × {r} + {r} × {inp} = {count(r * (out + inp))}.</figcaption>
  </figure>;
}

function AdapterDetail({ tree, byId }: { tree: Tree; byId: Record<NodeId, TreeNode> }) {
  const node = byId.adapter, full = byId.fine_tune, base = byId.base;
  const better = node.held_back_loss < full.held_back_loss;
  return <>
    <p>An <GlossaryTerm term="LoRA">adapter (LoRA)</GlossaryTerm> leaves every base weight as it was and learns, for each of the {tree.architecture.n_layer * tree.recipe.adapted_layers.length} attention layers it adapts, two thin matrices B and A whose matrix product B @ A (@ is how Python writes it) is added to that layer’s weight. It learned {count(node.learned)} numbers, {figure(100 * node.learned / node.parameters, 2)}% of the model’s {count(node.parameters)}, and its file is {bytes(node.file_bytes)} against the base’s {bytes(base.file_bytes)}. But an adapter is not a model on its own: to run it you load the base file and the adapter file together.</p>
    <p>Trained on exactly the batches the full fine-tune saw, in the same order, for {tree.recipe.steps} updates at learning rate {formatLearningRate(tree.recipe.adapter_learning_rate)} (the full fine-tune used {formatLearningRate(tree.recipe.fine_tune_learning_rate)}). Its held-back loss is {figure(node.held_back_loss)} against the full fine-tune’s {figure(full.held_back_loss)} and the base’s {figure(base.held_back_loss)}: {better ? "it did better than the full fine-tune here." : "here it learned less than the full fine-tune. With far fewer numbers to move, and B starting at zero, it learned less in the same updates at this learning rate; try a higher learning rate or rank and grow again."}</p>
    <LowRankPicture tree={tree} />
    <ChangePicture tree={tree} which="adapter" />
    <h3>The adapter’s training loss, update by update</h3>
    <LineChart series={[{ name: "Training loss", points: tree.adapter_losses.map((y, i) => ({ x: i + 1, y })) }]} xLabel="Update" yLabel="Loss" height={180} />
    <ExplainPanel topic="model_tree_adapter" />
  </>;
}

function MergedDetail({ tree, byId }: { tree: Tree; byId: Record<NodeId, TreeNode> }) {
  const check = tree.merge_check, node = byId.merged;
  return <>
    <p>Merging folds the adapter into the base for good: each adapted weight becomes W0 + B @ A, an ordinary matrix of the same shape. {count(node.changed)} numbers changed, all of them in the adapted layers. The result is one full-size file again ({bytes(node.file_bytes)}), and running it needs no adapter.</p>
    <p className={check.within ? "tree-check tree-check--ok" : "tree-check tree-check--danger"} role="status">
      {check.within ? "Checked: " : "Failed: "}on {count(check.positions)} held-back positions, the merged model’s next-token scores differ from the base-plus-adapter model’s by at most {check.max_logit_difference.toExponential(2)}, {check.within ? "within" : "outside"} the tolerance of {check.tolerance.toExponential(0)} set before measuring. The two compute the same sums in a different order, so only rounding separates them. Held-back loss: {figure(node.held_back_loss, 6)} merged, {figure(byId.adapter.held_back_loss, 6)} unmerged.
    </p>
    <ExplainPanel topic="model_tree_merge" />
  </>;
}

function AverageDetail({ byId }: { byId: Record<NodeId, TreeNode> }) {
  const node = byId.average, a = byId.fine_tune, b = byId.merged;
  const best = Math.min(a.held_back_loss, b.held_back_loss), worst = Math.max(a.held_back_loss, b.held_back_loss);
  const verdict = node.held_back_loss < best ? "better than both parents" : node.held_back_loss > worst ? "worse than both parents" : "between its two parents: better than one, worse than the other";
  return <>
    <p>A second kind of merge: every number is the average of the full fine-tune’s and the merged adapter model’s. That only makes sense because both started from the same base, so the weight in one place does the same job in both. Measured here, its held-back loss is {figure(node.held_back_loss)}, against {figure(a.held_back_loss)} for the full fine-tune and {figure(b.held_back_loss)} for the merged adapter model: {verdict}.</p>
    <BarList label="Held-back loss of the average and its two parents" items={[
      { key: "fine_tune", label: shortNames.fine_tune, value: a.held_back_loss }, { key: "merged", label: shortNames.merged, value: b.held_back_loss },
      { key: "average", label: shortNames.average, value: node.held_back_loss }]} format={value => figure(value)} />
    <ExplainPanel topic="model_tree_average" />
  </>;
}

function QuantDetail({ tree, bits, byId }: { tree: Tree; bits: 8 | 4; byId: Record<NodeId, TreeNode> }) {
  const node = byId[bits === 8 ? "int8" : "int4"], parent = byId.merged;
  const row = tree.row[bits === 8 ? "int8" : "int4"];
  const errors = tree.row.original.map((value, i) => Math.abs(value - row.values[i]!));
  const largest = Math.max(...errors);
  const [chosen, setChosen] = useState(0);
  return <>
    <p><GlossaryTerm term="Affine quantisation">Quantisation</GlossaryTerm> stores each weight in {bits} bits instead of 32: a whole number from 0 to {2 ** bits - 1} for each weight, plus, for each row, a scale (the gap between two neighbouring levels) and a zero point (the level that means 0). The file is {bytes(node.file_bytes)} against the merged model’s {bytes(parent.file_bytes)}. Biases and layer-norm numbers stay 32-bit, so it is not exactly {32 / bits} times smaller. Held-back loss: {figure(node.held_back_loss)}, against {figure(parent.held_back_loss)} before ({node.held_back_loss >= parent.held_back_loss ? "+" : ""}{figure(node.held_back_loss - parent.held_back_loss, 3)}).</p>
    <h3>One real row before and after: row {tree.row.row} of {tree.row.layer}</h3>
    <p>This row has scale {figure(row.scale, 4)} and zero point {row.zero}, so each weight lands on one of {2 ** bits} levels {figure(row.scale, 3)} apart. The largest error in the row is {figure(largest, 3)}: each weight goes to its nearest level, so it is off by at most half a level.</p>
    <LineChart height={200} xLabel="Weight in the row" yLabel="Value" series={[
      { name: "Before (32-bit)", points: tree.row.original.map((y, x) => ({ x, y })) },
      { name: `After (${bits}-bit, turned back)`, points: row.values.map((y, x) => ({ x, y })) },
    ]} onReadX={x => setChosen(Math.round(x))} selectedX={chosen} />
    <p role="status" className="tree-caption">Weight {chosen}: {figure(tree.row.original[chosen] ?? 0, 5)} before; stored as {row.codes[chosen]}; back as ({row.codes[chosen]} − {row.zero}) × {figure(row.scale, 4)} = {figure(row.values[chosen] ?? 0, 5)}; error {figure(errors[chosen] ?? 0, 3)}.</p>
    <p>This is a teaching quantiser: it turns the small numbers back into 32-bit weights before the model runs, so it saves space on disk, not time or memory while running. The quantisers people use for <GlossaryTerm term="Language model">language models</GlossaryTerm> store and compute differently: llama.cpp’s GGUF types (such as Q8_0 and Q4_K_M), which Ollama runs, and bitsandbytes (8-bit LLM.int8() and 4-bit) for PyTorch. Their sources are in <Link to={treeGuide + "#quantisation"}>the guide</Link>.</p>
    <ExplainPanel topic="model_tree_quantise" />
  </>;
}

