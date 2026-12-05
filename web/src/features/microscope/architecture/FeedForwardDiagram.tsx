import { CodeExcerpt } from "../../../components/CodeExcerpt";
import { formatCount } from "../../../components/format";
import { VisualReading } from "../../../components/VisualReading";
import type { SavedArchitecture } from "../modelState";
import type { ArchitectureNode } from "./architectureModel";

interface Stage { label: string; detail: string; width: number; kind: "stream" | "operation" | "wide" | "join" }

/** The parameter count and shapes of one linear layer of the feed-forward branch, read from the saved tensors. */
function linearCounts(node: ArchitectureNode | undefined) {
  if (!node) return null;
  const weight = node.tensors.find(entry => entry.nativeName.endsWith(".weight"))?.tensor;
  const bias = node.tensors.find(entry => entry.nativeName.endsWith(".bias"))?.tensor;
  if (!weight) return null;
  const name = node.tensors.find(entry => entry.nativeName.endsWith(".weight"))!.nativeName.replace(/\.weight$/, "");
  return { name, parameters: node.total.parameters, weight: weight.shape, weights: weight.elements, biases: bias?.elements ?? 0 };
}

/**
 * The feed-forward (MLP) branch of one block, drawn from the selected saved model: the
 * stream's width, the expansion, GELU, the projection back, and how the result rejoins
 * the stream. Shapes and parameter counts come from the checkpoint's tensors.
 */
export function FeedForwardDiagram({ node, build }: { node: ArchitectureNode; build: SavedArchitecture }) {
  const child = (suffix: string) => node.children.find(item => item.id.endsWith(suffix));
  const up = linearCounts(child("-mlp-up"));
  const down = linearCounts(child("-mlp-down"));
  if (!up || !down) return null;
  const width = build.n_embd;
  // nn.Linear keeps its weight as (out, in): the expansion's first dimension is its output width.
  const inner = up.weight[0] ?? 4 * width;
  const factor = inner / width;
  const norm = build.use_layer_norm ? "Layer norm (ln_2)" : "Layer norm switched off: passed on unchanged";
  const stages: Stage[] = [
    { label: "Stream row in", detail: `${formatCount(width)} values for one position`, width, kind: "stream" },
    { label: norm, detail: build.use_layer_norm ? `${formatCount(width)} values, rescaled` : `${formatCount(width)} values`, width, kind: "operation" },
    { label: "Expansion (fc)", detail: `${formatCount(width)} → ${formatCount(inner)} · ${formatCount(up.parameters)} parameters`, width: inner, kind: "wide" },
    { label: "GELU", detail: `${formatCount(inner)} values bent one at a time · no parameters`, width: inner, kind: "wide" },
    { label: "Projection back (proj)", detail: `${formatCount(inner)} → ${formatCount(width)} · ${formatCount(down.parameters)} parameters`, width, kind: "operation" },
    { label: build.use_residual ? "Added to the stream" : "Replaces the stream", detail: build.use_residual
      ? "stream + branch, value by value" : "residual connections are off", width, kind: "join" },
  ];
  const view = 400;
  // Each row: the label and detail on two lines of text, then the box drawn to scale below them.
  const labelY = 14;
  const detailY = 30;
  const boxY = 38;
  const boxHeight = 18;
  const rowHeight = boxY + boxHeight;
  const gap = 12;
  const widest = Math.max(...stages.map(stage => stage.width));
  // Truly to scale: a box's width is its row's number of values over the widest row's, so the
  // expansion's box is `factor` times the stream's. The text sits above each box, never inside it.
  const scale = (value: number) => (value / widest) * (view - 8);
  const height = stages.length * (rowHeight + gap) - gap;
  const total = up.parameters + down.parameters;
  const description = `Feed-forward branch of this block: ${stages.map(stage => `${stage.label}, ${stage.detail}`).join("; ")}.`;
  return <figure className="feed-forward">
    <svg className="feed-forward__svg" viewBox={`0 0 ${view} ${height}`} role="img" aria-label={description}>
      {stages.map((stage, index) => {
        const w = scale(stage.width);
        const x = (view - w) / 2;
        const y = index * (rowHeight + gap);
        return <g key={stage.label} className={`feed-forward__stage feed-forward__stage--${stage.kind}`}>
          {index > 0 && <line className="feed-forward__arrow" x1={view / 2} x2={view / 2} y1={y - gap} y2={y + 2} />}
          <text x={view / 2} y={y + labelY} textAnchor="middle" className="feed-forward__label">{stage.label}</text>
          <text x={view / 2} y={y + detailY} textAnchor="middle" className="feed-forward__detail">{stage.detail}</text>
          <rect x={x} y={y + boxY} width={w} height={boxHeight} rx={4} data-values={stage.width} />
        </g>;
      })}
    </svg>
    <figcaption>
      <VisualReading
        what={`The feed-forward layer (MLP) of this block in the selected saved model. Each box is one step applied to one position's row; its width is drawn in proportion to how many values that row holds.`}
        how={`The row enters at the stream's width, ${formatCount(width)}. The expansion multiplies it by a ${formatCount(width)} × ${formatCount(inner)} weight matrix and adds ${formatCount(up.biases)} biases. GELU bends every one of the ${formatCount(inner)} values. The projection multiplies by a ${formatCount(inner)} × ${formatCount(width)} matrix and adds ${formatCount(down.biases)} biases, back to ${formatCount(width)}.`}
        why="Attention moves information between positions; this branch works on each position on its own. Without the GELU bend between them, the two linear maps would be no more powerful than one."
        notice={`The expansion is ${formatCount(factor)} times the width, as gpt.py sets it (4 × n_embd, the ratio GPT-2 used). The two linear layers hold ${formatCount(total)} parameters in this block. ${build.use_residual
          ? "The output is added to the stream, so the branch learns a change to what is already there."
          : "Residual connections are off in this run, so the output replaces the stream: everything earlier must pass through this branch."} During training, dropout${build.dropout > 0 ? ` (${build.dropout})` : ""} is applied to the output before it rejoins; generation turns dropout off.`}
        source={<>Shapes and parameter counts are read from the saved tensors <code>{up.name}</code> and <code>{down.name}</code> in this checkpoint. The code is <code>MLP</code> and <code>Block</code> in <code>server/modellab/model/gpt.py</code>.</>}
        limits="The drawing shows the shapes, not the numbers in the weights. To see real values for one token, open Feed-forward expansion, GELU or Feed-forward output projection below and inspect the component with a prompt: the readout there comes from running this checkpoint on your text."
      />
    </figcaption>
    <CodeExcerpt name="mlp" disclosureTitle="The MLP in gpt.py" />
  </figure>;
}
