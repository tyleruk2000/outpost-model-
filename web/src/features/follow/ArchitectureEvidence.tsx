import { type ReactNode, useId } from "react";
import { TableScroll } from "../../components/TableScroll";
import { formatCount, formatProbability } from "../../components/format";
import type { ModelManifest, SavedArchitecture } from "../microscope/modelState";

function FlowCard({ name, detail }: { name: string; detail: string }) {
  return <div className="follow-flow-card"><strong>{name}</strong><span>{detail}</span></div>;
}

function Branch({ children, residual }: { children: ReactNode; residual: boolean }) {
  return <div className="follow-branch" data-residual={residual}>
    <div className="follow-branch-operations">{children}</div>
    {residual && <div className="follow-branch-shortcut"><span>Incoming rows</span></div>}
    <div className="follow-branch-join">{residual ? "Add incoming rows" : "Use transformed rows"}</div>
  </div>;
}

function WeightShapes({ shape, open }: { shape: SavedArchitecture; open: boolean }) {
  const { n_embd: width, vocab_size: vocab, block_size: context, n_layer: layers } = shape;
  const dims = (a: number, b: number) => `${formatCount(a)} × ${formatCount(b)}`;
  return <details open={open}>
    <summary>Weight shapes and storage</summary>
    <TableScroll label="Saved weight shapes"><table className="data-table">
      <caption>Saved weight shapes</caption>
      <thead><tr><th scope="col">Array</th><th scope="col">Matrix shape</th><th scope="col">Copies</th></tr></thead>
      <tbody>
        <tr><th scope="row">Token embedding</th><td>{dims(vocab, width)}</td><td>1</td></tr>
        {shape.use_position && <tr><th scope="row">Position embedding</th><td>{dims(context, width)}</td><td>1</td></tr>}
        <tr><th scope="row">Query, key and value projection</th><td>{dims(3 * width, width)}</td><td>{layers}</td></tr>
        <tr><th scope="row">Attention output projection</th><td>{dims(width, width)}</td><td>{layers}</td></tr>
        {shape.use_mlp && <>
          <tr><th scope="row">Feed-forward expansion</th><td>{dims(4 * width, width)}</td><td>{layers}</td></tr>
          <tr><th scope="row">Feed-forward output projection</th><td>{dims(width, 4 * width)}</td><td>{layers}</td></tr>
        </>}
        <tr><th scope="row">Vocabulary projection</th><td>{dims(vocab, width)}</td><td>{shape.tie_weights ? "Shares token embedding" : "1"}</td></tr>
      </tbody>
    </table></TableScroll>
    <p>Matrix shapes are rows × columns. The saved total also counts bias vectors and, where enabled, normalisation vectors.</p>
    <p>Stored parameter values use {formatCount(shape.parameter_bytes)} bytes. Temporary calculations and optimiser state use additional memory.</p>
  </details>;
}

export function ArchitectureEvidence({ manifest, inputIds, technical }: {
  manifest: ModelManifest; inputIds?: readonly number[]; technical: boolean;
}) {
  const title = useId();
  const shape = manifest.architecture;
  const { n_embd: width, vocab_size: vocab, n_head: heads, head_size: headWidth, n_layer: layers } = shape;
  const positions = inputIds ? formatCount(inputIds.length) : "T";
  const rowShape = `${positions} positions × ${formatCount(width)} values`;
  const normalise = shape.use_layer_norm ? "Normalise → " : "";
  const dropout = shape.dropout > 0 ? ` · ${formatProbability(shape.dropout)} training dropout` : "";
  return <>
    <div className="follow-facts">
      <div><strong>{formatCount(shape.parameter_count)}</strong><span>stored adjustable numbers</span></div>
      <div><strong>{formatCount(layers)}</strong><span>{layers === 1 ? "Transformer block" : "Transformer blocks"}</span></div>
      <div><strong>{formatCount(width)}</strong><span>numbers in each token vector</span></div>
    </div>
    <figure className="follow-architecture" aria-labelledby={title}>
      <figcaption id={title}>Saved model architecture</figcaption>
      <ol className="follow-architecture-flow">
        <li><FlowCard name="Input token IDs in this window" detail={inputIds?.join(" · ") ?? "T means the number of retained input positions. No input was supplied to this view."} /></li>
        <li><div className="follow-lookup-grid">
          <FlowCard name="Look up token rows" detail={`${formatCount(vocab)} dictionary entries × ${formatCount(width)} values`} />
          {shape.use_position && <FlowCard name="Look up position rows" detail={`${formatCount(shape.block_size)} saved positions × ${formatCount(width)} values`} />}
        </div><FlowCard name={shape.use_position ? "Add token and position rows" : "Pass token rows on"} detail={`${rowShape}${dropout}`} /></li>
        <li className="follow-architecture-block">
          <strong>{formatCount(layers)} Transformer {layers === 1 ? "block" : "blocks"}</strong>
          {layers > 1 && <span>Each block runs this pattern with its own weights.</span>}
          <Branch residual={shape.use_residual}>
            <FlowCard name={`${normalise}Attention`} detail={`${heads} ${heads === 1 ? "head" : "heads"} × ${headWidth} values`} />
            <FlowCard name="Compare queries and keys → mix values" detail={shape.use_causal_mask ? "Current and earlier input positions" : "All input positions"} />
            <FlowCard name="Join heads and project" detail={`${rowShape}${dropout}`} />
          </Branch>
          {shape.use_mlp ? <Branch residual={shape.use_residual}>
            <FlowCard name={`${normalise}Feed forward`} detail={`${width} → ${4 * width} values per position`} />
            <FlowCard name="Apply GELU and project back" detail={`${4 * width} → ${width} values per position${dropout}`} />
          </Branch> : <span>Feed-forward layer switched off.</span>}
        </li>
        {shape.use_layer_norm && <li><FlowCard name="Final normalisation" detail={rowShape} /></li>}
        <li><FlowCard name="Project to vocabulary scores" detail={`${positions} positions × ${formatCount(vocab)} scores`} />
          <span className="follow-architecture-output">{shape.tie_weights ? "Reuses token embedding weights" : "Uses separate output weights"}</span></li>
      </ol>
    </figure>
    <p>Saved step {manifest.step} · {manifest.step === 0 ? "before any recorded updates" : "after training updates"}.</p>
    <WeightShapes shape={shape} open={technical} />
  </>;
}
