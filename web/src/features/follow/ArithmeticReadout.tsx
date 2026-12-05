import { Explained } from "../../components/ControlHelp";
import { useState } from "react";
import { TableScroll } from "../../components/TableScroll";
import { Heatmap } from "../../components/Heatmap";
import { visibleText } from "../../components/TokenStrip";
import { formatValue } from "../../components/chart";
import type { CaptureRecord } from "../microscope/debugger/debuggerApi";

type ArithmeticRecord = Pick<CaptureRecord, "arithmetic"> & {
  prepare: Pick<CaptureRecord["prepare"], "pieces">;
  probe: Pick<CaptureRecord["probe"], "layer" | "head" | "position">;
};

function ProductChart({ products, label }: { products: number[]; label: string }) {
  const maximum = Math.max(...products.map(Math.abs)) || 1;
  const step = 320 / products.length;
  return <figure className="follow-products">
    <figcaption>{label}</figcaption>
    <div className="follow-product-plot">
      <div className="follow-product-axis" aria-hidden="true"><span>+{formatValue(maximum)}</span><span>0</span><span>−{formatValue(maximum)}</span></div>
      <svg viewBox="0 0 320 92" preserveAspectRatio="none" role="img" aria-label={label}>
        <line x1="0" x2="320" y1="46" y2="46" stroke="var(--ink-2)" vectorEffect="non-scaling-stroke" />
        {products.map((value, index) => {
          const height = Math.abs(value) / maximum * 42;
          return <rect key={index} x={(index + 0.1) * step} y={value < 0 ? 46 : 46 - height}
            width={step * 0.8} height={height} fill={value < 0 ? "var(--diverge-neg-4)" : "var(--diverge-pos-4)"} />;
        })}
      </svg>
      <div className="follow-bar-ends follow-product-features"><small>Feature 0</small><small>Feature {products.length - 1}</small></div>
    </div>
  </figure>;
}

function AttentionRows({ trace, position, selected, onSelect }: {
  trace: NonNullable<CaptureRecord["arithmetic"]>; position: number; selected: number; onSelect: (index: number) => void;
}) {
  const maximum = Math.max(1, ...trace.used_weights);
  return <>
    <h4>Attention across input positions</h4>
    <p>Top row: probabilities before dropout. Bottom row: weights actually used to mix value rows.</p>
    <Heatmap label={`Before and after attention dropout at query position ${position}`} values={[[...trace.probabilities], [...trace.used_weights]]}
      rowLabels={["Before dropout", "Used to mix values"]} colLabels={trace.probabilities.map((_, i) => `Key ${i}`)}
      selected={{ col: selected }} onSelect={({ col }) => onSelect(col)} isNone={(_, col) => trace.excluded[col] === true} noneLabel="Masked"
      domain={[0, maximum]} drawLabels={false} strongest={0} rowHeight={28}
      note={trace.excluded.some(Boolean) && <span className="follow-mask-key">
        <span className="heatmap__swatch heatmap__swatch--none" aria-hidden="true" />
        Masked position
      </span>} />
  </>;
}

export function ArithmeticReadout({ record, technical = false }: { record: ArithmeticRecord; technical?: boolean }) {
  const [key, setKey] = useState(0);
  const trace = record.arithmetic;
  if (!trace?.keys.length) return <p>This capture has no query, key and value vectors. Make a new capture to inspect their arithmetic.</p>;
  const k = Math.min(key, trace.keys.length - 1);
  const keyValues = trace.keys[k]!;
  const valueRow = trace.values[k]!;
  const usedWeight = trace.used_weights[k]!;
  const masked = trace.excluded[k];
  const products = trace.query.map((value, i) => value * keyValues[i]!);
  const neuron = trace.mlp;
  const neuronProducts = neuron?.inputs.map((value, i) => value * neuron.weights[i]!);
  return <section className="follow-arithmetic" aria-label="Actual attention and neuron arithmetic">
    <h3>Follow one attention connection</h3>
    <p>Multiply matching query and key values, then add the products to compare the two positions.</p>
    <Explained id="follow.arithmetic.key">{control => <label className="field"><span>Position to compare with</span><select {...control} value={k} onChange={event => setKey(Number(event.target.value))}>
      {trace.keys.map((_, index) => <option key={index} value={index}>{index} · {visibleText(record.prepare.pieces[index] ?? "")}</option>)}
    </select></label>}</Explained>
    <ProductChart products={products} label="Signed query and key products" />
    <ol className="follow-arithmetic-flow" aria-label="From dot product to mixing weight">
      <li><span>Add products</span><strong>{formatValue(trace.dot_products[k]!)}</strong><small>Reconstructed dot product</small></li>
      <li><span>Divide by √{trace.query.length}</span><strong>{formatValue(trace.scaled_scores[k]!)}</strong><small>Recorded scaled score</small></li>
      <li><span>Apply the mask</span><strong>{masked ? "−∞" : formatValue(trace.scaled_scores[k]!)}</strong>
        <small>{masked ? "Excluded by the mask" : "Allowed into softmax"}</small></li>
      <li><span>Turn scores into weights</span><strong>{formatValue(trace.probabilities[k]!)}</strong><small>Before dropout</small></li>
      <li><span>Mix value rows</span><strong>{formatValue(usedWeight)}</strong><small>Weight actually used</small></li>
    </ol>
    <AttentionRows trace={trace} position={record.probe.position} selected={k} onSelect={setKey} />
    <p>Before dropout the probabilities sum to one. Dropout can zero and rescale them during training.</p>
    <details open={technical}><summary>Exact attention arithmetic</summary>
      <p>Products and contributions below use browser arithmetic on captured inputs. The recorded calculation used float32.</p>
      <TableScroll label="Query-key products"><table className="data-table"><caption>Query-key products</caption>
        <thead><tr><th scope="col">Feature</th><th scope="col">Query</th><th scope="col">Key at {k}</th><th scope="col">Product</th></tr></thead>
        <tbody>{products.map((value, i) => <tr key={i}><th scope="row">{i}</th><td>{trace.query[i]}</td><td>{keyValues[i]}</td><td>{value}</td></tr>)}</tbody>
        <tfoot><tr><th scope="row" colSpan={3}>Reconstructed sum (float32)</th><td>{trace.dot_products[k]}</td></tr></tfoot>
      </table></TableScroll>
      <TableScroll label="Attention scores and mixing weights"><table className="data-table"><caption>Attention scores and mixing weights</caption>
        <thead><tr><th scope="col">Key position</th><th scope="col">Scaled score</th><th scope="col">Mask</th><th scope="col">Before dropout</th><th scope="col">Weight used</th></tr></thead>
        <tbody>{trace.scaled_scores.map((score, index) => <tr key={index} aria-current={index === k ? "true" : undefined}>
          <th scope="row">{index}</th><td>{score}</td><td>{trace.excluded[index] ? "Excluded" : "Allowed"}</td>
          <td>{trace.probabilities[index]}</td><td>{trace.used_weights[index]}</td></tr>)}</tbody>
      </table></TableScroll>
      <TableScroll label="Value mixing"><table className="data-table"><caption>Value mixing</caption>
        <thead><tr><th scope="col">Feature</th><th scope="col">Value at position {k}</th><th scope="col">This position’s contribution</th><th scope="col">Captured total over all positions</th></tr></thead>
        <tbody>{trace.mixed_values.map((value, i) => <tr key={i}><th scope="row">{i}</th><td>{valueRow[i]}</td><td>{usedWeight * valueRow[i]!}</td><td>{value}</td></tr>)}</tbody>
      </table></TableScroll>
    </details>
    {neuron && neuronProducts && <>
      <h3>One feed-forward neuron</h3>
      <p>Neuron 0 transforms the selected position. The next projection combines it with the other neurons.</p>
      <ProductChart products={neuronProducts} label="Signed input and neuron weight products" />
      <ol className="follow-arithmetic-flow" aria-label="From input products to the neuron output">
        <li><span>Add bias</span><strong>{formatValue(neuron.bias)}</strong></li>
        <li><span>Before GELU</span><strong>{formatValue(neuron.before_gelu)}</strong></li>
        <li><span>After GELU</span><strong>{formatValue(neuron.after_gelu)}</strong></li>
      </ol>
      <details open={technical}><summary>Exact neuron arithmetic</summary>
        <p>Add the input–weight products and bias. GELU then applies a smooth curve to the resulting value.</p>
        <TableScroll label="Neuron products"><table className="data-table"><caption>Neuron 0 · layer {record.probe.layer + 1}</caption>
          <thead><tr><th scope="col">Feature</th><th scope="col">Input</th><th scope="col">Weight</th><th scope="col">Product</th></tr></thead>
          <tbody>{neuron.inputs.map((value, i) => <tr key={i}><th scope="row">{i}</th><td>{value}</td><td>{neuron.weights[i]}</td><td>{neuronProducts[i]}</td></tr>)}</tbody>
          <tfoot><tr><th scope="row">Bias</th><td>{neuron.bias}</td><th scope="row">Before and after GELU</th><td>{neuron.before_gelu} → {neuron.after_gelu}</td></tr></tfoot>
        </table></TableScroll>
      </details>
    </>}
  </section>;
}
