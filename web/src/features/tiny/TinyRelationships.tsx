import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { TableScroll } from "../../components/TableScroll";
import { FunctionPlot } from "./FunctionPlot";
import { ActivationLesson, percentage } from "./TinyTeaching";
import { tokenText } from "./TinyVisualsNetwork";
import type { Trace, Tensor } from "./types";
import { partNumber, positionRange } from "../../components/partNumbers";

export function AttentionRelationships({ trace, tensor, query, selectedKey, select }: {
  trace: Trace; tensor: Tensor; query: number; selectedKey: number; select: (row: number, col: number) => void;
}) {
  const width = tensor.shape.at(-1) ?? 0;
  const mask = trace.forward?.excluded;
  const label = (i: number) => trace.inputs?.[i] === undefined ? "Piece unavailable" : tokenText(trace.vocabulary ?? [], trace.inputs[i]);
  const row = tensor.values.slice(query * width, (query + 1) * width);
  const blocked = (r: number, c: number) => mask ? Boolean(mask.values[r * width + c]) : undefined;
  const shown = Array.from({ length: width }, (_, i) => i);
  const pageFirst = Math.floor(selectedKey / 6) * 6;
  const linked = shown.slice(pageFirst, pageFirst + 6);
  const svgWidth = 600;
  const x = (i: number) => (i - pageFirst + 0.5) * svgWidth / linked.length;
  const outside = row.reduce((sum, value, i) => sum + (linked.includes(i) ? 0 : value), 0);
  const headWidth = trace.forward?.queries_keys_values?.shape.at(-1);
  const vectorWidth = headWidth ? headWidth / 3 : 0;
  const packed = trace.forward?.queries_keys_values;
  const mixture = trace.forward?.weighted_values;
  const [feature, setFeature] = useState(0);
  const maximum = Math.max(...row);
  const strongest = row.map((chance,index)=>chance===maximum ? index : -1).filter(index=>index>=0);
  const querySlice = packed?.values.slice(query*3*vectorWidth,query*3*vectorWidth+vectorWidth);
  const keySlice = packed?.values.slice((selectedKey*3+1)*vectorWidth,(selectedKey*3+2)*vectorWidth);
  const dot = querySlice?.length===vectorWidth && keySlice?.length===vectorWidth && vectorWidth
    ? querySlice.reduce((sum,value,i)=>sum+value*keySlice[i]!,0) : undefined;
  return <section className="tiny-relations" aria-label="How attention combines text">
    <h4>Which pieces contribute information to {label(query)}?</h4>
    <p>The selected position’s <strong>query</strong> is compared with <strong>keys</strong> at allowed positions. Each percentage tells us how much of that position’s <strong>value vector</strong> goes into the mixture.</p>
    <p>The largest recorded share in the full row is {percentage(maximum)} at {strongest.map(i=>`position ${partNumber(i)} (${label(i)})`).join(", ")}.
      These shares sum across all {width} possible source positions for this one query.</p>
    {dot !== undefined && <details className="tiny-detail"><summary>From this query and key to their score</summary>
      <p>Query at {partNumber(query)}: [{querySlice!.join(", ")}]. Key at {partNumber(selectedKey)}: [{keySlice!.join(", ")}].
        Matching products [{querySlice!.map((x,i)=>x*keySlice![i]!).join(", ")}] sum to {dot}.
        Divide by √{vectorWidth} to obtain {dot/Math.sqrt(vectorWidth)}. Scaling keeps wider dot products from growing merely because they contain more terms.</p>
      <p>Recorded scaled score {trace.forward?.scaled_scores?.values[query*width+selectedKey] ?? "unavailable"}.
        {blocked(query,selectedKey) ? " The recorded mask excludes this key. It takes no share of the value mixture." : blocked(query,selectedKey) === false ? " The recorded mask allows this key. Softmax compares the scaled score with all allowed keys." : " Mask evidence is unavailable."}
        Recorded share {row[selectedKey]}.</p></details>}
    <div className="tiny-actions">
      <button type="button" className="button" data-no-explain="paging" disabled={!pageFirst} onClick={() => select(query, pageFirst - 6)}>Earlier connections</button>
      <span>Positions {partNumber(pageFirst)}–{partNumber(Math.min(pageFirst + 6, width) - 1)} of {positionRange(width)}</span>
      <button type="button" className="button" data-no-explain="paging" disabled={pageFirst + 6 >= width} onClick={() => select(query, pageFirst + 6)}>Later connections</button>
    </div>
    <div className="tiny-scroll" tabIndex={0} role="region" aria-label="Attention connections">
      <svg viewBox={`0 0 ${svgWidth} 260`} role="group" aria-label={`Recorded attention from position ${partNumber(query)}; thicker lines mean larger proportions`} className="tiny-attention-links">
        <rect x={svgWidth / 2 - 100} y="4" width="200" height="48" rx="8"/>
        <text x={svgWidth / 2} y="25">Query · position {partNumber(query)}</text><text x={svgWidth / 2} y="43">{label(query)}</text>
        {linked.map(i => <g key={i} role="button" data-no-explain="selection" tabIndex={0} aria-label={`Follow connection from position ${partNumber(query)} to position ${partNumber(i)}: ${percentage(row[i] ?? 0)}`}
          onClick={() => select(query, i)} onKeyDown={event => {if (event.key === "Enter" || event.key === " ") {event.preventDefault(); select(query, i);}}}>
          <path d={`M ${svgWidth / 2} 53 C ${svgWidth / 2} 95, ${x(i)} 95, ${x(i)} 123`} fill="none" strokeWidth={Math.max(.5, 18 * (row[i] ?? 0))} opacity={row[i] ? .8 : .15}/>
          <rect x={x(i) - 40} y="124" width="80" height="58" rx="6" className={i === selectedKey ? "is-selected" : undefined}/>
          <text x={x(i)} y="141">{partNumber(i)} · Key / Value</text><text x={x(i)} y="160">{label(i).slice(0, 10)}</text>
          <text x={x(i)} y="177">{blocked(query, i) ? "Blocked" : percentage(row[i] ?? 0)}</text>
          <path d={`M ${x(i)} 183 L ${svgWidth / 2} 222`} fill="none" opacity={row[i] ? .4 : .1}/>
        </g>)}
        <rect x={svgWidth / 2 - 115} y="222" width="230" height="32" rx="6"/><text x={svgWidth / 2} y="243">Weighted mixture of value vectors</text>
      </svg>
    </div>
    <p className="tiny-note">{width > linked.length && <>Other positions together contribute {percentage(outside)}; use Earlier/Later connections to see them. </>}Recorded proportions for one head. Attention describes information mixing; it does not by itself explain the model’s reasoning. Select a cell below to follow another connection.</p>
    <div className="tiny-scroll" tabIndex={0} role="region" aria-label="Token attention percentages">
      <table className="tiny-attention-table"><caption>Rows: position gathering information. Columns: positions contributing information. × means blocked by the saved causal mask.</caption>
        <thead><tr><th>Reads ↓ / From →</th>{shown.map(i => <th key={i}>{partNumber(i)}<br/>{label(i)}</th>)}</tr></thead>
        <tbody>{shown.map(r => <tr key={r}>{<th>{partNumber(r)} {label(r)}</th>}{shown.map(c => <td key={c}>
          <button type="button" data-no-explain="selection" onClick={() => select(r, c)} aria-pressed={r === query && c === selectedKey}
            aria-label={`Position ${partNumber(r)} ${label(r)} from position ${partNumber(c)} ${label(c)}: ${blocked(r, c) ? "blocked" : percentage(tensor.values[r * width + c] ?? 0)}`}
            style={{ background: `color-mix(in srgb, var(--diagram-input) ${Math.round(12 + 62 * (tensor.values[r * width + c] ?? 0))}%, var(--surface-panel))` }}>
            {blocked(r, c) ? "×" : percentage(tensor.values[r * width + c] ?? 0)}
          </button></td>)}</tr>)}</tbody>
      </table>
    </div>
    {!mask && <p>Mask data was not saved; zero values alone do not tell us whether a position was blocked.</p>}
    {packed && vectorWidth > 0 && mixture && <details className="tiny-detail"><summary>How the percentages become one output number</summary>
      <Explained id="tiny.relations.value_column">{control => <label>Value-vector column <select {...control} value={feature} onChange={event => setFeature(Number(event.target.value))}>{Array.from({ length: vectorWidth }, (_, i) => <option key={i}>{i}</option>)}</select></label>}</Explained>
      <div className="tiny-scroll" tabIndex={0} role="region" aria-label="Attention weighted sum"><table>
        <thead><tr><th>Source position</th><th>Attention proportion</th><th>Value number</th><th>Contribution: multiply</th></tr></thead>
        <tbody>{shown.map(i => { const value = packed.values[i * vectorWidth * 3 + vectorWidth * 2 + feature]!; return <tr key={i} className={i === selectedKey ? "tiny-table__selected" : undefined}>
          <th>{partNumber(i)} {label(i)}</th><td>{row[i]}</td><td>{value}</td><td>{(row[i] ?? 0) * value}</td></tr>; })}</tbody>
      </table></div>
      <p>Add these contributions. Browser reconstruction: {row.reduce((sum, value, i) => sum + value * packed.values[i * vectorWidth * 3 + vectorWidth * 2 + feature]!, 0)}. Recorded mixture: {mixture.values[query * vectorWidth + feature]}. Small rounding differences are possible.</p>
    </details>}
  </section>;
}

const feedForwardArrays = ["mlp_input", "mlp_activation", "mlp_output"] as const;
export type FeedForwardArray = typeof feedForwardArrays[number];

export function FeedForwardRelationships({ trace, position, array, column, onSelect }: {
  trace: Trace; position: number; array?: string; column?: number;
  onSelect?: (array: FeedForwardArray, column: number) => void;
}) {
  const input = trace.forward?.mlp_input;
  const expanded = trace.forward?.mlp_activation;
  const output = trace.forward?.mlp_output;
  const [local, setLocal] = useState({ layer: 1, column: 0 });
  const captured = !!(input && expanded && output);
  const fc = trace.parameters["blocks.0.mlp.fc.weight"], projection = trace.parameters["blocks.0.mlp.proj.weight"];
  const savedShape = fc?.shape.length === 2 && projection?.shape.length === 2 && fc.shape[0] === projection.shape[1];
  if (!captured && !savedShape) return <p>The saved expansion and projection tables are unavailable, so this diagram cannot show verified dimensions.</p>;
  const widths = captured ? [input.shape.at(-1)!, expanded.shape.at(-1)!, output.shape.at(-1)!]
    : [fc!.shape[1]!, fc!.shape[0]!, projection!.shape[0]!];
  const arrays = [input, expanded, output];
  const selectedLayer = feedForwardArrays.findIndex(name => name === array);
  const selected = selectedLayer < 0 ? local : { layer: selectedLayer, column: Math.min(column ?? 0, widths[selectedLayer]! - 1) };
  function setSelected(next: {layer: number; column: number}) {
    setLocal(next);
    if (captured) onSelect?.(feedForwardArrays[next.layer]!, next.column);
  }
  const labels = ["Input", "After GELU", "Project back"];
  // Tiny presets are bounded; unknown wider captures retain exact arrays elsewhere.
  if (widths.some(width => !Number.isInteger(width) || width < 1 || width > 64)) return <p>The connection diagram needs verified dimensions between 1 and 64 values per layer. Use the array viewer for other saved shapes.</p>;
  const y = (layer: number, index: number) => 40 + (index + .5) * 400 / widths[layer]!;
  return <section className="tiny-relations" aria-label="Feed-forward network connections">
    <h4>Transform each position’s information: {widths.join(" → ")}</h4>
    <p>During a prediction, attention mixes information across text positions. This network then transforms each position separately, using the same current weights. Each circle is one numerical feature, not a word or a token. Select a circle to inspect {captured ? "its recorded value" : "its saved connections"}. Use arrow keys to move between dots.</p>
    <p className="tiny-note"><strong>The connections stay in the same places as the model trains.</strong> Highlighted lines touch the selected feature.
      {captured ? ` Its values come from position ${partNumber(position)} in the forward pass before update ${trace.step}.` :
        ` Its coefficients come from the weight tables saved at step ${trace.step}.`}</p>
    {!captured && <p>No sentence is flowing through this diagram. This save contains the weights and has no recorded input values.</p>}
    <svg viewBox="0 0 600 490" className="tiny-mlp-diagram" aria-label="Actual feed-forward dimensions and connections" role="group">
      {[0, 1].flatMap(layer => Array.from({ length: widths[layer]! }, (_, i) => Array.from({ length: widths[layer + 1]! }, (_, j) => <line key={`${layer}-${i}-${j}`} x1={70 + layer * 230} y1={y(layer, i)} x2={70 + (layer + 1) * 230} y2={y(layer + 1, j)} className={(selected.layer === layer + 1 && selected.column === j) || (selected.layer === layer && selected.column === i) ? "is-selected" : undefined}/>)))}
      {widths.map((width, layer) => <g key={layer}><text x={70 + layer * 230} y="18">{labels[layer]}</text><text x={70 + layer * 230} y="478">{width} values</text>
        {Array.from({ length: width }, (_, column) => <circle key={column} cx={70 + layer * 230} cy={y(layer, column)} r={width > 16 ? 5 : 9}
          role="button" data-no-explain="selection" tabIndex={selected.layer === layer && selected.column === column ? 0 : -1} data-layer={layer} data-column={column}
          aria-pressed={selected.layer === layer && selected.column === column} aria-label={`${labels[layer]} column ${column}: ${captured ? arrays[layer]!.values[position * width + column] : "no input value recorded"}`}
          onClick={() => setSelected({ layer, column })} onKeyDown={event => {
            if (event.key === "Enter" || event.key === " ") {event.preventDefault(); setSelected({ layer, column });}
            else if (["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"].includes(event.key)) {
              event.preventDefault();
              const nextLayer=Math.max(0,Math.min(2,layer+(event.key==="ArrowLeft" ? -1 : event.key==="ArrowRight" ? 1 : 0)));
              const nextColumn=Math.max(0,Math.min(widths[nextLayer]!-1,column+(event.key==="ArrowUp" ? -1 : event.key==="ArrowDown" ? 1 : 0)));
              setSelected({layer:nextLayer,column:nextColumn});
              event.currentTarget.ownerSVGElement?.querySelector<SVGElement>(`[data-layer="${nextLayer}"][data-column="${nextColumn}"]`)?.focus();
            }
          }}
          className={selected.layer === layer && selected.column === column ? "is-selected" : undefined}/>)}
      </g>)}
    </svg>
    <div className="tiny-cell-facts" aria-live="polite"><strong>{labels[selected.layer]} · column {selected.column}</strong>
      {captured ? <p>Position {partNumber(position)}: {arrays[selected.layer]!.values[position * widths[selected.layer]! + selected.column]}</p>
        : <p>Each line uses one saved weight to multiply an incoming value. The results are added, with a bias where present. GELU smoothly transforms each expanded number before the second projection.</p>}
      {captured && selected.layer === 1 && <p>Before GELU: {trace.forward?.mlp_pre_activation?.values[position * widths[1]! + selected.column] ?? "not recorded"} → after GELU: {expanded.values[position * widths[1]! + selected.column]}. GELU smoothly transforms each number; it is not an on/off switch.</p>}
    </div>
    {!captured && fc && projection && <>
      <p>Reading these weights does not change the model. Training adjusts them; a prediction uses them to calculate temporary values for the chosen input.</p>
      <TableScroll label="Saved coefficients for the selected feature"><table>
        <caption>Saved coefficients for the selected feature</caption>
        <thead><tr><th scope="col">From feature</th><th scope="col">To feature</th><th scope="col">Saved weight</th></tr></thead>
        <tbody>{Array.from({length:selected.layer === 0 ? widths[1]! : widths[selected.layer-1]!},(_,i)=>{
          const from=selected.layer === 0 ? selected.column : i, to=selected.layer === 0 ? i : selected.column;
          const weights=selected.layer === 2 ? projection : fc;
          return <tr key={i}><td>{from}</td><td>{to}</td><td>{weights.after[to*weights.shape[1]!+from] ?? "Unavailable"}</td></tr>;
        })}</tbody>
      </table></TableScroll>
      <p>Table: {selected.layer === 2 ? "blocks.0.mlp.proj.weight" : "blocks.0.mlp.fc.weight"}. Indices start at zero.
        {selected.layer > 0 && <> Bias for this output: {trace.parameters[selected.layer === 2 ? "blocks.0.mlp.proj.bias" : "blocks.0.mlp.fc.bias"]?.after[selected.column] ?? "not available"}.</>}
        {selected.layer === 1 && " The table lists incoming expansion connections only. These coefficients produce the value before GELU; GELU then transforms it. Select a Project back dot to inspect the outgoing projection weights."}</p>
    </>}
    {captured && selected.layer===1 && trace.forward?.mlp_pre_activation?.values[position*widths[1]!+selected.column] !== undefined &&
      <FunctionPlot kind="gelu" input={trace.forward.mlp_pre_activation.values[position*widths[1]!+selected.column]!} output={expanded.values[position*widths[1]!+selected.column]!}/>}
    {captured && selected.layer > 0 && <ActivationLesson trace={trace} name={selected.layer === 1 ? "mlp_pre_activation" : "mlp_output"} position={position} column={selected.column}/>}
  </section>;
}
