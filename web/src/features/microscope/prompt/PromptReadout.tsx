import { useId, useMemo, useState } from "react";
import { Explained } from "../../../components/ControlHelp";
import { Heatmap } from "../../../components/Heatmap";
import { Histogram } from "../../../components/Histogram";
import { TableScroll } from "../../../components/TableScroll";
import { TokenStrip, visibleText } from "../../../components/TokenStrip";
import type { ActivationVector, AttentionEvidence, EvidenceArm, Piece, PromptObservation } from "./promptApi";
import { describePiece, pieceKind, piecesForStrip } from "./promptPieces";
import { partNumber } from "../../../components/partNumbers";

const exact = (value: number) => Object.is(value, -0) ? "-0" : String(value);
const compact = (value: number) => Number(value.toPrecision(5)).toString();
const mass = (value: number) => `${compact(value * 100)}%`;
const attentionTick = (value: number) => `${Number((value * 100).toFixed(1))}%`;
const pageSize = 24;

export function ExactRows({ label, columns, rows, selected, choose }: {
  label: string; columns: string[]; rows: string[][]; selected?: number; choose?: (row: number) => void;
}) {
  const [page, setPage] = useState(Math.floor((selected ?? 0) / pageSize));
  const first = page * pageSize;
  return <div className="prompt-values">
    <TableScroll label={label}>
      <table className="data-table">
        <caption className="visually-hidden">{label}</caption>
        <thead><tr>{columns.map(column => <th key={column} scope="col">{column}</th>)}</tr></thead>
        <tbody>{rows.slice(first, first + pageSize).map(([index, ...cells], offset) => <tr key={index}>
          <th scope="row">{choose ? <button type="button" className="button button--small" data-no-explain="selection" aria-pressed={selected === first + offset}
            onClick={() => choose(first + offset)}>Key {index}</button> : index}</th>
          {cells.map((value, column) => <td key={columns[column + 1]}>{value}</td>)}
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {rows.length > pageSize && <div className="prompt-actions">
      <button className="button button--small" type="button" data-no-explain="paging" onClick={() => setPage(page - 1)} disabled={!page}>Previous values</button>
      <button className="button button--small" type="button" data-no-explain="paging" onClick={() => setPage(page + 1)}
        disabled={first + pageSize >= rows.length}>Next values</button>
      <span role="status">{first + 1}–{Math.min(rows.length, first + pageSize)} of {rows.length}</span>
    </div>}
  </div>;
}

function Embedding({ arm, position: inputPosition, label }: { arm: EvidenceArm; position: number; label?: string }) {
  const { token, position, combined } = arm.embedding;
  const rows = position ? [token, position, combined] : [token];
  return <details>
    <summary>{label && `${label} · `}Read the embedding for position {inputPosition}</summary>
    <p>The model takes the token's row from its learned lookup table. {position
      ? "It adds the row for this position. The three map rows show token, position and their combined values."
      : "This build uses the token row without a position table."}</p>
    <Heatmap label="Selected embedding features" values={rows}
      rowLabels={position ? ["Token lookup", "Position lookup", "Combined"] : ["Token lookup"]}
      colLabels={token.map((_, index) => `Feature ${index}`)} scale="diverging"
      drawLabels={false} strongest={0} rowHeight={22} formatValue={exact} />
    <ExactRows label="Exact embedding features" columns={position ? ["Feature", "Token", "Position", "Combined"] : ["Feature", "Token"]}
      rows={token.map((value, index) => [String(index), exact(value), ...(position ? [exact(position[index]!), exact(combined[index]!)] : [])])} />
  </details>;
}

/**
 * The softmax and loss for one ID, with this readout's own numbers, so a reader can check them by hand.
 * Probabilities come from the server's softmax (inspect/model_prompt_forward.py); training's loss for a
 * position is cross-entropy, −ln of the target's probability (model/gpt.py).
 */
function WorkedChance({ observation }: { observation: PromptObservation }) {
  const evidence = observation.primary.evidence;
  if (evidence.kind !== "prediction") return null;
  const { logits, probabilities } = evidence;
  const { ids, pieces, position } = observation.input;
  const next = position + 1 < ids.length ? pieces[position + 1] : undefined;
  const best = logits.reduce((top, value, id) => value > logits[top]! ? id : top, 0);
  const id = next?.id ?? best;
  const largest = logits[best]!;
  const shift = largest < 30 ? 0 : largest;
  const raised = Math.exp(logits[id]! - shift);
  const total = logits.reduce((sum, value) => sum + Math.exp(value - shift), 0);
  const chance = probabilities[id]!;
  const piece = <code>{visibleText((next ?? observation.candidates?.pieces.find(item => item.id === id))?.text ?? "")}</code>;
  const power = (value: number) => shift ? <>e<sup>{compact(value)} − {compact(shift)}</sup></> : <>e<sup>{compact(value)}</sup></>;
  return <div className="prompt-worked">
    <h4>Worked example with these numbers</h4>
    <p>{next ? <>In your text the piece after position {position} is {piece} (ID {id}).</>
      : <>Position {position} is the last one, so there is no real next piece here. Take the highest-scoring ID, {piece} (ID {id}).</>}
      {" "}Its score (logit) is {compact(logits[id]!)}. Softmax turns every score into a chance: raise e to the score, then divide
      {" "}by the same for all {logits.length} IDs added up.</p>
    <p className="prompt-worked__sum">{power(logits[id]!)} = {compact(raised)} · total over all IDs = {compact(total)} ·
      {" "}{compact(raised)} ÷ {compact(total)} = {mass(raised / total)}</p>
    {shift > 0 && <p>The largest score is taken away from every score first, which keeps the numbers small and leaves each chance the same.</p>}
    <p>{next ? "Cross-entropy, the loss training uses, scores this guess" : "If it were the real next piece, cross-entropy, the loss training uses, would score the guess"}
      {" "}as −ln({compact(chance)}) = <strong>{compact(-Math.log(chance))}</strong> nats of loss. A higher chance on the real next piece gives a smaller loss;
      {" "}a chance of 1 would give 0.</p>
  </div>;
}

function Predictions({ observation }: { observation: PromptObservation }) {
  const a = observation.primary.evidence;
  const b = observation.comparison?.evidence;
  const candidates = observation.candidates;
  const [showNumbers, setShowNumbers] = useState(false);
  const title = useId();
  if (a.kind !== "prediction" || !candidates || (b && b.kind !== "prediction")) return null;
  const maximum = Math.max(...candidates.ids.map(id => Math.max(a.probabilities[id]!, b?.probabilities[id] ?? 0))) || 1;
  return <section className="prompt-evidence" aria-labelledby={title}>
    <h3 id={title}>Scores and chances</h3>
    <p>The output projection gives one score for each of the {a.logits.length} vocabulary pieces.
      Softmax turns the whole row into probabilities for the next piece. Generation makes a choice in a separate action.</p>
    {!observation.primary.source.architecture.use_causal_mask && observation.input.position < observation.input.ids.length - 1 &&
      <p>With the mask off, these scores can use later positions in this input.</p>}
    <p>A full bar represents {mass(maximum)}, the largest shown probability.</p>
    <ul className="prompt-odds">
      {candidates.pieces.map(piece => <li key={piece.id}>
        <span>ID {piece.id} · <code>{visibleText(piece.text)}</code>{pieceKind(piece) && ` · ${pieceKind(piece)}`}</span>
        <div className="prompt-bars">
          <label><span>{b ? "A" : "Chance"} · {mass(a.probabilities[piece.id]!)}</span>
            <meter aria-label={`A probability for ID ${piece.id}`} min={0} max={maximum} value={a.probabilities[piece.id]!} /></label>
          {b && <label><span>B · {mass(b.probabilities[piece.id]!)}</span>
            <meter aria-label={`B probability for ID ${piece.id}`} min={0} max={maximum} value={b.probabilities[piece.id]!} /></label>}
        </div>
      </li>)}
    </ul>
    <p>Probability outside the shown IDs is {mass(candidates.primary_omitted_mass)}
      {candidates.comparison_omitted_mass !== null && ` for A and ${mass(candidates.comparison_omitted_mass)} for B`}.</p>
    <WorkedChance observation={observation} />
    <details>
      <summary>How the bars are ordered</summary>
      <p>Each saved model contributes its 12 most probable IDs, or its whole vocabulary if it has fewer. For each ID,
        the highest probability across the displayed models sets the order. A tie uses the highest raw score across the
        displayed models, then the lowest ID.</p>
    </details>
    <details onToggle={event => setShowNumbers(event.currentTarget.open)}>
      <summary>Read all vocabulary scores and chances</summary>
      {showNumbers && <ExactRows label="Complete vocabulary scores and probabilities"
        columns={b ? ["ID", "A score", "A probability", "B score", "B probability"] : ["ID", "Score", "Probability"]}
        rows={a.logits.map((value, index) => [String(index), exact(value), exact(a.probabilities[index]!),
          ...(b ? [exact(b.logits[index]!), exact(b.probabilities[index]!)] : [])])} />}
    </details>
  </section>;
}

function Connections({ row, query, pieces, visible, highlight, onSelect }: {
  row: number[]; query: number; pieces: Piece[]; visible: number; highlight: number | undefined; onSelect: (value: number) => void;
}) {
  const ranked = row.slice(0, visible).map((value, key) => ({ key, value }))
    .filter(({ value }) => value > 0).sort((a, b) => b.value - a.value || a.key - b.key);
  const shown = ranked.slice(0, 8);
  if (highlight !== undefined && highlight < visible && !shown.some(item => item.key === highlight)) {
    if (shown.length === 8) shown.pop();
    shown.push({ key: highlight, value: row[highlight]! });
  }
  const shownKeys = new Set(shown.map(({ key }) => key));
  const omitted = row.slice(0, visible).reduce((sum, value, key) => shownKeys.has(key) ? sum : sum + value, 0);
  return <div className="prompt-connections">
    <strong>Connections from query position {query} · {describePiece(pieces[query]!)}</strong>
    <svg viewBox="0 0 320 50" className="prompt-connections__lines" preserveAspectRatio="none" aria-hidden="true">
      {shown.map(({ key, value }, index) => <path key={key} d={`M160 2 Q160 20 ${(index + 0.5) * 320 / shown.length} 48`}
        fill="none" stroke="var(--accent)" strokeWidth={1 + 12 * value} strokeOpacity={highlight === key ? 1 : 0.45 + value / 2} />)}
    </svg>
    <div className="prompt-connections__keys" style={{ gridTemplateColumns: `repeat(${Math.max(1, shown.length)}, minmax(0, 1fr))` }}>
      {shown.map(({ key, value }) => {
        const description = `Key position ${key}: ${describePiece(pieces[key]!)}, weight ${exact(value)}`;
        return <button type="button" key={key} className="button button--small" data-no-explain="selection"
          aria-label={description} title={description} aria-pressed={highlight === key}
          onClick={() => onSelect(key)}><span>{key} · {visibleText(pieces[key]!.text)}</span><small>{mass(value)}</small></button>;
      })}
    </div>
    <p>{visible - shown.length} other visible keys carry {mass(omitted)} of this row's weight. The table includes every key.</p>
  </div>;
}

function PercentageMatrix({ data, pieces, label, query, selectedKey, choose }: {
  data: AttentionEvidence; pieces: Piece[]; label: string; query: number; selectedKey: number;
  choose: (query: number, key: number) => void;
}) {
  const size = 6;
  const positions = (centre: number) => {
    const first = Math.max(0, Math.min(centre - 2, pieces.length - size));
    return Array.from({ length: Math.min(size, pieces.length) }, (_, i) => first + i);
  };
  const queries = positions(query);
  const keys = positions(selectedKey);
  return <>
    <p>Read across a row to see how a token mixes information from other positions.
      Each percentage uses the full row. × marks a blocked connection.</p>
    <TableScroll label={`${label} attention percentages`}>
      <table className="data-table prompt-percentages">
        <caption>{label} attention percentages</caption>
        <thead><tr><th scope="col">Query ↓ / Key →</th>{keys.map(k => <th key={k} scope="col">{k} · {visibleText(pieces[k]!.text)}</th>)}</tr></thead>
        <tbody>{queries.map(q => <tr key={q}><th scope="row">{q} · {visibleText(pieces[q]!.text)}</th>
          {keys.map(k => {
            const blocked = k >= (data.visible_counts?.[q] ?? pieces.length);
            const value = blocked ? "×" : mass(data.weights[q]![k]!);
            return <td key={k}><button type="button" className="button button--small" data-no-explain="selection"
              aria-pressed={q === query && k === selectedKey}
              aria-label={`Query ${q} ${describePiece(pieces[q]!)}, key ${k} ${describePiece(pieces[k]!)}, ${blocked ? "blocked" : value}`}
              onClick={() => choose(q, k)}>{value}</button></td>;
          })}</tr>)}</tbody>
      </table>
    </TableScroll>
    {pieces.length > size && <p>Showing query positions {queries[0]}–{queries.at(-1)} and key positions {keys[0]}–{keys.at(-1)}
      {" "}of {pieces.length}. Choose another position in the full map or exact row to move the window.</p>}
  </>;
}

function AttentionArm({ data, label, query, pieces, highlight, onCell, onKey }: {
  data: AttentionEvidence; label: string; query: number; pieces: Piece[]; highlight?: number;
  onCell: (q: number, k: number) => void; onKey: (value: number) => void;
}) {
  const row = data.weights[query]!;
  const visible = data.visible_counts?.[query] ?? row.length;
  const labels = useMemo(() => pieces.map((piece, index) => `Position ${index}: ${describePiece(piece)}`), [pieces]);
  const select = onCell;
  return <div className="prompt-arm">
    <h4>{label}</h4>
    <PercentageMatrix data={data} label={label} pieces={pieces} query={query} selectedKey={highlight ?? query} choose={select} />
    <Heatmap label={`${label} attention weights`} values={data.weights}
      rowLabels={labels} colLabels={labels} selected={{ row: query, col: highlight }}
      isNone={data.visible_counts ? (q, key) => key >= data.visible_counts![q]! : undefined}
      noneLabel="Masked key" domain={[0, 1]} curve="sqrt" strongest={0} drawLabels={false}
      formatValue={exact} formatLegendValue={attentionTick}
      onSelect={cell => select(cell.row, cell.col)} />
    <p>Query {query} reads {visible} of {row.length} keys. Its row sum is {exact(data.row_sums[query]!)}.</p>
    {highlight !== undefined && <p role="status">Query {query} · {describePiece(pieces[query]!)}.
      Key {highlight} · {describePiece(pieces[highlight]!)}. Weight {exact(row[highlight]!)}
      {highlight >= visible && " · masked"}</p>}
    <Connections row={row} query={query} pieces={pieces} visible={visible} highlight={highlight} onSelect={onKey} />
    <details>
      <summary>Read the exact attention row</summary>
      <ExactRows key={`${query}-${Math.floor((highlight ?? 0) / pageSize)}`} selected={highlight} choose={onKey} label={`${label} exact attention row for query ${query}`}
        columns={["Key position", "Piece", "ID", "Weight", "Mask"]}
        rows={row.map((value, key) => [String(key), [visibleText(pieces[key]!.text), pieceKind(pieces[key]!)].filter(Boolean).join(" · "),
          String(pieces[key]!.id), exact(value), key < visible ? "Visible" : "Masked"])} />
    </details>
  </div>;
}

function Attention({ observation, query, onCell, selectedKey: key, setKey }: {
  observation: PromptObservation; query: number; onCell: (q: number, k: number) => void; selectedKey: number; setKey: (value: number) => void;
}) {
  const a = observation.primary.evidence;
  const b = observation.comparison?.evidence;
  const title = useId();
  if (a.kind !== "attention" || (b && b.kind !== "attention")) return null;
  return <section className="prompt-evidence" aria-labelledby={title}>
    <h3 id={title}>Attention weights</h3>
    <p>Layer {partNumber(a.layer)}, head {partNumber(a.head)}. Each row is a query, the position being updated.
      Each column is a key, a position that can contribute information to that update.
      {a.visible_counts ? " Each query can read itself and earlier positions." : " The mask is off. Queries can read later positions in this input."}</p>
    <p>The head uses the row as weights when mixing information from the available positions.
      Line width shows the same weight as the matrix cell. Dropout is inactive in this evaluation.</p>
    <p>Testing whether a piece changes the final prediction takes a separate experiment.</p>
    <div className="prompt-pair">
      <AttentionArm data={a} label={b ? "A" : "Saved step"} query={query} pieces={observation.input.pieces}
        highlight={key} onCell={onCell} onKey={setKey} />
      {b && <AttentionArm data={b} label="B" query={query} pieces={observation.input.pieces}
        highlight={key} onCell={onCell} onKey={setKey} />}
    </div>
  </section>;
}

const siteNames: Record<string, string> = {
  attention_norm_in: "Before attention normalisation", attention_norm_out: "After attention normalisation",
  mlp_norm_in: "Before MLP normalisation", mlp_norm_out: "After MLP normalisation",
  before_gelu: "MLP before GELU", after_gelu: "MLP after GELU",
};

function VectorReadout({ data, label, domain }: { data: ActivationVector; label: string; domain: [number, number] }) {
  const edges = data.histogram.edges;
  return <div className="prompt-arm">
    <h4>{label}</h4>
    <p>Full width {data.shape[0]}. Showing {data.values.length} features from index {data.first}.</p>
    <Heatmap label={`${label} signed values`} values={[data.values]} scale="diverging" domain={domain}
      colLabels={data.values.map((_, index) => `Feature ${data.first + index}`)}
      drawLabels={false} strongest={0} rowHeight={24} formatValue={exact} />
    <Histogram label={`${label} distribution of shown features`} histogram={{
      min: edges[0]!, max: edges.at(-1)!, counts: data.histogram.counts,
    }} />
    <details>
      <summary>Read exact feature values</summary>
      <ExactRows label={`${label} exact features`} columns={["Feature", "Value"]}
        rows={data.values.map((value, index) => [String(data.first + index), exact(value)])} />
    </details>
  </div>;
}

function activationSeries(arm: EvidenceArm): [string, ActivationVector][] {
  const e = arm.evidence;
  if (e.kind !== "activations") return [];
  return [
    ...e.blocks.map((vector, index): [string, ActivationVector] => [`Block ${partNumber(index)} output`, vector]),
    ...Object.entries(e.sites).map(([name, vector]): [string, ActivationVector] => [siteNames[name] ?? name, vector]),
    ["Final stream", e.final_stream], ["Input to the output projection", e.projection_input],
  ];
}

function Activations({ observation }: { observation: PromptObservation }) {
  const [site, setSite] = useState(0);
  const title = useId();
  const a = activationSeries(observation.primary);
  const b = observation.comparison ? activationSeries(observation.comparison) : [];
  const active = a[site];
  const other = b[site];
  if (!active) return null;
  const radius = Math.max(...active[1].values.map(Math.abs), ...(other?.[1].values ?? []).map(Math.abs)) || 1;
  const build = observation.primary.source.architecture;
  return <section className="prompt-evidence" aria-labelledby={title}>
    <h3 id={title}>Follow the selected token through the blocks</h3>
    <p>Each shown number is an activation calculated for this input. Training learns the saved weights that produce these values.
      {build.use_residual ? " The blocks add their updates to the stream." : " The blocks replace the stream as configured."}</p>
    {!build.use_mlp && <p>This build has no MLP. The trace shows the operations it actually used.</p>}
    {!build.use_layer_norm && <p>Layer normalisation is off. The final stream passes straight to the output projection.</p>}
    {(build.use_layer_norm || build.use_mlp) && <details>
      <summary>What changes the features here?</summary>
      {build.use_layer_norm && <p>Layer normalisation centres and scales the selected token's features, then applies
        a learned scale and shift. The before and after sites let you see that change.</p>}
      {build.use_mlp && <p>The MLP expands each token's features to four times the stream width. GELU changes each
        of those values, damping many negative values more than large positive ones. A learned projection then reduces
        the width back to the stream size.</p>}
    </details>}
    <Explained id="microscope.prompt.site">
      {control => <label className="field"><span className="field__label">Activation site</span>
        <select {...control} className="field__input" value={site} onChange={event => setSite(Number(event.target.value))}>
          {a.map(([name], index) => <option key={name} value={index}>{name}</option>)}
        </select>
      </label>}
    </Explained>
    <p>Each histogram describes the shown features on its own scale. The signed maps share their scale when comparing saved steps.</p>
    <div className="prompt-pair">
      <VectorReadout key={active[0]} data={active[1]} label={other ? `A · ${active[0]}` : active[0]} domain={[-radius, radius]} />
      {other && <VectorReadout key={`B-${other[0]}`} data={other[1]} label={`B · ${other[0]}`} domain={[-radius, radius]} />}
    </div>
  </section>;
}

export function PromptReadout({ observation, selected, onSelection, recalculate, sourceLabel = "A" }: {
  observation: PromptObservation; sourceLabel?: "A" | "B"; selected?: { query: number; key: number };
  onSelection?: (query: number, key: number) => void; recalculate?: (position: number) => void;
}) {
  const { input, primary, comparison } = observation;
  const [local, setLocal] = useState({ query: input.position, key: input.position });
  const { query, key } = selected ?? local;
  function select(q: number, k: number) {
    setLocal({ query: q, key: k });
    onSelection?.(q, k);
  }
  const strip = useMemo(() => piecesForStrip(input.pieces), [input.pieces]);
  const attention = primary.evidence.kind === "attention";
  return <div className="prompt-result">
    <p>Read {input.ids.length} tokens from position {input.first} in an input of {input.total}.
      {input.inspector_crop > 0 && ` The requested suffix dropped ${input.inspector_crop} tokens.`}</p>
    <p>Selected position {query} · input position {input.first + query} · ID {input.ids[query]}.</p>
    <TokenStrip tokens={input.pieces} selected={query} {...strip}
      onSelect={attention ? q => select(q, key) : undefined} explain="microscope.prompt.query" label="Retained input pieces" />
    {query !== input.position ? <><p>The lookup was calculated for position {input.position}.</p>
      {recalculate && <Explained action="microscope.prompt.recalculate">
        {control => <button {...control} className="button button--small" type="button" onClick={() => recalculate(query)}>{`Calculate position ${query} using these IDs`}</button>}
      </Explained>}
    </> : <><Embedding arm={primary} position={input.position} label={comparison ? "A" : undefined} />
    {comparison && <Embedding arm={comparison} position={input.position} label="B" />}</>}
    {primary.evidence.kind === "prediction" && <Predictions observation={observation} />}
    {attention && <Attention observation={observation} query={query} onCell={select} selectedKey={key} setKey={k => select(query, k)} />}
    {primary.evidence.kind === "activations" && <Activations observation={observation} />}
    <details>
      <summary>Saved source and evaluation</summary>
      <p>{sourceLabel} · saved step {primary.source.step}, revision <code>{primary.source.revision}</code></p>
      {comparison && <p>B · saved step {comparison.source.step}, revision <code>{comparison.source.revision}</code></p>}
      <p>Frozen vocabulary <code>{primary.source.tokeniser.sha256}</code></p>
      <p>CPU float32 evaluation with dropout inactive. Each model read the whole retained window without a cache.</p>
      <p>{comparison ? "A saved training dropout rate" : "Saved training dropout rate"} · {primary.source.architecture.dropout}.
        {comparison && ` B saved training dropout rate · ${comparison.source.architecture.dropout}.`}</p>
    </details>
  </div>;
}
