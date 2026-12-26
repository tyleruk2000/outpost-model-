import { scaleLinear } from "d3-scale";
import { useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Merge, Token } from "../../api/types";
import { niceTicks } from "../../components/chart";
import { exactText, visibleText } from "../../components/TokenStrip";
import { Explained } from "../../components/ControlHelp";
import { BYTE_COUNT } from "../tokenisers/index.bpe";
import type { PairCount, TokeniserLessonResult, TrainingRound } from "./tokeniserLessonApi";
import { byteSpan, interval, pairPlaces, placeIds, type PositionedId, type SourceCharacter } from "./tokeniserLessonOrigin";
import { CharacterNumbers, LessonTokenStrip, OccurrenceSelect, SourceTrace } from "./TokeniserLessonTrace";

function RankedPairs({ pairs, selected, onSelect, vocabulary, merge }: {
  pairs: PairCount[]; selected: number; onSelect: (index: number) => void; vocabulary: Map<number, Token>; merge?: Merge;
}) {
  const labelOf = ({ left, right }: PairCount) => `${exactText(vocabulary.get(left)!.text)} + ${exactText(vocabulary.get(right)!.text)}`;
  const preview = pairs.slice(0, 6).map((_, i) => i);
  if (selected >= preview.length) preview.push(selected);
  if (!pairs.length) return <p>No neighbouring tokens to count in this frame.</p>;
  const highest = pairs[0]!.count;
  const width = scaleLinear().domain([0, highest]).range([0, 100]);
  return <>
    <div className="lesson-origin-pairs__axis"><span>Pair</span><span>Occurrences in the text</span></div>
    <div className="lesson-origin-pairs__scale" aria-hidden="true"><span>0</span><span>{highest}</span></div>
    <ol className="lesson-origin-pairs" aria-label="Most frequent neighbouring pairs">
      {preview.map(i => {
        const pair = pairs[i]!;
        return <li key={`${pair.left}-${pair.right}`}>
          <button type="button" className="lesson-origin-pair" data-no-explain="selection" onClick={() => onSelect(i)} aria-pressed={selected === i}
            aria-label={`Pair ${i + 1}, ${labelOf(pair)}, IDs ${pair.left} and ${pair.right}, count ${pair.count}${i === 0 && merge ? ", learned here" : ""}`}>
            <span className="lesson-origin-pair__label">
              <code>{labelOf(pair)}</code>
              <small>IDs {pair.left} + {pair.right}{i === 0 && merge ? " · Learned here" : i >= 6 ? ` · Rank ${i + 1}` : ""}</small>
            </span>
            <span className="lesson-origin-pair__measurement">
              <span className="lesson-origin-pair__track" aria-hidden="true"><i style={{ width: `${width(pair.count)}%` }} /></span>
              <strong className="num">{pair.count}</strong>
            </span>
          </button>
        </li>;
      })}
    </ol>
    {pairs.length > 6 ? <Explained id="learn.tokeniser.pair">
      {control => <>
        <label className="field lesson-origin-select">
          <span className="field__label">Choose a counted pair</span>
          <select {...control} className="field__input" value={selected} onChange={event => onSelect(Number(event.target.value))}>
            {pairs.map((pair, i) => <option key={i} value={i}>{i + 1}. {labelOf(pair)} · {pair.count}</option>)}
          </select>
        </label>
        <p className="tokeniser-lesson__hint">All {pairs.length} pairs counted at this step, highest count first.</p>
      </>}
    </Explained> : null}
  </>;
}

export function FittingChart({ values, selected, name, baseline, onStep }: {
  values: number[]; selected: number; name: string; baseline?: number; onStep: (index: number) => void;
}) {
  const title = useId();
  const description = useId();
  const left = 42, right = 302, top = 22, bottom = 112;
  const first = baseline ?? 0;
  const last = Math.max(first + 1, ...values);
  const x = scaleLinear().domain([0, Math.max(values.length - 1, 1)]).range([left, right]);
  const y = scaleLinear().domain([first, last]).range([bottom, top]);
  // Evenly spaced round ticks only (1, 2 or 5 × a power of ten): each point carries its
  // own value, so the axis need not repeat the first or last value at an uneven step.
  // The first point sits on the axis with its value printed above it; a tick there would print it twice.
  const labels = niceTicks(first, last, 2).filter(value => Number.isInteger(value) && value !== values[0]);
  return <figure className="lesson-origin-chart">
    <figcaption>{name}</figcaption>
    <div className="lesson-origin-chart__canvas">
    <svg viewBox="0 0 330 152" role="img" aria-labelledby={title} aria-describedby={description}>
      <title id={title}>{name}</title>
      <desc id={description}>{values.map((value, step) => `Step ${step}: ${value}.`).join(" ")}</desc>
      {labels.map(value => <g key={value}>
        <line className="lesson-origin-chart__grid" x1={left} y1={y(value)} x2={right} y2={y(value)} />
        <text className="lesson-origin-chart__tick" x={left - 5} y={y(value) + 3} textAnchor="end">{value}</text>
      </g>)}
      <line className="lesson-origin-chart__cursor" x1={x(selected)} x2={x(selected)} y1={top - 8} y2={bottom} />
      <polyline className="lesson-origin-chart__trend" points={values.map((value, step) => `${x(step)},${y(value)}`).join(" ")} />
      {values.map((value, step) => <g key={step} data-selected={step === selected ? "" : undefined}>
        <circle cx={x(step)} cy={y(value)} r={step === selected ? 5 : 3} />
        <text className="lesson-origin-chart__number" x={x(step)} y={y(value) - 9} textAnchor="middle">{value}</text>
        <text x={x(step)} y={bottom + 14} textAnchor="middle">{step}</text>
      </g>)}
      <text className="lesson-origin-chart__axis-label" x={(left + right) / 2} y={bottom + 34} textAnchor="middle">Fitting step</text>
    </svg>
    <div className="lesson-origin-chart__hit-targets" role="group" aria-label={`Jump to a step on ${name.toLowerCase()}`}>
      {values.map((value, step) => <button type="button" data-no-explain="view" key={step} aria-current={step === selected ? "step" : undefined}
        aria-label={`Step ${step}, ${value} ${name.toLowerCase()}`}
        style={{ left: `${x(step) / 330 * 100}%`, top: `${y(value) / 152 * 100}%` }} onClick={() => onStep(step)} />)}
    </div>
    </div>
    {baseline === undefined
      ? <p className="tokeniser-lesson__hint">All occurrences in this practice text.</p>
      : <p className="tokeniser-lesson__hint">{baseline} starting bytes plus the joins learned so far.</p>}
  </figure>;
}

/**
 * The join diagram's frame. On a phone the diagram is wider than the screen and scrolls
 * inside this frame; scroll bars that only show while scrolling give no sign of that,
 * so while it is wider a line under it says so (measured, as TableScroll does).
 */
function JoinScroll({ pieces, children }: { pieces: number; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [overflows, setOverflows] = useState(false);
  useLayoutEffect(() => {
    const box = ref.current;
    if (!box) return;
    // A pixel of slack: sub-pixel widths can leave scrollWidth one above clientWidth.
    const measure = () => setOverflows(box.scrollWidth > box.clientWidth + 1);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    for (const child of box.children) observer.observe(child);
    return () => observer.disconnect();
  }, []);
  return <>
    <div ref={ref} className="lesson-origin-scroll" role="region" aria-label="Scrollable group join diagram" tabIndex={0}>
      {children}
    </div>
    {overflows && <p className="tokeniser-lesson__hint lesson-origin-join__more">The diagram is wider than this screen: scroll it sideways, or tab to it and use the arrow keys, to see all {pieces} tokens before the join.</p>}
  </>;
}

function GroupJoin({ before, after, occurrence, vocabulary, merge, byteVocabulary }: {
  before: PositionedId[]; after?: PositionedId[]; occurrence: number; vocabulary: Map<number, Token>; merge?: Merge; byteVocabulary: Uint8Array[];
}) {
  if (!after || !merge) return <div className="lesson-origin-panel">
    <h5>Tokens in the selected group</h5>
    <LessonTokenStrip tokens={before.map(piece => vocabulary.get(piece.id)!)} byteVocabulary={byteVocabulary} label="Tokens at the final fitting step" />
  </div>;
  const cell = 78;
  const width = Math.max(220, before.length * cell);
  const centre = (i: number) => width / 2 + (i - (before.length - 1) / 2) * cell;
  const parents = after.map(piece => ({ piece, inputs: [] as number[] }));
  let target = 0;
  for (let i = 0; i < before.length; i++) {
    if (before[i]!.start === parents[target]!.piece.end) target++;
    parents[target]!.inputs.push(i);
  }
  const centreAfter = (inputs: number[]) => (centre(inputs[0]!) + centre(inputs.at(-1)!)) / 2;
  const box = ({ id, start, end }: PositionedId, x: number, y: number, joined: boolean) => {
    const text = vocabulary.get(id)!.text;
    return <li key={start} className="lesson-origin-join__piece" data-joined={joined ? "" : undefined}
      title={`${exactText(text)} · ID ${id} · bytes ${interval({ start, end })}`} style={{ left: x, top: y }}>
      <span>{visibleText(text)}</span><code>ID {id}</code>
    </li>;
  };
  return <section className="lesson-origin-panel" aria-label="Before and after the winning join">
    <h5>Before and after the winning join</h5>
    <p className="tokeniser-lesson__hint">Read top to bottom. One line keeps a token; two lines meet where tokens joined.</p>
    <div className="lesson-origin-join__layout">
      <div className="lesson-origin-join__labels" aria-hidden="true"><span>Before</span><span>After</span></div>
      <JoinScroll pieces={before.length}>
        <div className="lesson-origin-join" style={{ width }}>
          <svg width={width} height="116" aria-hidden="true">
            {parents.flatMap(({ inputs }) => inputs.map(i => <path key={i} data-joined={inputs.length > 1 ? "" : undefined}
              d={`M ${centre(i)} 33 C ${centre(i)} 59, ${centreAfter(inputs)} 59, ${centreAfter(inputs)} 84`} />))}
          </svg>
          <ol aria-label={`Before the join in source occurrence ${occurrence + 1}`}>{before.map((piece, i) => box(piece, centre(i), 27, false))}</ol>
          <ol aria-label={`After the join in source occurrence ${occurrence + 1}`}>{parents.map(({ piece, inputs }) => box(piece, centreAfter(inputs), 88, inputs.length > 1))}</ol>
        </div>
      </JoinScroll>
    </div>
    <details>
      <summary>Read the group’s IDs and joins</summary>
      <p>Before <code>{before.map(piece => piece.id).join(", ")}</code></p>
      <p>After <code>{after.map(piece => piece.id).join(", ")}</code></p>
      {parents.some(parent => parent.inputs.length > 1)
        ? <ul className="lesson-origin-list">{parents.filter(parent => parent.inputs.length > 1).map(({ piece, inputs }) =>
          <li key={piece.start}>IDs <code>{inputs.map(i => before[i]!.id).join(" + ")}</code> became ID <code>{piece.id}</code> at bytes <code>{interval(piece)}</code>.</li>)}</ul>
        : <p>This occurrence kept every token because the rule’s exact pair is absent here.</p>}
    </details>
  </section>;
}

export function FittingReplay({ result, characters, frames, step, onStep, editor, byteVocabulary, showRule = false }: {
  result: TokeniserLessonResult; characters: SourceCharacter[]; frames: TrainingRound[]; step: number;
  onStep: (index: number) => void; editor: ReactNode; byteVocabulary: Uint8Array[]; showRule?: boolean;
}) {
  const initialSelection = { step, showRule, pair: 0, occurrence: undefined as number | undefined };
  const [selections, setSelections] = useState(initialSelection);
  // Start each stage with the winning pair, while keeping the slider mounted for focus.
  if (selections.showRule !== showRule) setSelections(initialSelection);
  const selected = selections.step === step && selections.showRule === showRule ? selections : initialSelection;
  const vocabulary = new Map(result.vocabulary.bpe.map(token => [token.id, token]));
  const frame = frames[step]!;
  const merge = result.merges[step];
  const capped = result.outcome === "merge_limit" && step === frames.length - 1;
  const candidate = frame.pairs[selected.pair];
  const occurrences = result.source_occurrences;
  const placed = frame.chunks.map(group => placeIds(group.ids, byteVocabulary));
  const localMatches = placed.map(pieces => candidate ? pairPlaces(pieces, candidate) : []);
  const occurrenceIndex = selected.occurrence ?? Math.max(0, occurrences.findIndex(occurrence => localMatches[occurrence.group_index]!.length));
  const occurrence = occurrences[occurrenceIndex]!;
  const group = occurrence.group_index;
  const matches = occurrences.map(source => localMatches[source.group_index]!.map(span => ({
    start: source.byte_start + span.start, end: source.byte_start + span.end,
  })));
  const before = placeIds(frame.chunks[group]!.ids, byteVocabulary, occurrence.byte_start);
  const next = frames[step + 1];
  const description = step === frames.length - 1 ? `Step ${step} · final tokens` : step === 0 ? "Step 0 · before any joins" : `Step ${step} · after ${step} ${step === 1 ? "join rule" : "join rules"}`;
  const char = characters[occurrence.char_start]!;
  const charId = result.vocabulary.char.find(token => token.id > 0 && token.text === char.text)!.id;

  return <>
    <section className="lesson-origin-step" aria-label="Replay the recorded fitting steps">
      <Explained id="learn.tokeniser.fitting_step">
        {control => <label className="lesson-origin-step__label"><strong>Fitting step</strong><span className="num" aria-live="polite">{description}</span>
          <input {...control} type="range" aria-label="Fitting step" min={0} max={frames.length - 1} value={step}
            aria-valuemin={0} aria-valuemax={frames.length - 1} aria-valuetext={description} disabled={frames.length === 1}
            onChange={event => onStep(Number(event.target.value))} />
        </label>}
      </Explained>
      <div className="tokeniser-lesson__actions">
        <button type="button" className="button" data-no-explain="view" disabled={step === 0} onClick={() => onStep(step - 1)}>Previous fitting step</button>
        <button type="button" className="button" data-no-explain="view" disabled={!next} onClick={() => onStep(step + 1)}>Next fitting step</button>
      </div>
    </section>
    <div className="lesson-origin-columns">
      <section className="lesson-origin-panel" aria-label="Find the groups in the practice text">
        <h5>Find the groups in the practice text</h5>
        <SourceTrace characters={characters} occurrences={occurrences} selected={occurrenceIndex} highlights={matches.flat()} label="Recorded practice text" />
        <OccurrenceSelect characters={characters} occurrences={occurrences} index={occurrenceIndex}
          onChange={index => setSelections({ ...selected, occurrence: index })} />
        <p className="tokeniser-lesson__hint">Group {group + 1} · characters <code>{interval({ start: occurrence.char_start, end: occurrence.char_end })}</code> · bytes <code>{interval(byteSpan(occurrence))}</code></p>
        <CharacterNumbers character={char} characterId={charId} />
        {editor}
      </section>
      <section className="lesson-origin-panel" aria-label="Count the neighbours">
        <h5>Count the neighbours</h5>
        {capped ? <p>These are the actual final tokens. The lesson stopped after six joins, before recording another round of counts.</p> : <>
          {frame.pairs.length ? <p className="tokeniser-lesson__hint">Choose a bar to see the bytes that contributed to its count.</p> : null}
          <RankedPairs pairs={frame.pairs} selected={selected.pair} vocabulary={vocabulary} merge={merge}
            onSelect={pair => setSelections({ ...initialSelection, pair })} />
        </>}
        {candidate ? <div className="lesson-origin-node-readout" aria-live="polite">
          <p><strong>{candidate.count}</strong> {candidate.count === 1 ? "match" : "matches"} across the practice text.</p>
          {merge && selected.pair === 0 ? <p>This pair became the rule for this step.</p>
            : <p>This pair was counted but not made into a rule at this step.</p>}
          <p className="tokeniser-lesson__hint">In group {group + 1}, {localMatches[group]!.length} {localMatches[group]!.length === 1 ? "match" : "matches"} × {frame.chunks[group]!.occurrences} {frame.chunks[group]!.occurrences === 1 ? "copy" : "copies"} = {localMatches[group]!.length * frame.chunks[group]!.occurrences} towards the count.</p>
          {matches[occurrenceIndex]!.length ? <>
            <p className="tokeniser-lesson__hint">Exact bytes in this occurrence</p>
            <ul className="lesson-origin-ranges" aria-label="Exact pair byte ranges">
              {matches[occurrenceIndex]!.map(span => <li key={span.start}><code>{interval(span)}</code></li>)}
            </ul>
          </> : null}
        </div> : null}
        {candidate ? <details>
          <summary>Follow each group’s contribution</summary>
          <ol className="lesson-origin-list">
            {frame.chunks.map(({ occurrences: copies }, i) => {
              const count = localMatches[i]!.length;
              if (!count) return null;
              const first = occurrences.findIndex(occurrence => occurrence.group_index === i);
              const source = occurrences[first]!;
              const label = characters.slice(source.char_start, source.char_end).map(char => char.text).join("");
              return <li key={i}><button className="button lesson-origin-contribution" type="button" data-no-explain="selection" onClick={() => setSelections({ ...selected, occurrence: first })}>
                <span>Group {i + 1} · <code>{exactText(label)}</code> · {count} × {copies} = {count * copies}</span>
              </button></li>;
            })}
          </ol>
          <p>Adding those contributions gives <strong>{candidate.count}</strong>.</p>
        </details> : null}
        {merge ? <p className="tokeniser-lesson__hint">Highest count wins. For a tie, choose the smaller left ID, then the smaller right ID.</p>
          : !capped ? <p>No pair occurs twice. Fitting stops here.</p> : null}
      </section>
    </div>
    {merge && (showRule || frame.replacements < merge.count) ? <div className="lesson-origin-node-readout">
      <p>Rule {merge.index + 1} · IDs <code>{merge.left.id} + {merge.right.id}</code> join and receive the next free ID <code>{BYTE_COUNT} + {merge.index} = {merge.new.id}</code>.</p>
      <LessonTokenStrip tokens={[merge.new]} byteVocabulary={byteVocabulary} label="Token after the merge" />
      <p>Counted <strong>{merge.count}</strong> pairs across the text. Made <strong>{frame.replacements}</strong> {frame.replacements === 1 ? "join" : "joins"}.</p>
      {frame.replacements < merge.count ? <p>Some counted pairs overlap. The join moves left to right and uses each old token once.</p> : null}
    </div> : null}
    <GroupJoin before={before} after={next ? placeIds(next.chunks[group]!.ids, byteVocabulary, occurrence.byte_start) : undefined}
      occurrence={occurrenceIndex} vocabulary={vocabulary} byteVocabulary={byteVocabulary} merge={merge} />
    <div className="lesson-origin-columns">
      <FittingChart values={frames.map(frame => frame.chunks.reduce((total, chunk) => total + chunk.ids.length * chunk.occurrences, 0))}
        selected={step} name="Tokens in the practice text" onStep={onStep} />
      <FittingChart values={frames.map((_, i) => BYTE_COUNT + i)} baseline={BYTE_COUNT} selected={step} name="Byte-pair vocabulary entries" onStep={onStep} />
    </div>
    <details>
      <summary>See how the source groups and counts work</summary>
      <p>The trainer’s group can start with one space. It counts neighbours inside a group and never across its edge. The same group can occur many times, so every matched pair in that group contributes once per copy.</p>
      <p>Byte positions start at zero. A range such as <code>[3, 5)</code> includes byte 3 and byte 4. When a match covers only some of a character’s bytes, the source highlights the character and the ranges show the exact bytes counted.</p>
      <p>The token chart counts tokens across the whole practice text. Each join replaces two tokens with one wherever it applies. The vocabulary chart counts available IDs, including all {BYTE_COUNT} starting bytes, even if this text uses only a few of them.</p>
    </details>
  </>;
}
