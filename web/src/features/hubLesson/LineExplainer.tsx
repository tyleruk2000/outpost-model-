/**
 * One pinned example, a line at a time (Use a model from the Hub, step 2). The code is a
 * listbox: each code line, or small group of lines, is an option, grouped by the four
 * things such an example does (load, prepare, call, use), numbered as in the library's
 * own file. Choosing a line (click, or the arrow keys, Home and End while the code has
 * focus) shows its explanation beside the code, or below it on a narrow screen: why it
 * is there first, then what it does, what goes in and what comes out, and the file and
 * lines it was checked against. The focus stays on the code; a status line reads the
 * new line's "why" and "what" aloud.
 *
 * With `measured` (a run's tensors, from the child's `stages`), "What comes out" also
 * shows the shapes and number types the run recorded, marked with when. Without it, only
 * what the source says. An example the lab does not run says so and shows no shapes.
 */
import { Fragment, type KeyboardEvent, type ReactNode, useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import {
  type DisplayLine, type ExampleStep, type ExplainedLine, type GlossedWord, type PinnedExample, STEP_NAMES,
} from "../../content/hubLesson/displayLines";

export interface MeasuredTensor {
  shape: number[];
  dtype: string;
}

/** A stage as the child's reply records it (examples/hub_models/clipseg_segment.py `Stage`). */
export interface RecordedStage {
  name: string;
  shapes: Record<string, number[]>;
  dtypes: Record<string, string>;
}

/** The run's tensors by "<stage>.<name>", as the explanations' `measuredKeys` name them. */
export function measuredFromStages(stages: readonly RecordedStage[]): Record<string, MeasuredTensor> {
  const measured: Record<string, MeasuredTensor> = {};
  for (const stage of stages) {
    for (const [name, shape] of Object.entries(stage.shapes)) {
      const dtype = stage.dtypes[name];
      if (dtype !== undefined) measured[`${stage.name}.${name}`] = { shape, dtype };
    }
  }
  return measured;
}

const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Teaching text kept as strings: `backticks` become code, and each listed word is linked
 * to its glossary entry at its first use across `parts` (code is never linked).
 */
function proseParts(parts: readonly string[], terms: readonly GlossedWord[] = []): ReactNode[] {
  const used = new Set<string>();
  return parts.map((part, partIndex) => {
    const pieces = part.split(/(`[^`]*`)/);
    return <Fragment key={partIndex}>{pieces.map((piece, pieceIndex) => {
      if (piece.startsWith("`") && piece.endsWith("`") && piece.length > 1) return <code key={pieceIndex}>{piece.slice(1, -1)}</code>;
      const marks: { start: number; end: number; term: string }[] = [];
      for (const [word, term] of terms) {
        if (used.has(word)) continue;
        const found = new RegExp(`(?<![\\p{L}\\p{N}_-])${escape(word)}(?![\\p{L}\\p{N}_-])`, "iu").exec(piece);
        if (!found) continue;
        const start = found.index;
        const end = start + found[0].length;
        if (marks.some((mark) => start < mark.end && end > mark.start)) continue;
        marks.push({ start, end, term });
        used.add(word);
      }
      marks.sort((a, b) => a.start - b.start);
      const out: ReactNode[] = [];
      let at = 0;
      for (const mark of marks) {
        out.push(piece.slice(at, mark.start));
        out.push(<GlossaryTerm key={mark.start} term={mark.term}>{piece.slice(mark.start, mark.end)}</GlossaryTerm>);
        at = mark.end;
      }
      out.push(piece.slice(at));
      return <Fragment key={pieceIndex}>{out}</Fragment>;
    })}</Fragment>;
  });
}

/** Text with `backticks` shown as code, and no glossary links. */
export function CodeText({ text }: { text: string }) {
  return <>{proseParts([text])}</>;
}

/** Text with `backticks` shown as code and each listed word linked to the glossary at its first use. */
export function Prose({ text, terms }: { text: string; terms: readonly GlossedWord[] }) {
  return <>{proseParts([text], terms)}</>;
}

const range = ([first, last]: readonly [number, number]) => first === last ? `line ${first}` : `lines ${first} to ${last}`;
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** Teaching text as plain words, for the status line: backticks dropped. */
const plain = (text: string) => text.replace(/`([^`]*)`/g, "$1");

/** What the status line reads aloud when the choice changes. */
function announcement(explained: ExplainedLine): string {
  return explained.kind === "output"
    ? `${capital(range(explained.lines))}, printed by the library’s example. ${plain(explained.what)}`
    : `${capital(range(explained.lines))}. Why it is there: ${plain(explained.why)} What it does: ${plain(explained.what)}`;
}

function optionName(explained: ExplainedLine): string {
  const code = explained.text.split("\n").map((line) => line.trim()).join(" ");
  return explained.kind === "output"
    ? `${capital(range(explained.lines))}, printed by the library’s example: ${code}`
    : `${capital(range(explained.lines))}: ${code}`;
}

interface Row {
  line: DisplayLine;
  /** Index of the explanation this line belongs to, or null for a blank line. */
  at: number | null;
}

/** The display lines grouped by step, each line tied to its explanation. */
function stepGroups(example: PinnedExample): { step: ExampleStep; rows: Row[] }[] {
  const owner = new Map<number, number>();
  example.explanations.forEach((explained, index) => {
    for (let line = explained.lines[0]; line <= explained.lines[1]; line++) owner.set(line, index);
  });
  // A blank line stays in the step before it (or the first step, if the excerpt starts with one).
  const groups: { step: ExampleStep; rows: Row[] }[] = [{ step: example.explanations[0]!.step, rows: [] }];
  for (const line of example.display) {
    const at = owner.get(line.sourceLine) ?? null;
    const current = groups.at(-1)!;
    if (at !== null && example.explanations[at]!.step !== current.step) {
      groups.push({ step: example.explanations[at]!.step, rows: [{ line, at }] });
    } else {
      current.rows.push({ line, at });
    }
  }
  return groups;
}

const MOVES: Record<string, (here: number, last: number) => number> = {
  ArrowDown: (here, last) => Math.min(last, here + 1),
  ArrowUp: (here) => Math.max(0, here - 1),
  Home: () => 0,
  End: (_here, last) => last,
};

export function LineExplainer({ example, measured, measuredAt }: {
  example: PinnedExample;
  measured?: Record<string, MeasuredTensor>;
  /** When the measured run finished, as the page shows it ("14:02"). */
  measuredAt?: string;
}) {
  const id = useId();
  const [selected, setSelected] = useState(0);
  // Empty until the person chooses a line, so opening the step reads nothing out.
  const [said, setSaid] = useState("");
  const scrollOnChange = useRef(false);
  const explainedLine = useExplained("hubLesson.code.line");
  const optionId = (index: number) => `${id}-line-${index}`;
  const explained = example.explanations[selected]!;
  const last = example.explanations.length - 1;

  useLayoutEffect(() => {
    if (!scrollOnChange.current) return;
    scrollOnChange.current = false;
    document.getElementById(optionId(selected))?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  });

  const choose = (index: number) => {
    if (index === selected) return;
    setSelected(index);
    setSaid(announcement(example.explanations[index]!));
  };

  const keys = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      return;
    }
    const move = MOVES[event.key];
    if (!move) return;
    event.preventDefault();
    scrollOnChange.current = true;
    choose(move(selected, last));
  };

  const label = `${example.model}’s example, transformers ${example.tag}, ${example.path.split("/").at(-1)} lines ${example.firstLine} to ${example.lastLine}${example.notRun ? ", not run in the lab" : ""}`;
  const panelId = `${id}-panel`;

  return (
    <div className="line-explainer">
      <div className="line-explainer__code">
        <div
          className="line-explainer__list"
          role="listbox"
          aria-label={label}
          data-explain="hubLesson.code.line"
          aria-describedby={explainedLine.help.describedId}
          aria-activedescendant={optionId(selected)}
          aria-controls={panelId}
          tabIndex={0}
          onKeyDown={keys}
        >
          {stepGroups(example).map((group) => (
            <div key={group.step} role="group" aria-label={STEP_NAMES[group.step]} className="line-explainer__group">
              <p className="line-explainer__step" aria-hidden="true">{STEP_NAMES[group.step]}</p>
              {group.rows.reduce<{ at: number | null; lines: DisplayLine[] }[]>((runs, row) => {
                const previous = runs.at(-1);
                if (row.at !== null && previous?.at === row.at) previous.lines.push(row.line);
                else runs.push({ at: row.at, lines: [row.line] });
                return runs;
              }, []).map((run) => run.at === null
                ? <div key={run.lines[0]!.sourceLine} className="line-explainer__blank" aria-hidden="true">
                  <span className="line-explainer__number">{run.lines[0]!.sourceLine}</span>
                </div>
                : <LineOption
                  key={run.lines[0]!.sourceLine}
                  id={optionId(run.at)}
                  explained={example.explanations[run.at]!}
                  lines={run.lines}
                  selected={run.at === selected}
                  onChoose={() => choose(run.at!)}
                />)}
            </div>
          ))}
        </div>
        <ControlHelp {...explainedLine.help} />
      </div>
      <Explanation id={panelId} explained={explained} example={example} measured={measured} measuredAt={measuredAt} />
      <p role="status" className="visually-hidden">{said}</p>
    </div>
  );
}

function LineOption({ id, explained, lines, selected, onChoose }: {
  id: string;
  explained: ExplainedLine;
  lines: DisplayLine[];
  selected: boolean;
  onChoose: () => void;
}) {
  const output = explained.kind === "output";
  return (
    <div
      id={id}
      role="option"
      aria-selected={selected}
      aria-label={optionName(explained)}
      className={`line-explainer__option${selected ? " line-explainer__option--selected" : ""}${output ? " line-explainer__option--output" : ""}`}
      onClick={onChoose}
    >
      {output && <span className="line-explainer__printed">The library’s example prints this</span>}
      {lines.map((line) => (
        <span key={line.sourceLine} className="line-explainer__line">
          <span className="line-explainer__number">{line.sourceLine}</span>
          {output ? <samp className="line-explainer__text">{line.text}</samp> : <code className="line-explainer__text">{line.text}</code>}
        </span>
      ))}
    </div>
  );
}

function Explanation({ id, explained, example, measured, measuredAt }: {
  id: string;
  explained: ExplainedLine;
  example: PinnedExample;
  measured?: Record<string, MeasuredTensor>;
  measuredAt?: string;
}) {
  const titleId = `${id}-title`;
  const part = (name: string, body: ReactNode) => {
    const termId = `${id}-${name.replace(/\W+/g, "-").toLowerCase()}`;
    return <Fragment key={name}><dt id={termId}>{name}</dt><dd aria-labelledby={termId}>{body}</dd></Fragment>;
  };
  const shown = explained.kind === "code"
    ? proseParts([explained.why, explained.what, explained.goesIn, explained.comesOut], explained.terms)
    : proseParts([explained.what, explained.why], explained.terms);
  const run = explained.kind === "code" && measured
    ? (explained.measuredKeys ?? []).flatMap((key) => {
      const tensor = measured[key];
      return tensor ? [{ name: key.split(".").slice(1).join("."), ...tensor }] : [];
    })
    : [];

  return (
    <section id={id} className="line-explainer__panel" aria-labelledby={titleId}>
      <p className="line-explainer__where">{STEP_NAMES[explained.step]}</p>
      <h4 id={titleId}>Explanation of {range(explained.lines)}</h4>
      <pre className="line-explainer__quote"><code>{explained.text}</code></pre>
      <dl className="line-explainer__parts">
        {explained.kind === "code" ? <>
          {part("Why it is there", shown[0])}
          {part("What it does", shown[1])}
          {part("What goes in", shown[2])}
          {part("What comes out", <>
            {shown[3]}
            {run.length > 0 && <span className="line-explainer__measured">
              From your run at {measuredAt ?? "an unknown time"}:{" "}
              {run.map((tensor, index) => <Fragment key={tensor.name}>
                {index > 0 && "; "}<code>{tensor.name}</code> {tensor.dtype} [{tensor.shape.join(", ")}]
              </Fragment>)}.
            </span>}
            {example.notRun && <span className="line-explainer__not-run">Not run in the lab: shapes are not shown because the lab has not run it.</span>}
          </>)}
          {explained.seeInLab && part("Where the lab teaches this on its own model",
            <Link to={explained.seeInLab.href}>{explained.seeInLab.label}</Link>)}
        </> : <>
          {part("What this shows", shown[0])}
          {part("Why it is printed", shown[1])}
        </>}
        {part("Checked against", <span className="line-explainer__source"><CodeText text={explained.source} /></span>)}
      </dl>
    </section>
  );
}
