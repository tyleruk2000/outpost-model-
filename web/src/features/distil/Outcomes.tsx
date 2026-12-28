/**
 * Pieces the scoring and recorded sections share (phase 5): what a model kept, lost and copied of the teacher, as
 * overall counts through `PassRate`; a confusion matrix as a table with numbers in every cell, its twin as a list and
 * its commonest mistakes in words; what was lost outside the task; and the teacher's 20 tokens at one answer position.
 *
 * Counts only: none of these shows which test query a model got right or wrong, so nothing here could steer a
 * choice made on the test queries. Every sentence is written by `distilWords.ts` from the numbers it is given.
 */
import { Fragment, type ReactNode } from "react";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { partNumber } from "../../components/partNumbers";
import { TableScroll } from "../../components/TableScroll";
import type { Confusion, Rate, TokenView } from "./distilApi";
import { confusionColumns, confusionWords, type KeptCopiedLost, OF, tokenWords } from "./distilWords";

const Count = ({ right, total }: { right: number; total: number }) => <PassRate right={right} total={total} unit="cases" of={OF} />;

export interface OutcomeRow { name: string; here: KeptCopiedLost | null; recorded: KeptCopiedLost | null }

/**
 * Kept, lost and copied for each model, this computer's run beside the recorded one. `hereLabel` names the first
 * column ("This computer's run"); a column with no model in it is left out.
 */
export function KeptCopiedLostTable({ rows, hereLabel, recordedLabel, caption }: { rows: OutcomeRow[]; hereLabel: string | null; recordedLabel: string; caption: string }) {
  const here = hereLabel !== null && rows.some(row => row.here);
  const measures: { what: ReactNode; cell: (found: KeptCopiedLost) => ReactNode }[] = [
    { what: "Kept: right where the teacher was right", cell: found => <Count right={found.kept} total={found.teacherRight} /> },
    { what: "Lost: wrong where the teacher was right", cell: found => <Count right={found.lost} total={found.teacherRight} /> },
    { what: <>Copied: the teacher’s same wrong label, where the teacher was wrong</>, cell: found => <Count right={found.copied} total={found.teacherWrong} /> },
    { what: "Another wrong label, where the teacher was wrong", cell: found => <Count right={found.otherWrong} total={found.teacherWrong} /> },
    { what: "Right where the teacher was wrong", cell: found => <Count right={found.rightWhereWrong} total={found.teacherWrong} /> },
    { what: "Copied if its wrong answers there were spread evenly over the six wrong labels (worked out, not measured)",
      cell: found => found.expected === null ? "not worked out: fewer than 5 teacher errors" : found.expected.toFixed(1) },
  ];
  const columns = here ? 3 : 2;
  return <TableScroll label={caption}>
    <table className="data-table teaching-table">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">What</th>{here && <th scope="col">{hereLabel}</th>}<th scope="col">{recordedLabel}</th></tr></thead>
      <tbody>
        {rows.map(row => <Fragment key={row.name}>
          <tr><th scope="rowgroup" colSpan={columns} className="dl-rowgroup">{row.name}</th></tr>
          {measures.map((measure, index) => <tr key={index}>
            <th scope="row">{measure.what}</th>
            {here && <td>{row.here ? measure.cell(row.here) : "not scored here"}</td>}
            <td>{row.recorded ? measure.cell(row.recorded) : "not recorded"}</td>
          </tr>)}
        </Fragment>)}
      </tbody>
    </table>
  </TableScroll>;
}

/** The limit the phase 3 review stated, said beside every copied count. */
export function CopiedLimit({ rule }: { rule: KeptCopiedLost | null }) {
  return <p className="dl-caption">
    A copied count is not proof that a model learnt the teacher’s mistakes. The keyword rule learnt nothing from the teacher and still “copies” it
    {rule ? ` (${formatCount(rule.copied)} of ${formatCount(rule.teacherWrong)} here, against ${rule.expected === null ? "no worked-out figure" : rule.expected.toFixed(1)} if spread evenly)` : ""},
    because the rule and the teacher both say other when they do not know.
  </p>;
}

/**
 * One confusion matrix: rows are the hand labels, columns the label the model gave, a number in every cell. The
 * diagonal (its own label) is in bold and named in the header, so the table reads without colour. Its twin, a list
 * of where each label's queries went, is behind a disclosure, and its commonest mistakes are said in words.
 */
export function ConfusionMatrix({ matrix, name, caption }: { matrix: Confusion; name: string; caption: string }) {
  const columns = confusionColumns(matrix);
  const rows = Object.keys(matrix);
  const explained = `${caption}. Rows: the label the query was written with. Columns: the label it gave. Bold: its own label (right).`;
  // The table is wider than a phone, so a caption inside its scroll box would run past the box's edge: the words are
  // shown above the box, where they wrap, and kept as the table's caption for a screen reader (said once).
  return <figure className="dl-figure">
    <p className="dl-matrix-caption" aria-hidden="true">{explained}</p>
    <TableScroll label={caption}>
      <table className="data-table teaching-table dl-confusion dl-captioned">
        <caption className="visually-hidden">{explained}</caption>
        <thead><tr><th scope="col">Written as</th>{columns.map(label => <th key={label} scope="col">{label === "none" ? "no answer" : label}</th>)}<th scope="col">Of</th></tr></thead>
        <tbody>{rows.map(gold => {
          const row = matrix[gold]!;
          const total = Object.values(row).reduce((a, b) => a + b, 0);
          return <tr key={gold}>
            <th scope="row">{gold}</th>
            {columns.map(said => {
              const n = row[said] ?? 0;
              return said === gold
                ? <td key={said} className="dl-num dl-diagonal"><strong>{n}</strong><span className="visually-hidden"> right</span></td>
                : <td key={said} className="dl-num">{n}</td>;
            })}
            <td className="dl-num">{total}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <figcaption className="dl-caption">{confusionWords(matrix, name)}</figcaption>
    <details className="dl-details">
      <summary>The same counts as a list</summary>
      <ul>{rows.map(gold => {
        const row = matrix[gold]!;
        const given = Object.entries(row).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
        return <li key={gold}>Written as {gold}: {given.map(([said, n]) => `${said === "none" ? "no answer" : said} ${n}`).join(", ")}.</li>;
      })}</ul>
    </details>
  </figure>;
}

export interface OutsideRow { name: string; kinds: Record<string, { other: Rate; mean_top_probability: number | null }> | null }

const KIND_WORDS: Record<string, string> = { nonsense: "Nonsense strings", "not in library": "Searches outside the library" };

/**
 * What was lost outside the task: for each model, the share of nonsense strings and of searches the library does not
 * cover that it labelled other, and its mean top probability on them. A student can only give a label (by design).
 */
export function OutsideTable({ rows, caption }: { rows: OutsideRow[]; caption: string }) {
  const kinds = [...new Set(rows.flatMap(row => Object.keys(row.kinds ?? {})))].filter(kind => kind in KIND_WORDS);
  if (kinds.length === 0) return <p className="dl-caption">No outside-task strings were scored.</p>;
  return <TableScroll label={caption}>
    <table className="data-table teaching-table">
      <caption>{caption}</caption>
      <thead><tr><th scope="col">Model</th>{kinds.map(kind => <th key={kind} scope="col">{KIND_WORDS[kind]}: labelled other</th>)}
        {kinds.map(kind => <th key={`${kind}-p`} scope="col">{KIND_WORDS[kind]}: mean top probability</th>)}</tr></thead>
      <tbody>{rows.map(row => <tr key={row.name}>
        <th scope="row">{row.name}</th>
        {kinds.map(kind => <td key={kind}>{row.kinds?.[kind] ? <Count right={row.kinds[kind]!.other.k} total={row.kinds[kind]!.other.n} /> : "not scored"}</td>)}
        {kinds.map(kind => <td key={`${kind}-p`} className="dl-num">{row.kinds?.[kind]?.mean_top_probability == null ? "not read" : row.kinds[kind]!.mean_top_probability!.toFixed(2)}</td>)}
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

/** The kinds of outside string a result keeps for one model (`result.lost[id]`), or null when it has none. */
export function outsideOf(lost: Record<string, unknown> | undefined, id: string): OutsideRow["kinds"] {
  const entry = lost?.[id];
  if (!entry || typeof entry !== "object") return null;
  const kinds: NonNullable<OutsideRow["kinds"]> = {};
  for (const [kind, value] of Object.entries(entry as Record<string, unknown>)) {
    const found = value as { other?: Rate; mean_top_probability?: number | null } | null;
    if (found && typeof found === "object" && found.other && typeof found.other.k === "number") {
      kinds[kind] = { other: found.other, mean_top_probability: found.mean_top_probability ?? null };
    }
  }
  return Object.keys(kinds).length ? kinds : null;
}

/** A token as text a person can read: spaces shown, nothing printed raw that could be mistaken for markup. */
const shown = (text: string) => JSON.stringify(text);

/**
 * The teacher's 20 listed tokens at the position where the label's value starts, each with its probability and the
 * label the lab's read-out counted it for, then the seven sums and the unmatched mass. `source` says where it is
 * from (recorded, or this computer's set).
 */
export function TwentyTokens({ view, text, source }: { view: TokenView; text: string; source: string }) {
  const labels = Object.entries(view.distribution ?? {}).sort((a, b) => b[1] - a[1]);
  return <div className="dl-stack">
    <p><span className="dl-recorded-tag">{source}</span> The line: <q>{text}</q>. The teacher wrote <code>{view.content}</code>;{view.position === null
      ? <> no label could be found in its reply.</>
      : <> its label {view.label ?? "could not be read"} starts at token {partNumber(view.position)} of its reply, counted from 0.</>}</p>
    {/* Wider than a phone: the caption is shown above the scroll box, where it wraps, and kept hidden as the caption. */}
    <p className="dl-matrix-caption" aria-hidden="true">The teacher’s {view.tokens.length} likeliest tokens where the label starts, as Ollama reported them, and the label each was counted for</p>
    <TableScroll label={`The teacher's ${view.tokens.length} likeliest tokens at the label's position`}>
      <table className="data-table teaching-table dl-captioned">
        <caption className="visually-hidden">The teacher’s {view.tokens.length} likeliest tokens where the label starts, as Ollama reported them, and the label each was counted for</caption>
        <thead><tr><th scope="col">Token</th><th scope="col">Probability</th><th scope="col">Log-probability</th><th scope="col">Counted for</th></tr></thead>
        <tbody>{view.tokens.map((token, index) => <tr key={index}>
          <td><code>{shown(token.text)}</code></td>
          <td className="dl-num">{token.p < 0.0001 ? "under 0.0001" : token.p.toFixed(4)}</td>
          <td className="dl-num">{(token.logprob.toFixed(2) === "-0.00" ? "0.00" : token.logprob.toFixed(2))}</td>
          <td>{token.label ?? <span>no label (<GlossaryTerm term="Unmatched mass">unmatched</GlossaryTerm>)</span>}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <p>{tokenWords(view)}</p>
    <TableScroll label="The teacher's probability for each label, from these tokens">
      <table className="data-table teaching-table">
        <caption>Each label’s share after dividing by what landed on the labels (the soft target this line would train on)</caption>
        <thead><tr><th scope="col">Label</th><th scope="col">Summed from its tokens</th><th scope="col">Share</th></tr></thead>
        <tbody>{labels.map(([label, value]) => <tr key={label}>
          <th scope="row">{label}</th><td className="dl-num">{(view.raw[label] ?? 0).toFixed(4)}</td><td className="dl-num">{value.toFixed(4)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}
