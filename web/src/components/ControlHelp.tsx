/**
 * The one way a control explains itself (lab-3uy): a short line that is always
 * visible and read with the control (`aria-describedby`), and the full explanation
 * one action away in a `ContextHelp` disclosure: what more and less does, the default
 * and why, the allowed values, the real-world name (linked to the glossary), the
 * measurement or why there is none, and where it takes effect in the code.
 *
 * The text comes from the controls registry (`content/controls`), by id. Opening the
 * help only shows text already in the page: it fetches nothing and changes nothing.
 *
 * Two shapes, the same output:
 * - `<Explained id="train.screen.kind">{control => <select {...control} … />}</Explained>`
 *   wraps a field (label and control) and puts the help after it.
 * - `useExplained` plus `<ControlHelp>` for a row that lays the help out itself
 *   (`features/train/SettingRow.tsx`).
 */

import { type ReactNode, useEffect, useId, useState } from "react";
import { Link } from "react-router";
import { explanationFor, type Explanation, type Measured } from "../content/controls";
import { guideHref } from "../features/guides/guideSlugs";
import { ContextHelp } from "./ContextHelp";
import { GlossaryTerm } from "./GlossaryTerm";
import "./ControlHelp.css";

/** The server's own text for a setting (a kind's `settings.fields` entry), where it has some. */
export interface ServerFieldText {
  label?: string | undefined;
  help?: string | null | undefined;
  too_low?: string | null | undefined;
  too_high?: string | null | undefined;
  look_for?: string | null | undefined;
  why?: string | null | undefined;
}

/** The attributes the control itself carries: the registry link and the short line. */
export type ExplainedControl =
  | { "data-explain": string; "aria-describedby": string }
  | { "data-action": string; "aria-describedby": string };

export interface ControlHelpProps {
  /** The registry id. */
  id: string;
  /** The id of the short line, which the control names in `aria-describedby`. */
  describedId: string;
  /** A live measurement, for an entry whose `measured` is `{ live }`. */
  live?: ReactNode;
  /** The server's field text, for an entry whose `measured` is `{ server }`, or a field with no entry. */
  server?: ServerFieldText | undefined;
}

/** Ids for one control: what the control spreads, and what `ControlHelp` takes. */
export function useExplained(id: string, as: "setting" | "action" = "setting") {
  const describedId = useId();
  const control: ExplainedControl = as === "action"
    ? { "data-action": id, "aria-describedby": describedId }
    : { "data-explain": id, "aria-describedby": describedId };
  return { control, help: { id, describedId } };
}

type ExplainedProps = (
  | { id: string; action?: never }
  | { action: string; id?: never }
) & Omit<ControlHelpProps, "id" | "describedId"> & {
  children: (control: ExplainedControl) => ReactNode;
};

/** A control (and its label) with its explanation after it. Spread `control` on the control itself. */
export function Explained({ id, action, live, server, children }: ExplainedProps) {
  const { control, help } = useExplained((id ?? action)!, action ? "action" : "setting");
  return <div className="explained">
    {children(control)}
    <ControlHelp {...help} live={live} server={server} />
  </div>;
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return <div><dt>{name}</dt><dd>{children}</dd></div>;
}

/**
 * The term, linked to its glossary entry. The glossary is loaded (from this app's own
 * files, never from outside) only when a help panel shows a term, so it is not part of
 * every screen's code. Until then, or for a term not yet in the glossary, it is plain text.
 */
function Term({ term }: { term: string }) {
  const [anchor, setAnchor] = useState<string>();
  useEffect(() => {
    let current = true;
    import("../features/guides/guideGlossary")
      .then(glossary => { if (current) setAnchor(glossary.glossaryAnchor(term)); })
      .catch(() => undefined);
    return () => { current = false; };
  }, [term]);
  return anchor ? <Link to={guideHref("docs/glossary.md", anchor)}>{term}</Link> : <>{term}</>;
}

function Measurement({ measured, live, server }: { measured: Measured; live: ReactNode; server: ServerFieldText | undefined }) {
  if ("recorded" in measured) {
    return <><p>{measured.recorded}</p><p className="control-help__where">Measured in {measured.where}.</p></>;
  }
  if ("live" in measured) return <>{live ?? <p>{measured.live}: not available yet.</p>}</>;
  const parts = measured.server.flatMap(part => server?.[part] ? [server[part]] : []);
  return <>
    {parts.length > 0 ? parts.map(text => <p key={text}>{text}</p>) : <p>The server's text for this setting is not available.</p>}
    <p className="control-help__where">From {measured.where}.</p>
  </>;
}

/** An entry that gives its own answer ("Yes, unless …", "Only if …", "It can: …") is shown as written; a bare destination gets "Yes:". */
function connectsOutAnswer(connectsOut: false | string) {
  if (!connectsOut) return "No. It stays on this computer.";
  return /^(Yes|No|Only|It)\b/.test(connectsOut) ? connectsOut : `Yes: ${connectsOut}`;
}

function Details({ entry, live, server }: { entry: Explanation; live: ReactNode; server: ServerFieldText | undefined }) {
  if (entry.kind === "action") {
    return <dl className="control-help__facts">
      {entry.technical && <Fact name="In detail">{entry.technical}</Fact>}
      <Fact name="Can it be undone?">{entry.undo}</Fact>
      <Fact name="Connects out">{connectsOutAnswer(entry.connectsOut)}</Fact>
      <Fact name="In the code"><code>{entry.source}</code></Fact>
    </dl>;
  }
  return <dl className="control-help__facts">
    {entry.choices
      ? entry.choices.map(([label, effect]) => <Fact key={label} name={label}>{effect}</Fact>)
      : <><Fact name="Higher">{entry.up}</Fact><Fact name="Lower">{entry.down}</Fact></>}
    <Fact name="Default"><strong>{entry.defaultValue}.</strong> {entry.defaultWhy}</Fact>
    <Fact name="Allowed values">{entry.range}</Fact>
    <Fact name="Real-world name">{entry.term === null ? entry.noTermReason : <Term term={entry.term} />}</Fact>
    {/* The server's field text mixes measurements with what it expects, so it is shown
        as what the server says, not under "Measured". */}
    {entry.measured
      ? <Fact name={"server" in entry.measured ? "The server says" : "Measured"}><Measurement measured={entry.measured} live={live} server={server} /></Fact>
      : <Fact name="Not measured">{entry.notMeasured}</Fact>}
    {entry.technical && <Fact name="Technical detail">{entry.technical}</Fact>}
    <Fact name="In the code"><code>{entry.source}</code></Fact>
  </dl>;
}

/** The visible line, with each of `terms` linked to the glossary at its first use (the text stays the same). */
function Linked({ text, terms }: { text: string; terms: readonly string[] | undefined }) {
  if (!terms?.length) return <>{text}</>;
  const lower = text.toLowerCase();
  const found = terms.flatMap(term => {
    const at = lower.indexOf(term.toLowerCase());
    return at < 0 ? [] : [{ term, at, end: at + term.length }];
  }).sort((a, b) => a.at - b.at)
    .filter((item, index, all) => index === 0 || item.at >= all[index - 1]!.end);
  const parts: ReactNode[] = [];
  let previous = 0;
  for (const { term, at, end } of found) {
    parts.push(text.slice(previous, at), <GlossaryTerm key={at} term={term}>{text.slice(at, end)}</GlossaryTerm>);
    previous = end;
  }
  parts.push(text.slice(previous));
  return <>{parts}</>;
}

/** The short line and the help disclosure for one control. */
export function ControlHelp({ id, describedId, live, server }: ControlHelpProps) {
  const entry = explanationFor(id);
  if (!entry) {
    // A server-defined field the registry does not know yet: show the server's own text.
    if (!server?.help) return null;
    return <div className="control-help" data-help-for={id}>
      <p className="control-help__short" id={describedId}>{server.help}</p>
      {(server.too_low || server.too_high) && <ContextHelp term={server.label ?? id}>
        <dl className="control-help__facts">
          {server.too_low && <Fact name="Too low">{server.too_low}</Fact>}
          {server.too_high && <Fact name="Too high">{server.too_high}</Fact>}
        </dl>
      </ContextHelp>}
    </div>;
  }
  return <div className="control-help" data-help-for={id}>
    <p className="control-help__short" id={describedId}><Linked text={entry.kind === "action" ? entry.does : entry.short} terms={entry.linkTerms} /></p>
    <ContextHelp term={entry.label}>
      <Details entry={entry} live={live} server={server} />
    </ContextHelp>
  </div>;
}
