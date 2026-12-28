/**
 * Section 1 of the evaluation lesson: the test set. Open the shipped garden set or make one
 * from a template, then read, edit, add, delete or generate cases. Nothing here contacts a
 * model: every change is checked by the server (`cases.check`) and kept whole, or refused
 * with every broken rule named.
 */
import { useMutation, useQueryClient, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { LOOKS_ARE_THIS_SETS } from "./evaluationWords";
import { changeSet, generate, makeGarden, makeGenerated, type Case, type CaseSet, type Overview, type Part, type SetSummary } from "./evaluationApi";

const PART_WORDS: Record<Part, string> = { tuning: "tuning", "held-out": "held-out" };

/** The next free id of a part: `t041` after `t040`. */
function nextId(cases: Case[], part: Part): string {
  const prefix = part === "tuning" ? "t" : "h";
  const used = new Set(cases.map(c => c.id));
  let n = Math.max(0, ...cases.map(c => /^([th])(\d+)$/.exec(c.id)).filter(m => m?.[1] === prefix).map(m => Number(m![2])));
  let id: string;
  do { n += 1; id = `${prefix}${String(n).padStart(3, "0")}`; } while (used.has(id));
  return id;
}

function useSetChanged() {
  const client = useQueryClient();
  return (set: CaseSet) => {
    client.setQueryData(["evaluation", "set", set.id], set);
    void client.invalidateQueries({ queryKey: ["evaluation"] });
  };
}

function MakeSet({ overview, onMade }: { overview: Overview; onMade: (set: CaseSet) => void }) {
  const changed = useSetChanged();
  const garden = useMutation({ mutationFn: makeGarden, onSuccess: set => { changed(set); onMade(set); } });
  const [form, setForm] = useState({ name: "My garden cases", template: overview.templates[0] ?? "", seed: 3, count: 20, held_out_count: 20, held_out_seed: 4 });
  const made = useMutation({ mutationFn: () => makeGenerated(form), onSuccess: set => { changed(set); onMade(set); } });
  const hasGarden = overview.sets.some(entry => entry.id === "garden" || entry.id.startsWith("garden-"));
  const full = overview.sets.length >= overview.limits.max_sets;
  const number = (name: "seed" | "count" | "held_out_count" | "held_out_seed") => ({
    value: form[name], onChange: (event: { target: { value: string } }) => setForm({ ...form, [name]: Number(event.target.value) }),
  });
  return <div className="ev-part">
    {full && <p role="status">The lab keeps at most {overview.limits.max_sets} sets. Delete one on <Link to="/storage">Storage</Link> to make another.</p>}
    {!hasGarden && <div className="ev-part">
      <p>The garden set is the lesson’s own: 40 tuning and 100 held-out watering problems drawn by the lab’s generator with fixed seeds, so it is the same on every computer, each with its answer worked out in code.</p>
      <div className="ev-actions">
        <Explained action="evaluation.cases.open_garden">{control => <button {...control} type="button" className="button button--primary" disabled={garden.isPending || full} onClick={() => garden.mutate()}>Open the garden set</button>}</Explained>
      </div>
      {garden.isPending && <Loading label="Making the garden set" />}
      {garden.isError && <ErrorState error={garden.error} retry={() => garden.mutate()} />}
    </div>}
    <details className="ev-details">
      <summary>Make a set from a template</summary>
      <div className="ev-part">
        <p>The generator draws the numbers of each question from the seed and works out the answer in code. Every answer is a whole number, none is a number written in its question, and a question the set already asks is drawn again.</p>
        <div className="ev-fields">
          <Explained id="evaluation.cases.new_name">{control => <label>Name<input {...control} type="text" maxLength={80} value={form.name} onChange={event => setForm({ ...form, name: event.target.value })} /></label>}</Explained>
          <Explained id="evaluation.cases.new_template">{control => <label>Template<select {...control} value={form.template} onChange={event => setForm({ ...form, template: event.target.value })}>
            {overview.templates.map(id => <option key={id} value={id}>{id}</option>)}
          </select></label>}</Explained>
          <Explained id="evaluation.cases.new_seed">{control => <label>Seed<input {...control} type="number" min={0} {...number("seed")} /></label>}</Explained>
          <Explained id="evaluation.cases.new_count">{control => <label>Tuning cases<input {...control} type="number" min={1} max={overview.limits.max_cases} {...number("count")} /></label>}</Explained>
          <Explained id="evaluation.cases.new_held_out_count">{control => <label>Held-out cases<input {...control} type="number" min={0} max={overview.limits.max_cases} {...number("held_out_count")} /></label>}</Explained>
          <Explained id="evaluation.cases.new_held_out_seed">{control => <label>Held-out seed<input {...control} type="number" min={0} {...number("held_out_seed")} /></label>}</Explained>
        </div>
        <div className="ev-actions">
          <Explained action="evaluation.cases.make_set">{control => <button {...control} type="button" className="button" disabled={made.isPending || full} onClick={() => made.mutate()}>Make the set</button>}</Explained>
        </div>
        {made.isPending && <Loading label="Drawing the cases" />}
        {made.isError && <ErrorState error={made.error} />}
      </div>
    </details>
  </div>;
}

/** One case's fields, edited; Save keeps the whole set, checked by the server. */
function CaseEditor({ set, editing, onDone }: { set: CaseSet; editing: Case; onDone: (message: string) => void }) {
  const changed = useSetChanged();
  const isNew = !set.cases.some(c => c.id === editing.id);
  const [draft, setDraft] = useState({ question: editing.question, expected: String(editing.expected), kind: editing.kind, part: editing.part });
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [editing.id]);
  const asCase = (): Case => {
    const number = Number(draft.expected);
    const expected = draft.kind === "number" && draft.expected.trim() !== "" && Number.isFinite(number) ? number : draft.expected;
    const id = isNew ? nextId(set.cases, draft.part) : editing.id;
    return { id, question: draft.question, expected, kind: draft.kind, part: draft.part };
  };
  const save = useMutation({
    mutationFn: () => {
      const next = asCase();
      return changeSet({ ...set, cases: isNew ? [...set.cases, next] : set.cases.map(c => c.id === editing.id ? next : c) });
    },
    onSuccess: kept => { changed(kept); onDone(isNew ? "Added the case." : `Saved case ${editing.id}.`); },
  });
  const remove = useMutation({
    mutationFn: () => changeSet({ ...set, cases: set.cases.filter(c => c.id !== editing.id) }),
    onSuccess: kept => { changed(kept); onDone(`Deleted case ${editing.id}.`); },
  });
  return <section className="ev-editor" aria-labelledby="ev-editor-title">
    <h3 id="ev-editor-title" tabIndex={-1} ref={heading}>{isNew ? "A new case" : `Case ${editing.id}`}</h3>
    {!isNew && editing.source === "generated" && !editing.edited && <p>Drawn by the generator. Changing its question, answer or kind marks it edited.</p>}
    <div className="ev-fields">
      <Explained id="evaluation.cases.question">{control => <label className="ev-wide">Question<textarea {...control} rows={3} maxLength={2000} value={draft.question} onChange={event => setDraft({ ...draft, question: event.target.value })} /></label>}</Explained>
      <Explained id="evaluation.cases.expected">{control => <label>Expected answer<input {...control} type="text" maxLength={64} value={draft.expected} onChange={event => setDraft({ ...draft, expected: event.target.value })} /></label>}</Explained>
      <Explained id="evaluation.cases.kind">{control => <label>Answer kind<select {...control} value={draft.kind} onChange={event => setDraft({ ...draft, kind: event.target.value as Case["kind"] })}>
        <option value="number">A number</option>
        <option value="text">Text</option>
      </select></label>}</Explained>
      <Explained id="evaluation.cases.part">{control => <label>Part<select {...control} value={draft.part} onChange={event => setDraft({ ...draft, part: event.target.value as Part })}>
        <option value="tuning">Tuning cases</option>
        <option value="held-out">Held-out cases</option>
      </select></label>}</Explained>
    </div>
    <p className="ev-caption">A question of 1 to 2,000 characters, asked by no other case of the set; an answer that is a number, or a text of 1 to 64 characters. A case a run has scored keeps its part.</p>
    <div className="ev-actions">
      <Explained action="evaluation.cases.save_case">{control => <button {...control} type="button" className="button button--primary" disabled={save.isPending || remove.isPending} onClick={() => save.mutate()}>{isNew ? "Add the case" : "Save the case"}</button>}</Explained>
      {!isNew && <Explained action="evaluation.cases.delete_case">{control => <button {...control} type="button" className="button" disabled={save.isPending || remove.isPending} onClick={() => remove.mutate()}>Delete the case</button>}</Explained>}
      <button type="button" className="button" data-no-explain="view" onClick={() => onDone("")}>Close</button>
    </div>
    {(save.isPending || remove.isPending) && <Loading label="Keeping the set" />}
    {save.isError && <ErrorState error={save.error} />}
    {remove.isError && <ErrorState error={remove.error} />}
  </section>;
}

function GenerateMore({ set, overview, onDone }: { set: CaseSet; overview: Overview; onDone: (message: string) => void }) {
  const changed = useSetChanged();
  const [form, setForm] = useState({ template: overview.templates[0] ?? "", seed: 11, count: 10, part: "tuning" as Part });
  const run = useMutation({ mutationFn: () => generate(set.id, form), onSuccess: kept => { changed(kept); onDone(`Added ${formatCount(form.count)} ${PART_WORDS[form.part]} cases.`); } });
  return <details className="ev-details">
    <summary>Generate more cases</summary>
    <div className="ev-part">
      <div className="ev-fields">
        <Explained id="evaluation.cases.generate_template">{control => <label>Template<select {...control} value={form.template} onChange={event => setForm({ ...form, template: event.target.value })}>
          {overview.templates.map(id => <option key={id} value={id}>{id}</option>)}
        </select></label>}</Explained>
        <Explained id="evaluation.cases.generate_seed">{control => <label>Seed<input {...control} type="number" min={0} value={form.seed} onChange={event => setForm({ ...form, seed: Number(event.target.value) })} /></label>}</Explained>
        <Explained id="evaluation.cases.generate_count">{control => <label>How many<input {...control} type="number" min={1} max={overview.limits.max_cases} value={form.count} onChange={event => setForm({ ...form, count: Number(event.target.value) })} /></label>}</Explained>
        <Explained id="evaluation.cases.generate_part">{control => <label>Into<select {...control} value={form.part} onChange={event => setForm({ ...form, part: event.target.value as Part })}>
          <option value="tuning">Tuning cases</option>
          <option value="held-out">Held-out cases</option>
        </select></label>}</Explained>
      </div>
      <div className="ev-actions">
        <Explained action="evaluation.cases.generate">{control => <button {...control} type="button" className="button" disabled={run.isPending} onClick={() => run.mutate()}>Generate the cases</button>}</Explained>
      </div>
      {run.isPending && <Loading label="Drawing the cases" />}
      {run.isError && <ErrorState error={run.error} />}
    </div>
  </details>;
}

function CaseTable({ set, onEdit }: { set: CaseSet; onEdit: (c: Case) => void }) {
  return <TableScroll label={`The cases of ${set.name}`}>
    <table className="data-table teaching-table ev-cases">
      <caption>The cases of {set.name}</caption>
      <thead><tr><th scope="col">Case</th><th scope="col">Part</th><th scope="col">Question</th><th scope="col">Expected answer</th><th scope="col">Made</th><th scope="col"><span className="visually-hidden">Change</span></th></tr></thead>
      <tbody>
        {set.cases.map(c => <tr key={c.id}>
          <th scope="row">{c.id}</th>
          <td>{PART_WORDS[c.part]}</td>
          <td className="ev-question">{c.question}</td>
          <td className="ev-num">{String(c.expected)}{c.kind === "text" ? " (text)" : ""}</td>
          <td>{c.source === "written" ? "written" : "generated"}{c.edited ? ", edited: replies saved for its old text no longer apply" : ""}</td>
          <td><button type="button" className="button button--small" data-no-explain="disclosure" aria-label={`Edit case ${c.id}`} onClick={() => onEdit(c)}>Edit</button></td>
        </tr>)}
      </tbody>
    </table>
  </TableScroll>;
}

export function CasesTab({ overview, chosen, set, onChoose, next }: {
  overview: Overview; chosen: SetSummary | undefined; set: UseQueryResult<CaseSet>; onChoose: (id: string) => void; next: string;
}) {
  const [editing, setEditing] = useState<Case | null>(null);
  const [message, setMessage] = useState("");
  const line = useRef<HTMLParagraphElement>(null);
  useEffect(() => { if (message) line.current?.focus(); }, [message]);
  const done = (text: string) => { setEditing(null); setMessage(text); };
  const value = set.data;
  return <section className="ev-section" aria-labelledby="ev-cases">
    <h2 id="ev-cases">Build the test set</h2>
    <p>A <GlossaryTerm term="Test case (case)">case</GlossaryTerm> is one question with the answer that counts as right, written down before any model runs. Its two parts are the <GlossaryTerm term="Tuning cases (development set)">tuning cases</GlossaryTerm>, on which prompts and models are compared as often as you like, and the <GlossaryTerm term="Held-out cases">held-out cases</GlossaryTerm>, kept for one look at the end.</p>
    {!overview.sets.length ? <Empty title="No set yet" hint="Open the shipped garden set or make one from a template." /> : <div className="ev-fields">
      <Explained id="evaluation.cases.set">{control => <label>Test set<select {...control} value={chosen?.id ?? ""} onChange={event => { setEditing(null); onChoose(event.target.value); }}>
        {overview.sets.map(entry => <option key={entry.id} value={entry.id} disabled={!!entry.error}>{entry.error ? `${entry.id} (cannot be read)` : `${entry.name} (${entry.id})`}</option>)}
      </select></label>}</Explained>
    </div>}
    {overview.sets.filter(entry => entry.error).map(entry => <p key={entry.id} role="status">Set {entry.id}: {entry.error!.message}</p>)}
    <MakeSet overview={overview} onMade={made => { setEditing(null); onChoose(made.id); }} />
    {chosen && (set.isPending ? <Loading label="Reading the set" />
      : set.isError ? <ErrorState error={set.error} retry={() => void set.refetch()} />
        : value && <div className="ev-part">
          <p className="ev-summary">{value.name}: {formatCount(chosen.tuning ?? 0)} tuning and {formatCount(chosen.held_out ?? 0)} held-out cases, {value.prompts.length} prompts. Looks at the held-out cases so far: {formatCount(value.held_out_looks)}.</p>
          <p className="ev-caption">{LOOKS_ARE_THIS_SETS}</p>
          {message && <p role="status" tabIndex={-1} ref={line} className="ev-caption">{message}</p>}
          {editing && <CaseEditor key={editing.id} set={value} editing={editing} onDone={done} />}
          <div className="ev-actions">
            <button type="button" className="button" data-no-explain="disclosure" onClick={() => setEditing({ id: nextId(value.cases, "tuning"), question: "", expected: "", kind: "number", part: "tuning" })}>Write a new case</button>
          </div>
          <GenerateMore set={value} overview={overview} onDone={done} />
          {value.cases.length ? <CaseTable set={value} onEdit={setEditing} /> : <Empty title="This set has no cases" hint="Write a case or generate some." />}
        </div>)}
    <p><Link className="button" to={next}>Next: score a model</Link></p>
  </section>;
}
