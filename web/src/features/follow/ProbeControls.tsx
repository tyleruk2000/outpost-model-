import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { changeLesson, type Lesson } from "./session";
import type { Probe } from "../microscope/debugger/debuggerApi";

export function lessonProbe(lesson: Lesson): Probe {
  const row = lesson.targets.rows[lesson.row]!;
  return { name: "tok_emb.weight", row: row.inputs[lesson.position]!, column: 0, rows: 1,
    columns: Math.min(8, lesson.observation.manifest.architecture.n_embd),
    layer: lesson.layer, head: lesson.head, ...lesson.probeDraft,
    batch_row: row.batch_row ?? 0, position: row.column + lesson.position };
}
export function ProbeControls({ lesson, busy, load }: { lesson: Lesson; busy: boolean; load: () => void }) {
  const probe = lessonProbe(lesson), build = lesson.observation.manifest.architecture;
  const tensor = lesson.catalogue?.tensors.find(item => item.name === probe.name);
  const rows = tensor?.shape.length === 1 ? 1 : tensor?.shape[0] ?? build.vocab_size;
  const columns = tensor?.shape.at(-1) ?? build.n_embd;
  function update(change: Partial<Probe>) { changeLesson({ probeDraft: { ...probe, ...change } }); }
  const loadHelp = useExplained("follow.probe.load", "action");
  return <details><summary>Choose a layer, attention head and weight to capture</summary>
    <p>These controls prepare the next recording. They do not run training or change the recording already displayed. The selected prediction position above determines which input token is inspected.</p>
    <div className="follow-controls">
      <Explained id="follow.probe.layer">{control => <label>Transformer layer <select {...control} disabled={busy} value={probe.layer} onChange={e => update({ layer: Number(e.target.value) })}>
        {Array.from({ length: build.n_layer }, (_, i) => <option key={i} value={i}>{i + 1} · stored index {i}</option>)}</select></label>}</Explained>
      <Explained id="follow.probe.head">{control => <label>Attention head <select {...control} disabled={busy} value={probe.head} onChange={e => update({ head: Number(e.target.value) })}>
        {Array.from({ length: build.n_head }, (_, i) => <option key={i} value={i}>{i + 1} · stored index {i}</option>)}</select></label>}</Explained>
    </div>
    {!lesson.catalogue ? <><button className="button" disabled={busy} data-action="follow.probe.load" aria-describedby={loadHelp.help.describedId} onClick={load}>Read saved weight names</button><ControlHelp {...loadHelp.help} /></> :
      <Explained id="follow.probe.tensor">{control => <label className="field"><span>Weight tensor</span><select {...control} disabled={busy} value={probe.name} onChange={e => {
        const next = lesson.catalogue!.tensors.find(item => item.name === e.target.value)!;
        update({ name: next.name, row: 0, column: 0, rows: 1, columns: Math.min(8, next.shape.at(-1)!) });
      }}>{lesson.catalogue!.tensors.map(item => <option key={item.name} value={item.name}>{item.name} · {item.shape.join(" × ")}</option>)}</select></label>}</Explained>}
    <p>Selected weight: <code>{probe.name}</code>. Read a row of up to eight actual numbers. Coordinates start at zero.</p>
    <div className="follow-controls"><Explained id="follow.probe.row">{control => <label>Weight row <input {...control} type="number" disabled={busy || rows === 1} min={0} max={rows - 1} value={probe.row}
      onChange={e => update({ row: Math.max(0, Math.min(rows - 1, Number(e.target.value))) })} /></label>}</Explained>
      <Explained id="follow.probe.column">{control => <label>First weight column <input {...control} type="number" disabled={busy} min={0} max={columns - 1} value={probe.column}
        onChange={e => { const column = Math.max(0, Math.min(columns - 1, Number(e.target.value))); update({ column, columns: Math.min(8, columns - column) }); }} /></label>}</Explained></div>
  </details>;
}
