import { type ChangeEvent, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { Explained } from "../../../components/ControlHelp";
import { catalogueKey, knowledge, knowledgePath } from "../api";
import { PromptEvidence } from "../PromptEvidence";
import { armTitle, recordName, short, Table } from "../Teaching";
import type { AnswerArm, Comparison, Model, PromptPreview, PromptRequest, SearchReceipt, Snapshot } from "../types";
import { digitEvidence, generation, promptRequest, topK, verifiedSearch } from "./evidence";
import { ActionStatus, finished, useLessonAction } from "./work";

export type Reading = { search: SearchReceipt; snapshot: Snapshot; prediction?: string; answer?: Comparison };
export function SearchEvidence({ search, snapshot }: Reading) {
  return <div className="kb-stack">
    <p>Search <Link to={knowledgePath("searches", search.id)}>{short(search.id)}</Link> used snapshot <Link to={knowledgePath("snapshots", snapshot.id)}>{short(snapshot.id)}</Link>.
      {" "}{search.selected_chunk_ids.length} of {search.candidate_count} passages selected.</p>
    {search.selected_chunk_ids.length > 0 ? <Table label="Passages returned by this search" headings={["Rank", "Document", "Passage", "Word search score"]}>
      {search.selected_chunk_ids.map(id => {
        const chunk = snapshot.chunks.find(item => item.id === id);
        const row = search.candidates.find(item => item.chunk_id === id);
        const record = snapshot.records.find(item => item.id === chunk?.record_id);
        return <tr key={id}><td>{row?.rank}</td><td>{record && recordName(record)}</td>
          <td>{chunk?.text}</td><td>{row?.score}</td></tr>;
      })}
    </Table> : <p role="status">No matching passages. A source-backed answer is unavailable from this search. A model-only answer would be a separate generation.</p>}
  </div>;
}

export function InputEvidence({ preview, results }: { preview: PromptPreview; results?: AnswerArm[] | undefined }) {
  const arm = preview.arms.find(part => part.name === "with_passages");
  return <div className="kb-stack">
    {arm && preview.source_map.map(source => {
      const statement = digitEvidence(arm, source);
      return statement && <p key={source.id}><strong>Falcon’s source digit</strong> · {statement}</p>;
    })}
    <PromptEvidence key={preview.digest} preview={preview} level="Beginner" results={results} />
  </div>;
}

export function AnswerEvidence({ answer }: { answer: Comparison }) {
  return <div className="kb-stack"><p>Saved answer attempt <Link to={knowledgePath("comparisons", answer.id)}>{answer.id}</Link> · {answer.created_at} · {answer.state}</p>
    {answer.error && <p>{answer.error.message}</p>}
    <Table label="Actual generated replies" headings={["Model input", "Recorded output", "Attempt"]}>
      {answer.arms.map(arm => <tr key={arm.name}><th scope="row">{armTitle[arm.name]}</th><td>{arm.output || "(empty output)"}</td><td>{arm.state}</td></tr>)}
    </Table>
    {!answer.arms.length && <p>No generated output was saved.</p>}
  </div>;
}
export function matchesModel(a: Model, b: Model) {
  return a.kind === "native" && b.kind === "native" ? a.run_id === b.run_id && a.step === b.step && a.expected_revision === b.expected_revision :
    a.kind === "ollama" && b.kind === "ollama" && a.model === b.model && a.digest === b.digest;
}
export function checkPreview(preview: PromptPreview, snapshot: Snapshot, search: SearchReceipt, model: Model) {
  const expected = promptRequest(search, model, false);
  if (preview.snapshot_id !== snapshot.id || preview.snapshot_digest !== snapshot.digest || preview.search_id !== search.id ||
      preview.search_digest !== search.digest || preview.question !== search.question || !matchesModel(preview.model, model) ||
      preview.mode !== expected.mode || JSON.stringify(preview.selected_chunk_ids) !== JSON.stringify(expected.selected_chunk_ids) ||
      preview.generation.max_new_tokens !== generation.max_new_tokens || preview.generation.temperature !== generation.temperature ||
      preview.generation.seed !== generation.seed || preview.generation.top_k !== generation.top_k ||
      (model.kind === "ollama" && preview.generation.num_ctx !== generation.num_ctx) ||
      (model.kind === "native" && preview.arms.some(arm => arm.context.window_policy !== "require_fit"))) {
    throw new Error("The saved input does not match the pinned model, search and settings of this experiment.");
  }
}
export function Trial({ label, snapshot, model, asked, onFinish }: {
  label: string; snapshot: Snapshot; model: Model; asked: string; onFinish: (reading: Reading) => void;
}) {
  const action = useLessonAction(), client = useQueryClient();
  const [guess, setGuess] = useState("");
  const [consent, setConsent] = useState(false);
  const [search, setSearch] = useState<SearchReceipt>();
  const [preview, setPreview] = useState<PromptPreview>();
  const [attempt, setAttempt] = useState<Comparison>();
  const locked = !!action.busy;
  const request = search ? promptRequest(search, model, consent) : null;
  const agree = (event: ChangeEvent<HTMLInputElement>) => { setConsent(event.target.checked); setPreview(undefined); };
  async function runSearch() {
    await action.run("Searching the selected snapshot", async a => {
      const job = await knowledge.search({ snapshot_id: snapshot.id, question: asked, retrieval: {kind:"bm25"}, top_k: topK, confirm_private: consent });
      const {item} = await finished(job, "searches", a);
      setSearch(verifiedSearch(snapshot, item, asked));
      void client.invalidateQueries({ queryKey: catalogueKey });
    });
  }
  async function checkInput(body: PromptRequest, found: SearchReceipt) {
    await action.run("Checking the input against the pinned model", async a => {
      const result = await knowledge.prompt(body); a.signal.throwIfAborted();
      checkPreview(result, snapshot, found, model); setPreview(result);
    });
  }
  async function generateReplies(body: PromptRequest, found: SearchReceipt, checked: PromptPreview) {
    await action.run("Generating and saving actual replies", async a => {
      const job = await knowledge.compare({ ...body, expected_prompt_digest: checked.digest });
      const { item } = await finished(job, "comparisons", a);
      if (item.snapshot_id !== snapshot.id || item.search_id !== found.id || item.preview.digest !== checked.digest)
        throw new Error("The saved answer belongs to another model input.");
      void client.invalidateQueries({ queryKey: catalogueKey });
      if (item.state === "complete") onFinish({ snapshot, search: found, prediction: guess, answer: item });
      else setAttempt(item);
    });
  }
  return <section className="kb-panel" aria-label={label}>
    <h3>{label}</h3>
    <p>Ask “{asked}” of the published snapshot <strong>{short(snapshot.id)}</strong>. Word search keeps up to two matching passages.</p>
    <Explained id="knowledge.note.prediction">
      {control => <label className="kb-single-field">My prediction (optional)<input {...control} value={guess} maxLength={240} disabled={locked || !!search}
        placeholder="What source and reply do you expect?" onChange={e => setGuess(e.target.value)} /></label>}
    </Explained>
    {model.kind === "ollama" ? <Explained id="knowledge.note.consent_ollama">
      {control => <label className="kb-check"><input {...control} type="checkbox" checked={consent} disabled={locked} onChange={agree} />
        I agree to save the local search and answer evidence and send selected text to this local Ollama when I generate.</label>}
    </Explained> : <Explained id="knowledge.note.consent_native">
      {control => <label className="kb-check"><input {...control} type="checkbox" checked={consent} disabled={locked} onChange={agree} />
        I agree to use any private source or model in this arm and save its local search and answer evidence.</label>}
    </Explained>}
    {/* server/modellab/knowledge/workflow.py marks every answer preview private ("Saved questions and generated replies may contain private information."). */}
    {model.kind !== "ollama" && <p className="section__note">This is needed even for public notes: the lab marks every saved answer attempt private, because a question and the replies generated from it may contain private information.</p>}
    {!search && (label === "Stale index" ? <Explained action="knowledge.note.search_old">
      {control => <button {...control} className="button button--primary" disabled={locked || !consent} onClick={() => void runSearch()}>Search the old snapshot</button>}
    </Explained> : <Explained action="knowledge.note.search">
      {control => <button {...control} className="button button--primary" disabled={locked || !consent} onClick={() => void runSearch()}>Search this snapshot</button>}
    </Explained>)}
    {search && request && <>
      <SearchEvidence search={search} snapshot={snapshot} />
      {label !== "Original index" && request.mode === "with_without" && <p>This comparison generates another no-passages control as well as a reply using the passages above.</p>}
      {!preview && (request.mode === "model_only" ? <Explained action="knowledge.note.preview_model_only">
        {control => <button {...control} className="button" disabled={locked || !consent} onClick={() => void checkInput(request, search)}>Preview a separate model-only input</button>}
      </Explained> : <Explained action="knowledge.note.preview_input">
        {control => <button {...control} className="button" disabled={locked || !consent} onClick={() => void checkInput(request, search)}>Preview the two model inputs</button>}
      </Explained>)}
      {preview && <>
        <p>{model.kind === "native" ? "Compare the decoded first window with the selected source. An unknown token can hide a digit, even if the passage fits." :
          "Inspect the messages prepared for Ollama. Its internal token IDs and retained window are unavailable."}</p>
        <InputEvidence preview={preview} results={attempt?.preview.digest === preview.digest ? attempt.arms : undefined} />
        {request.mode === "model_only" ? <Explained action="knowledge.note.generate_model_only">
        {control => <button {...control} className="button button--primary" disabled={locked || !consent} onClick={() => void generateReplies(request, search, preview)}>Generate a separate model-only answer</button>}
        </Explained> : <Explained action="knowledge.note.generate">
        {control => <button {...control} className="button button--primary" disabled={locked || !consent} onClick={() => void generateReplies(request, search, preview)}>Generate both replies</button>}
        </Explained>}
      </>}
      {attempt && <AnswerEvidence answer={attempt} />}
      <button className="button button--small" disabled={locked} data-no-explain="navigation" onClick={() => onFinish(attempt ?
        { snapshot, search, prediction: guess, answer: attempt } : { snapshot, search, prediction: guess })}>Continue with saved search evidence</button>
    </>}
    <ActionStatus action={action} />
  </section>;
}
