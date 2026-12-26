import { useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { DataText, Facts } from "./Display";
import { sessionPath, useDetail } from "./queries";
import type { Detail, SubmitAction } from "./types";

function TerminalGuide() {
  return <Link to={guideHref("docs/outpost-recorder.md", "run-a-question-from-a-terminal")}>Run a question from a terminal</Link>;
}

function QuestionForm({ detail, busy, submit }: { detail: Detail; busy: boolean; submit: SubmitAction }) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const [question, setQuestion] = useState("");
  const [library, setLibrary] = useState(true);
  const [conversation, setConversation] = useState("");
  const path = sessionPath(detail.capture.id);
  const docs = detail.session.documents;
  const ready = docs.some(d => d.state === "ready" && !!d.document_id && d.extraction === "done" && (d.text_chars ?? 0) > 0);
  const waiting = docs.some(d => d.state === "importing");
  const newLibrary = docs.length === 0;
  const canAsk = !busy && !waiting && !!question.trim() && question.length <= 16000;
  const conversations = new Map<string, string>();
  for (const turn of detail.capture.turns) {
    const id = detail.session.turns[turn.id]?.conversation_id;
    if (id && !conversations.has(id)) conversations.set(id, turn.question);
  }
  const validName = /^[A-Za-z0-9][A-Za-z0-9._ -]{0,160}\.(txt|md|markdown)$/i.test(name);
  return <>
    <section className="rec-section"><h2>Copy text into this library</h2>
      <p>Give a copy a filename and paste its contents. Your original stays where it was. Outpost extracts text from the copy before its keyword search can use it.</p>
      <form onSubmit={e => { e.preventDefault(); submit(path + "/documents", { name, text }); }}>
        <Explained id="recorder.ask.filename">
          {control => <label className="rec-field">Filename<input {...control} value={name} placeholder="return-desk.md" onChange={e => setName(e.target.value)} /></label>}
        </Explained>
        <p>Use a plain .txt, .md or .markdown name beginning with a letter or digit.</p>
        <Explained id="recorder.ask.document">
          {control => <label className="rec-field">Document text<textarea {...control} value={text} rows={3} maxLength={1048576} onChange={e => setText(e.target.value)} /></label>}
        </Explained>
        <Explained action="recorder.ask.import">
          {control => <button className="button" {...control} disabled={busy || !validName || !text.trim()}>Import document</button>}
        </Explained>
      </form>
      {docs.length > 0 ? <ul className="rec-list">{docs.map(doc => <li key={doc.id}><strong>{doc.name}</strong> · {doc.state}
        <p>{doc.bytes} UTF-8 bytes supplied · Extraction: {doc.extraction ?? "unavailable"} · Extracted characters: {doc.text_chars ?? "unavailable"}</p>
        {doc.error && <p role="alert">{doc.error}</p>}<details><summary>Import evidence</summary><DataText value={doc} /></details></li>)}</ul>
        : <p>This isolated library has no imported documents.</p>}
    </section>
    <section className="rec-section"><h2>Ask a question</h2>
      <Facts rows={[["Running model", detail.capture.metadata.model], ["Active session", detail.capture.id]]} />
      <Explained id="recorder.ask.conversation">
        {control => <label className="rec-field">Conversation<select {...control} value={conversation} onChange={e => setConversation(e.target.value)}>
          <option value="">New conversation</option>{[...conversations].map(([id, first]) => <option key={id} value={id}>{first.slice(0, 75)} · {id}</option>)}
        </select></label>}
      </Explained>
      <Explained id="recorder.ask.use_library">
        {control => <label><input {...control} type="checkbox" checked={library} onChange={e => setLibrary(e.target.checked)} /> Search the isolated library for this question</label>}
      </Explained>
      <p>{library ? "Outpost will search for passages to include with your question." : "Library retrieval is off. Existing conversation history can still carry earlier information."}</p>
      <Explained id="recorder.ask.question">
        {control => <label className="rec-field">Question<textarea {...control} rows={3} maxLength={16000} value={question} onChange={e => setQuestion(e.target.value)} /></label>}
      </Explained>
      {!ready && library && <p>Import a document and wait for usable extracted text before asking an ordinary library question.</p>}
      <Explained action="recorder.ask.ask">
        {control => <div><button className="button button--primary" {...control} disabled={!canAsk || (library && !ready)}
          onClick={() => submit(path + "/turns", { text: question, use_library: library, ...(conversation && { conversation_id: conversation }) })}>Ask Outpost</button></div>}
      </Explained>
      <p><TerminalGuide /></p>
      {newLibrary && <aside className="rec-experiment"><h3>What does an empty search do?</h3>
        <p>Send the question above to the real isolated Outpost in a new conversation with library search on and no imported documents, whatever the Conversation and library search choices above say, so no earlier turn or switched-off search changes what is tested. Outpost may refuse without asking the model. Inspect the saved turn to see what happened.</p>
        <Explained action="recorder.ask.empty_library">
          {control => <button className="button" {...control} disabled={!canAsk} onClick={() => submit(path + "/turns", { text: question, use_library: true })}>Test an empty library</button>}
        </Explained>
      </aside>}
    </section>
  </>;
}
export function RecorderQuestion({ sid, busy, submit }: { sid: string; busy: boolean; submit: SubmitAction }) {
  const query = useDetail(sid, busy);
  if (!sid) return <Empty title="Start an isolated instance first" hint={<>Open Set up, enter an installed model tag and choose Start. <TerminalGuide /></>} />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  if (!query.data) return <Loading label="Loading the running library" />;
  return <QuestionForm key={sid} detail={query.data} busy={busy} submit={submit} />;
}
