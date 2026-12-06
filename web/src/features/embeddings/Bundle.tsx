import { useQuery } from "@tanstack/react-query";
import { formatCount, utf8Length } from "../../components/format";
import { useLimits } from "../../api/limits";
import { fitsTextLimit } from "../../components/TextLimitNote";
import { useEffect, useRef, useState, useLayoutEffect } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { ContextHelp } from "../../components/ContextHelp";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { corpusApi, downloadAttachment, volatileReads, type Detail, type Lookup } from "./api";
import { Grades } from "./Grades";
import { GradingEditor } from "./GradingEditor";
import { ExclusionRows, PassageCard, SavedPassage, Sources, sourceNames } from "./Passages";
import { useCorpusAction } from "./useCorpusAction";
import { labelImportState, trainEncoderPath } from "./evidenceLinks";

export function Bundle({ id }: { id: string }) {
  const [params] = useSearchParams();
  const result = useQuery({
    ...volatileReads, queryKey: ["embedding-bundle", id],
    queryFn: ({ signal }) => corpusApi.detail(id, signal),
  });
  if (result.isPending) return <Loading label="Loading the saved corpus" />;
  if (result.isError) return <section className="corpus-panel corpus-stack">
    <BundleHeading>Could not open this corpus</BundleHeading>
    {result.error instanceof ApiError && result.error.status === 422
      ? <p role="alert">This address does not name a saved corpus: a corpus ID starts with <code>pair_</code> followed by 64 characters from 0–9 and a–f. Open one from the saved corpora instead.</p>
      : <ErrorState error={result.error} retry={() => void result.refetch()} />}
    <Link to="/embeddings">Return to saved corpora</Link>
  </section>;
  const question = params.get("question") ?? "";
  const passage = params.get("passage") ?? "";
  const grading = params.get("view") === "grade";
  return <BundleView key={JSON.stringify([question, passage, grading])} bundle={result.data} initialQuestion={question} initialPassage={passage} grading={grading} />;
}

/** The screen's focused heading, scrolled into view with the focus. */
export function BundleHeading({ children }: { children: string }) {
  const heading = useRef<HTMLHeadingElement>(null);
  // Before paint (lab-dka): a passive effect ran after paint, and a tick on the page in
  // that gap had its focus taken back here when React next rendered.
  useLayoutEffect(() => {
    heading.current?.focus();
  }, []);
  return <h2 className="corpus-heading" ref={heading} tabIndex={-1}>{children}</h2>;
}

function BundleView({ bundle, initialQuestion, initialPassage, grading }: { bundle: Detail; initialQuestion: string; initialPassage: string; grading: boolean }) {
  const authored = bundle.source_kind === "authored" && bundle.origin.revision === "authored-1";
  const local = bundle.source_kind === "local";
  const [view, setView] = useState<"sources" | "grades" | "grading">(grading ? "grading" : initialQuestion ? "grades" :
    initialPassage || authored || !bundle.counts.queries ? "sources" : "grades");
  const [text, setText] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const [selected, setSelected] = useState("");
  const lookup = useCorpusAction<Lookup>();
  const matches = lookup.state.status === "success" ? lookup.state.value.matches : null;
  // The route counts UTF-8 bytes (`GET /api/limits`), so the page counts the same.
  const lookupLimit = useLimits().data?.text.embeddings_lookup;
  const tooLong = !!lookupLimit && !fitsTextLimit(text, lookupLimit);
  const validLookup = text.trim().length > 0 && !tooLong;

  function enterLookup(value: string, focus = false) {
    lookup.clear();
    setSelected("");
    setText(value);
    if (focus) input.current?.focus();
  }

  function submitLookup() {
    if (validLookup && !lookup.pending) {
      setSelected("");
      void lookup.run(signal => corpusApi.exact(bundle.bundle_id, text, signal));
    }
  }

  const exactLookup =
    <section className="corpus-panel corpus-lookup" aria-labelledby="corpus-lookup-heading">
      <div className="corpus-stack">
        <h2 id="corpus-lookup-heading">Exact code lookup</h2>
        {authored
          ? <p><strong>Make a prediction.</strong> Which entries will an exact lookup for <code>BRINE-410</code> return?</p>
          : <p>Find passages that contain a saved exact code, or open a passage by its exact ID.</p>}
        <p><b>Why try an exact lookup?</b> A single digit can point to a different item. Embedding search compares question and passage vectors.</p>
        <Link to="/guides/embedding-lab#first-find-an-exact-code">Try the exact-code exercise</Link>
      </div>
      {authored && <div className="corpus-actions" role="group" aria-label="Example codes">
        {["BRINE-410", "BRINE-401"].map(code => <button key={code} type="button" className="button corpus-code" data-no-explain="selection"
          onClick={() => enterLookup(code, true)}>{code}</button>)}
      </div>}
      <form className="corpus-lookup__form" onSubmit={event => { event.preventDefault(); submitLookup(); }}>
        <Explained id="embeddings.lookup.text">{control => <label>Exact ID or passage ID
          <input {...control} ref={input} value={text} onChange={event => enterLookup(event.target.value)}
            spellCheck={false} autoComplete="off" aria-describedby={tooLong ? `${control["aria-describedby"]} corpus-lookup-limit` : control["aria-describedby"]}
            aria-invalid={tooLong || undefined} />
        </label>}</Explained>
        <Explained action="embeddings.lookup.run">{control => <button {...control} className="button button--primary" type="submit" disabled={!validLookup || lookup.pending}>
          {lookup.pending ? "Looking up…" : "Look up"}
        </button>}</Explained>
      </form>
      {tooLong && <p id="corpus-lookup-limit" role="status">Exact lookup accepts at most {formatCount(lookupLimit?.bytes ?? 0)} UTF-8 bytes; this text has {formatCount(utf8Length(text))}. Shorten it to try it.</p>}
      {lookup.pending && <Loading label="Looking up the exact text" />}
      {lookup.state.status === "error" && <ErrorState error={lookup.state.error} retry={submitLookup} />}
      {matches && <div className="corpus-stack">
          <p role="status"><strong>{matches.length ? `${matches.length} exact ${matches.length === 1 ? "match" : "matches"}` : "No exact matches"}</strong> for <code>{text}</code>.</p>
          {!matches.length && <p>The lookup compares whole codes and passage IDs. A saved question can have an answer even when its wording returns no exact matches.</p>}
          {!!matches.length && <div className={selected ? "corpus-pair" : undefined}>
            <ul className="corpus-list corpus-cards" aria-label="Exact lookup matches">
              {matches.map(passage => <li key={passage.id}><PassageCard passage={passage} select={setSelected} selected={selected === passage.id} /></li>)}
            </ul>
            {selected && <SavedPassage bundleId={bundle.bundle_id} selected={selected} />}
          </div>}
        </div>}
    </section>;

  return <div className="corpus-stack">
    <header className="corpus-bundle-heading corpus-stack">
      <Link to="/embeddings">All saved corpora</Link>
      <BundleHeading>{bundle.label}</BundleHeading>
      <p className="corpus-muted">{sourceNames[bundle.source_kind]} · {bundle.counts.passages} {bundle.counts.passages === 1 ? "passage" : "passages"} · {bundle.counts.queries
        ? `${bundle.counts.queries} saved ${bundle.counts.queries === 1 ? "question" : "questions"}` : "No saved questions or grades"}{bundle.private && " · Private"}</p>
      {!local && (bundle.counts.eligible_training_queries > 0 ? <div className="corpus-actions">
        <Link to={trainEncoderPath(bundle.bundle_id)} className="button button--primary">Train an embedding model from scratch</Link>
      </div> : <p>Train an embedding model by adding questions and grades: <Link to={`/embeddings/${encodeURIComponent(bundle.bundle_id)}?view=grade`}>grade in the browser</Link>, or use <Link to="/guides/embedding-lab#repeat-preparation-outside-the-browser">a JSONL import</Link> linked to this corpus version.</p>)}
    </header>

    {local ? <CorpusReadiness bundle={bundle} /> : exactLookup}

    <div className="corpus-view-switch" role="group" aria-label="Inspect the saved corpus">
      <button type="button" className="button" data-no-explain="view" aria-pressed={view === "sources"} onClick={() => setView("sources")}>Sources and passages</button>
      <button type="button" className="button" data-no-explain="view" aria-pressed={view === "grades"} onClick={() => setView("grades")}>Questions and grades</button>
      <button type="button" className="button" data-no-explain="view" aria-pressed={view === "grading"} onClick={() => setView("grading")}>Grade in the browser</button>
    </div>
    {view === "sources"
      ? <Sources bundle={bundle} initialPassage={initialPassage} />
      : view === "grading" ? <GradingEditor bundle={bundle} />
      : <Grades bundle={bundle} compare={value => enterLookup(value, true)} initialQuestion={initialQuestion} initialPassage={initialPassage} />}
    {local && exactLookup}
    <BundleFiles bundle={bundle} />
  </div>;
}

function CorpusReadiness({ bundle }: { bundle: Detail }) {
  const eligible = bundle.counts.eligible_training_queries;
  const families = bundle.splits.train.families;
  return <section className="corpus-panel" aria-labelledby="own-corpus-readiness">
    <h2 id="own-corpus-readiness">What these saved passages can do</h2>
    <p><strong>Train for search.</strong> {eligible > 0
      ? `${eligible} saved ${eligible === 1 ? "question is" : "questions are"} ready to guide weight changes. Search then uses those weights to score passages.`
      : "This version has no eligible training questions. A training question needs a useful passage from its own Train family and a reviewed unrelated passage from another Train family."}</p>
    {eligible === 0 && families < 2 && <p>
      This version has {families} {families === 1 ? "Train family" : "Train families"}. A flat folder puts all its files in one Train family.
      {" "}<Link to="/guides/embedding-lab#keep-related-examples-together-before-splitting">Set up separate Train families</Link> and prepare the folder again.
    </p>}
    <div className="corpus-actions">
      {eligible > 0 && <Link to={trainEncoderPath(bundle.bundle_id)} className="button button--primary">Train an embedding model from scratch</Link>}
      <Link to={`/embeddings/${encodeURIComponent(bundle.bundle_id)}?view=grade`} className="button">Grade in the browser</Link>
      <Link to="/embeddings" state={labelImportState(bundle)} className="button">Import questions and grades</Link>
    </div>
    <details>
      <summary>Search with an existing model or train a GPT</summary>
      <p><strong>Search with existing weights.</strong> Bring the same notes into Datasets and prepare a snapshot in Knowledge. If verified local MiniLM assets are ready, Knowledge can use them to search the snapshot without training. <Link to="/knowledge">Open Knowledge</Link></p>
      <p><strong>Practise writing text.</strong> A GPT learns to predict the next piece of text from a separate text dataset and tokeniser. <Link to="/train?kind=gpt">Open GPT training</Link></p>
    </details>
  </section>;
}

function BundleFiles({ bundle }: { bundle: Detail }) {
  const exportAction = useCorpusAction<void>();
  const [asking, setAsking] = useState(false);
  const [acknowledged, setAcknowledged] = useState(false);
  const checkbox = useRef<HTMLInputElement>(null);
  const exportButton = useRef<HTMLButtonElement>(null);
  const exportStatus = exportAction.state.status;
  const exportHelp = useExplained("embeddings.files.export", "action");
  useEffect(() => {
    if (asking) checkbox.current?.focus();
  }, [asking]);
  useEffect(() => {
    if (bundle.private && exportStatus === "success" && !asking) exportButton.current?.focus();
  }, [bundle.private, exportStatus, asking]);
  function exportFile(confirmed: boolean) {
    void exportAction.run(signal => corpusApi.export(bundle.bundle_id, confirmed, signal).then(attachment => {
      if (!signal.aborted) downloadAttachment(attachment.blob, attachment.disposition);
    }), {
      onSuccess: () => {
        setAsking(false);
        setAcknowledged(false);
      },
    });
  }
  return <section className="corpus-panel" aria-labelledby="corpus-files-heading">
    <h2 id="corpus-files-heading">Saved version and files</h2>
    <p><b>Why keep the version?</b> Reopen the same source text and grades, or compare a different passage size with this one.</p>
    <div className="corpus-actions">
      <button className="button" data-action="embeddings.files.export" aria-describedby={exportHelp.control["aria-describedby"]} ref={exportButton} type="button" disabled={exportAction.pending}
        aria-expanded={bundle.private ? asking : undefined} onClick={() => {
          if (bundle.private) { exportAction.clear(); setAsking(true); }
          else exportFile(false);
        }}>{exportAction.pending ? "Preparing download…" : "Export JSONL"}</button>
      <Link className="button" to="/embeddings" state={{ previousBundleId: bundle.bundle_id }}>Compare with a new preparation</Link>
    </div>
    <ControlHelp {...exportHelp.help} />
    <div className="context-help-row">
      <p>JSONL packages the prepared corpus and its grades so you can open the same evidence again.</p>
      <ContextHelp term="the corpus export">
        <p>The corpus JSONL holds the text, split assignments, questions and grades. Selected trace JSON records calculations from inspection or replay. A run’s checkpoints hold the model weights used in those calculations.</p>
        <Link to="/guides/embedding-lab#repeat-preparation-outside-the-browser">Repeat the export and import in the terminal</Link>
      </ContextHelp>
    </div>
    {asking && <div className="corpus-stack corpus-export-consent">
      <Explained id="embeddings.files.private_ack">{control => <label className="corpus-check">
        <input {...control} ref={checkbox} type="checkbox" checked={acknowledged} disabled={exportAction.pending}
          onChange={event => setAcknowledged(event.target.checked)} />
        I understand that this file includes source text, questions and judgements.
      </label>}</Explained>
      <div className="corpus-actions">
        <Explained action="embeddings.files.download_private">{control => <button {...control} type="button" className="button button--primary" disabled={!acknowledged || exportAction.pending}
          onClick={() => exportFile(true)}>Download private JSONL</button>}</Explained>
        <Explained action="embeddings.files.cancel">{control => <button {...control} type="button" className="button" disabled={exportAction.pending}
          onClick={() => { setAsking(false); setAcknowledged(false); exportAction.clear(); exportButton.current?.focus(); }}>Cancel</button>}</Explained>
      </div>
    </div>}
    {exportAction.state.status === "success" && <p role="status">JSONL download started</p>}
    {exportAction.state.status === "error" && <ErrorState error={exportAction.state.error}
      retry={!bundle.private || acknowledged ? () => exportFile(bundle.private && acknowledged) : undefined} />}
    <details>
      <summary>Bundle identity and source licence</summary>
      <dl className="corpus-data">
        <dt>Bundle ID</dt><dd><code>{bundle.bundle_id}</code></dd>
        <dt>Corpus ID</dt><dd><code>{bundle.corpus_id}</code></dd>
        <dt>Origin</dt><dd>{bundle.origin.namespace}</dd>
        <dt>Source revision</dt><dd><code>{bundle.origin.revision ?? "No revision recorded"}</code></dd>
        <dt>Maximum passage size</dt><dd>{bundle.extraction.max_chunk_bytes} UTF-8 bytes</dd>
        <dt>Extraction version</dt><dd>{bundle.extraction.version}</dd>
        {bundle.selection_policy.weak_signal && <><dt>Heading label version</dt><dd><code>{bundle.selection_policy.weak_signal}</code></dd></>}
      </dl>
      {bundle.origin.licence_notice && <pre className="corpus-stored">{bundle.origin.licence_notice}</pre>}
      {!!bundle.selection_policy.exclusions.length && <ul>
        <ExclusionRows exclusions={bundle.selection_policy.exclusions} />
      </ul>}
    </details>
  </section>;
}
