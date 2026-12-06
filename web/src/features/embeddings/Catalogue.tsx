import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../guides/guideSlugs";
import { catalogueKey, corpusApi, IMPORT_MAX_BYTES, type ChunkBytes, type Preview, type Selection, type Summary, volatileReads } from "./api";
import { BundleHeading } from "./Bundle";
import { prepareEvidencePath, type LabelImportBase } from "./evidenceLinks";
import { SearchIdea } from "./SearchIdea";
import { ExclusionRows, HeadingLabels, PassageCard, PassageInspector, sourceNames, SplitChart, splitNames } from "./Passages";
import { useCorpusAction } from "./useCorpusAction";

const stages = [
  { visual: "pieces", label: "Prepare passages", detail: "Split your documents into extracts a search can return.", why: "" },
  { visual: "compare", label: "Grade examples", detail: "For a training question, identify a helpful passage and a reviewed unrelated one.", why: "" },
  { visual: "scores", label: "Check search", detail: "Keep some questions out of training to check what search finds afterwards.", why: "" },
] satisfies FlowStep[];

type Mode = "local" | "outpost_docs" | "jsonl";
type Lane = "authored" | "prepare" | "import";
type Publication = {
  pending: boolean;
  busy: boolean;
  error: unknown;
  run: (task: (signal: AbortSignal) => Promise<Summary>, abortable?: boolean) => void;
  clear: () => void;
};

export function Catalogue() {
  const navigate = useNavigate();
  const client = useQueryClient();
  const { state } = useLocation();
  const previous: string = typeof state?.previousBundleId === "string" ? state.previousBundleId : "";
  const base: LabelImportBase | undefined = state?.labelImportBase;
  const labelBase = typeof base?.bundle_id === "string" && typeof base?.corpus_id === "string" ? base : undefined;
  const [advanced, setAdvanced] = useState(Boolean(previous || labelBase));
  const [mode, setMode] = useState<Mode | null>(labelBase ? "jsonl" : previous ? "local" : null);
  const sourceId = useId();
  const sourceChoices = useRef<HTMLDivElement>(null);
  const [sourceFocusRequest, setSourceFocusRequest] = useState(0);
  useEffect(() => {
    if (!sourceFocusRequest) return;
    const choices = sourceChoices.current;
    const source = choices?.querySelector<HTMLButtonElement>('button[aria-pressed="true"]') ??
      choices?.querySelector<HTMLButtonElement>("button");
    source?.focus();
  }, [sourceFocusRequest]);
  const [lane, setLane] = useState<Lane>("authored");
  const publication = useCorpusAction<Summary>();
  const list = useInfiniteQuery({
    ...volatileReads, queryKey: catalogueKey,
    queryFn: ({ signal, pageParam }) => corpusApi.list(pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: last => last.next_after,
  });
  const bundles = list.data?.pages.flatMap(page => page.items) ?? [];
  const unavailable = list.data?.pages.flatMap(page => page.unavailable) ?? [];
  const refresh = () => void list.refetch();

  function publish(active: Lane): Publication {
    return {
      pending: lane === active && publication.pending,
      busy: publication.pending,
      error: lane === active && publication.state.status === "error" ? publication.state.error : undefined,
      clear: () => { if (lane === active) publication.clear(); },
      run: (task, abortable = false) => {
        if (publication.pending) return;
        setLane(active);
        void publication.run(task, {
          abortable,
          onSuccess: result => {
            void client.invalidateQueries({ queryKey: catalogueKey, refetchType: "none" });
            void navigate(`/embeddings/${encodeURIComponent(result.bundle_id)}`);
          },
        });
      },
    };
  }
  const authored = publish("authored");
  // The actions come first, so the example and both training routes are in the first view
  // and the focused heading is on screen; the idea follows the own-corpus choices.
  return <div className="corpus-stack">
    <section className="corpus-panel corpus-start" aria-label="Prepare a corpus">
      <BundleHeading>Prepare a corpus</BundleHeading>
      <div className="corpus-actions">
        <Explained action="embeddings.prepare.authored">{control => <button {...control} type="button" className="button button--primary" disabled={publication.pending}
          onClick={() => authored.run(corpusApi.authored)}>
          {lane === "authored" && authored.pending ? "Opening the example…" : "Open the field-station example"}
        </button>}</Explained>
        <button type="button" className="button" disabled={publication.pending}
          aria-controls={sourceId} aria-expanded={advanced} onClick={() => {
            setAdvanced(true);
            setSourceFocusRequest(count => count + 1);
          }}>Use my own documents</button>
        <Link className="button" to="/train?kind=embedding">Train an embedding model from scratch</Link>
        <Link className="button" to="/train?kind=minilm">Adapt a pretrained embedding model</Link>
      </div>
      {lane === "authored" && authored.pending && <Loading label="Preparing the field-station example" />}
      {authored.error !== undefined && <ErrorState error={authored.error} retry={() => authored.run(corpusApi.authored)} />}
      <p>A <strong>corpus</strong> holds the passages search can return. The field-station example saves sample passages and graded questions.</p>
      <p>Training from scratch starts with fresh weights. Adapting MiniLM uses pretrained weights and requires separate local setup.</p>
      <Link to={guideHref("docs/embedding-lab.md")}>Read the preparation guide</Link>
    </section>

    <details className="corpus-panel" id={sourceId} open={advanced} onToggle={event => setAdvanced(event.currentTarget.open)}>
      <summary>Prepare or import your own corpus</summary>
      <Explained id="embeddings.prepare.source">{control => <div className="corpus-view-switch corpus-source-choices" role="group" aria-label="Preparation source" ref={sourceChoices}>
        {([
          ["local", "Prepare a local folder"],
          ["outpost_docs", "Prepare from Outpost documentation"],
          ["jsonl", "Import JSONL"],
        ] as const).map(([kind, label]) => <button type="button" key={kind} className="button" {...control}
          aria-pressed={mode === kind} disabled={publication.pending}
          onClick={() => { if (mode !== kind) { publication.clear(); setMode(kind); } }}>{label}</button>)}
      </div>}</Explained>
      <p>Preparation copies the selected text into lab storage. Choose Markdown or plain text in a folder on the lab machine, use reviewed Outpost documentation, or import the lab’s JSONL format for corpora and grades.</p>
      {(mode === "local" || mode === "outpost_docs") && <PrepareForm key={mode} mode={mode} bundles={bundles}
        previous={previous} publication={publish("prepare")} />}
      {mode === "jsonl" && <ImportForm publication={publish("import")} refreshCatalogue={refresh} labelBase={labelBase} />}
      <p><Link to="/guides/embedding-lab#repeat-preparation-outside-the-browser">Prepare a corpus in the terminal</Link></p>
    </details>

    <SearchIdea />

    <section className="corpus-panel" aria-labelledby="corpus-catalogue">
      <h2 id="corpus-catalogue">Saved corpora</h2>
      {list.isPending && <Loading label="Loading saved corpora" />}
      {list.isError && <ErrorState error={list.error} retry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())} />}
      {!!bundles.length && <ul className="corpus-cards corpus-list" aria-label="Saved corpus versions">
        {bundles.map(bundle => <li key={bundle.bundle_id} className="corpus-card">
          <Link className="corpus-title-link" to={`/embeddings/${encodeURIComponent(bundle.bundle_id)}`}>{bundle.label}</Link>
          <p className="corpus-muted">{sourceNames[bundle.source_kind]} · {bundle.counts.families} {bundle.counts.families === 1 ? "family" : "families"} · {bundle.counts.passages} {bundle.counts.passages === 1 ? "passage" : "passages"}{bundle.private && " · Private"}</p>
        </li>)}
      </ul>}
      {!!unavailable.length && <div className="corpus-stack">
        <h3>Unavailable saved corpora</h3>
        <ul className="corpus-list corpus-cards" aria-label="Unavailable saved corpora">
          {unavailable.map(item => <li key={item.bundle_id}>
            <p><Link to={`/embeddings/${encodeURIComponent(item.bundle_id)}`}><code>{item.bundle_id}</code></Link></p>
            <ErrorState error={new ApiError({ ...item.error, status: 409 })} />
          </li>)}
        </ul>
      </div>}
      {list.isSuccess && !bundles.length && !unavailable.length && <Empty title="No saved corpora yet" hint="Open the example or prepare your own corpus above." />}
      {list.hasNextPage && !list.isFetchNextPageError && <button type="button" className="button" data-no-explain="paging" disabled={list.isFetchingNextPage}
        onClick={() => void list.fetchNextPage()}>{list.isFetchingNextPage ? "Loading corpora…" : "Load more corpora"}</button>}
    </section>

    <section className="corpus-panel" aria-label="What training needs">
      <LearningFlow label="What you’ll prepare" steps={stages} />
      <p>A GPT text dataset supplies text for next-token practice. To train for document search, add questions and passage grades in the lab’s JSONL format.</p>
    </section>
  </div>;
}

function PrepareForm({ mode, bundles, previous, publication }: {
  mode: "local" | "outpost_docs";
  bundles: Summary[];
  previous: string;
  publication: Publication;
}) {
  const [root, setRoot] = useState("");
  const [bytes, setBytes] = useState<ChunkBytes>(768);
  const [base, setBase] = useState(previous);
  const preview = useCorpusAction<Preview>();
  const stale = publication.error instanceof ApiError && publication.error.code === "corpus_changed";
  const previewError = preview.state.status === "error" ? preview.state.error : undefined;
  const missingStage = previewError instanceof ApiError && previewError.code === "embedding_outpost_not_staged" ? previewError : null;
  const eligible = mode === "outpost_docs" || root.trim().length > 0;
  const common = { max_chunk_bytes: bytes, ...(base ? { previous_bundle_id: base } : {}) };
  const selection: Selection = mode === "local" ? { ...common, kind: mode, root } : { ...common, kind: mode };

  function edited() {
    preview.clear();
    publication.clear();
  }
  function requestPreview() {
    if (!eligible || preview.pending || publication.busy) return;
    publication.clear();
    void preview.run(signal => corpusApi.preview(selection, signal));
  }

  return <div className="corpus-stack corpus-prepare">
    <form className="corpus-stack" onSubmit={event => { event.preventDefault(); requestPreview(); }}>
      {mode === "local"
        ? <><h3>Prepare a local folder</h3>
          <p>Use UTF-8 <code>.md</code> or <code>.txt</code> files at the top of the folder, or group them under <code>train/&lt;family&gt;/</code>, <code>validation/&lt;family&gt;/</code> and <code>final/&lt;family&gt;/</code>. A <code>sources.json</code> file can list the files and families explicitly.</p>
          <p>The server checks the selected folder and files. <Link to="/guides/embedding-lab#keep-related-examples-together-before-splitting">How to assign families and splits</Link></p>
          <Explained id="embeddings.prepare.folder">{control => <label>Folder on the lab machine
            <input {...control} value={root} disabled={publication.busy} autoComplete="off" spellCheck={false}
              placeholder="/path/on/the/lab-machine" onChange={event => { edited(); setRoot(event.target.value); }} />
          </label>}</Explained></>
        : <><h3>Prepare from Outpost documentation</h3>
          <p>Stage the reviewed documentation on the lab machine before previewing. The browser reads the lab’s staged copy.</p>
          <dl className="corpus-data">
            <dt>Pinned revision</dt><dd><code>2ff2e7f16f9c621bedce2c154d15fdc171b2ce92</code></dd>
            <dt>Licence</dt><dd>MIT</dd>
            <dt>Reviewed selection</dt><dd>10 of 91 Markdown files · 34 heading sections</dd>
            <dt>Files left out</dt><dd>77 outside the selection · 4 excluded by provenance review</dd>
          </dl></>}
      <p><b>Why preview?</b> Changing the maximum size can change what text appears together in a passage.</p>
      <div className="corpus-fields">
        <Explained id="embeddings.prepare.passage_size" live={preview.state.status === "success"
          ? <p>This size made {preview.state.value.counts.passages} {preview.state.value.counts.passages === 1 ? "passage" : "passages"} in the last preview.</p> : undefined}>{control => <label>Maximum passage size
          <select {...control} value={bytes} disabled={publication.busy} onChange={event => { edited(); setBytes(Number(event.target.value) as ChunkBytes); }}>
            {[512, 768, 1024, 1536].map(size => <option key={size} value={size}>{size} UTF-8 bytes</option>)}
          </select>
        </label>}</Explained>
        <Explained id="embeddings.prepare.compare_with">{control => <label>Compare with a saved version
          <select {...control} value={base} disabled={publication.busy} onChange={event => { edited(); setBase(event.target.value); }}>
            <option value="">No comparison</option>
            {base && !bundles.some(item => item.bundle_id === base) && <option value={base}>{base}</option>}
            {bundles.map(bundle => <option key={bundle.bundle_id} value={bundle.bundle_id}>
              {bundle.label} · {bundle.bundle_id.slice(-8)}
            </option>)}
          </select>
        </label>}</Explained>
      </div>
      <Explained action="embeddings.prepare.preview">{control => <button {...control} type="submit" className="button" disabled={!eligible || preview.pending || publication.busy}>
        {preview.pending ? "Previewing chunks…" : "Preview chunks"}
      </button>}</Explained>
    </form>
    {preview.pending && <Loading label="Reading sources and preparing a preview" />}
    {previewError !== undefined && <ErrorState error={missingStage
      ? new ApiError({ status: missingStage.status, message: missingStage.message, code: missingStage.code }) : previewError} retry={requestPreview} />}
    {missingStage?.hint && <pre className="corpus-stored" aria-label="Terminal preparation command">{missingStage.hint}</pre>}
    {preview.state.status === "success" && <div className="corpus-stack">
      <PreparedPreview key={preview.state.value.corpus_id} preview={preview.state.value} />
      {stale && <p className="corpus-warning" role="alert">Source changed. Preview it again</p>}
      <Explained action="embeddings.prepare.save">{control => <button {...control} type="button" className="button button--primary" disabled={stale || publication.busy}
        onClick={() => {
          if (preview.state.status === "success") {
            const expected = preview.state.value.corpus_id;
            publication.run(() => corpusApi.save(selection, expected));
          }
        }}>{publication.pending ? "Saving corpus…" : "Save corpus"}</button>}</Explained>
      {publication.pending && <Loading label="Saving the corpus version" />}
    </div>}
    {publication.error !== undefined && !stale && <ErrorState error={publication.error} />}
  </div>;
}

function PreparedPreview({ preview }: { preview: Preview }) {
  const [sample, setSample] = useState("");
  const selected = preview.samples.find(item => item.id === sample);
  return <section className="corpus-preview corpus-stack" aria-label="Prepared passage preview">
    <h3>Proposed corpus</h3>
    <p role="status">{preview.counts.passages} {preview.counts.passages === 1 ? "passage" : "passages"} from {preview.counts.sources} {preview.counts.sources === 1 ? "source" : "sources"} · {preview.counts.queries} proposed {preview.counts.queries === 1 ? "question" : "questions"} · {preview.counts.judgements} {preview.counts.judgements === 1 ? "judgement" : "judgements"}</p>
    <SplitChart splits={preview.splits} />
    {preview.comparison && <div className="corpus-comparison">
      <dl className="corpus-facts">
        <div><dt>Retained passages</dt><dd>{preview.comparison.retained_passages}</dd></div>
        <div><dt>New passages</dt><dd>{preview.comparison.new_passages}</dd></div>
        <div><dt>Removed passages</dt><dd>{preview.comparison.removed_passages}</dd></div>
        <div><dt>Invalidated judgements</dt><dd>{preview.comparison.invalidated_judgements}</dd></div>
      </dl>
      <p>Judgements refer to exact passages. A changed corpus needs its own certified labels. <Link to={`/embeddings/${encodeURIComponent(preview.comparison.previous_bundle_id)}`}>Open the saved version</Link></p>
    </div>}
    {preview.selection_policy.weak_signal && <HeadingLabels />}
    <details>
      <summary>Previewed families and exclusions</summary>
      <ul className="corpus-list corpus-source-assignments">
        {preview.sources.map(item => <li key={item.id}><code>{item.path}</code><span>{item.family_id} · {splitNames[item.split]} · {item.passages} {item.passages === 1 ? "passage" : "passages"}</span></li>)}
        <ExclusionRows exclusions={preview.selection_policy.exclusions} />
      </ul>
    </details>
    {!!preview.samples.length && <div className={selected ? "corpus-pair" : undefined}>
      <ul className="corpus-list corpus-cards" aria-label="Sample passages">
        {preview.samples.map(item => <li key={item.id}><PassageCard passage={item} select={setSample} selected={sample === item.id} /></li>)}
      </ul>
      {selected && <PassageInspector passage={selected} focus />}
    </div>}
  </section>;
}

function ImportForm({ publication, refreshCatalogue, labelBase }: {
  publication: Publication; refreshCatalogue: () => void; labelBase: LabelImportBase | undefined;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [cancelled, setCancelled] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const linked = !!labelBase;
  useEffect(() => {
    if (linked || cancelled) fileInput.current?.focus();
  }, [linked, cancelled]);
  const tooLarge = !!file && file.size > IMPORT_MAX_BYTES;
  const empty = !!file && file.size === 0;
  function choose(next: File | null) {
    publication.clear();
    setCancelled(false);
    setFile(next);
  }
  function submit() {
    if (!file || tooLarge || empty || publication.busy) return;
    setCancelled(false);
    publication.run(signal => corpusApi.import(file, signal), true);
  }

  return <div className="corpus-stack corpus-prepare">
    <h3>Import JSONL</h3>
    {labelBase && <div className="corpus-stack">
      <p>To add grades to the saved version you opened, start the file with the header shown below. Add the questions and passage grades as separate lines. The file determines which version receives the labels.</p>
      <div className="corpus-actions">
        <Link to={prepareEvidencePath(labelBase.bundle_id)}>Back to this saved corpus</Link>
        <Link to="/guides/embedding-lab#from-your-notes-to-an-embedding-training-example">Read how to write a question and its grades</Link>
      </div>
      <details><summary>Header for this saved version</summary>
        <pre className="corpus-stored">{JSON.stringify({ type: "labels", version: 1, base_bundle_id: labelBase.bundle_id, corpus_id: labelBase.corpus_id })}</pre>
      </details>
    </div>}
    <p>Choose a file in the lab’s JSONL format, with one record per line and a limit of 8 MiB. A label-only import saves a new private version of the named corpus.</p>
    <form className="corpus-stack" onSubmit={event => { event.preventDefault(); submit(); }}>
      <Explained id="embeddings.import.file">{control => <label>JSONL file
        <input {...control} type="file" accept=".jsonl,.ndjson,application/x-ndjson" ref={fileInput} disabled={publication.busy}
          onChange={event => choose(event.target.files?.[0] ?? null)} />
      </label>}</Explained>
      {tooLarge && <p className="corpus-warning" role="alert">This file exceeds the 8 MiB limit. Choose a smaller JSONL file.</p>}
      {empty && <p className="corpus-warning" role="alert">This file is empty. Choose a JSONL file that contains records.</p>}
      <div className="corpus-actions">
        <Explained action="embeddings.import.run">{control => <button {...control} className="button button--primary" type="submit" disabled={!file || tooLarge || empty || publication.busy}>
          {publication.pending ? "Importing JSONL…" : "Import selected file"}
        </button>}</Explained>
        {publication.pending && <Explained action="embeddings.import.cancel">{control => <button {...control} type="button" className="button" onClick={() => {
          publication.clear();
          setCancelled(true);
        }}>Cancel upload</button>}</Explained>}
      </div>
    </form>
    {cancelled && <div className="corpus-stack">
      <p role="status">Upload cancelled in this browser. Refresh the catalogue to see whether the server finished saving the file.</p>
      <button type="button" className="button" data-no-explain="view" onClick={refreshCatalogue}>Refresh catalogue</button>
    </div>}
    {publication.error !== undefined && <ErrorState error={publication.error} retry={submit} />}
  </div>;
}
