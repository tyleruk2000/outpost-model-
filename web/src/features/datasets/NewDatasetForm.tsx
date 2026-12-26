import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useId, useLayoutEffect, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import { useLimits } from "../../api/limits";
import type { DatasetInfo, DatasetProcessor as Processor, DatasetProcessors, DatasetSource, NewDataset } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { describedBy } from "../../components/GenerationSettings";
import { ErrorState } from "../../components/StateViews";
import { fitsTextLimit, TextLimitNote } from "../../components/TextLimitNote";
import { cleaningFrom, DatasetCleaning } from "./DatasetCleaning";
import { DatasetProcessor, datasetProcessorsQuery, sparkSetupIssue, sparkSourceIssue } from "./DatasetProcessor";
import { validateHubSource } from "./HubSource";
import { createDataset, datasetsQuery } from "../../api/datasetQueries";
import type { OutpostPassage } from "./SourceFields";
import { Sources } from "./Sources";
import "./sources.css";

export interface NewDatasetFormProps {
  initialUpload?: boolean;
  startWithSample?: boolean;
  onCreated: (dataset: DatasetInfo) => void;
  onCancel: () => void;
}

/** How each plain-text source is named in the explanation's "Where this fits". */
const PLAIN_TEXT_SOURCES: Partial<Record<DatasetSource["type"], string>> = {
  sample: "the built-in sample",
  text: "pasted text",
  outpost_mcp: "passages from Outpost",
};

/**
 * When every source added is plain text (the built-in sample, pasted text or an Outpost
 * passage), the explanation says so instead of talking about a file such as a CSV.
 * Each is saved or kept as a plain-text file and read as text, with no format or column
 * to choose (`server/modellab/datasets/builds.py`, `_gather`; `extract.py`, `extract` and `decode_text`).
 */
export function plainTextContext(sources: DatasetSource[]) {
  if (!sources.length || !sources.every(source => source.type in PLAIN_TEXT_SOURCES)) return undefined;
  const names = [...new Set(sources.map(source => PLAIN_TEXT_SOURCES[source.type]!))];
  const listed = names.length === 1 ? names[0] : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
  const only = names.length === 1 ? sources[0]!.type : null;
  return {
    trigger: `You make a dataset from ${listed}.`,
    input: only === "sample" ? "The bytes of sample.txt, a plain-text file that comes with the lab."
      : only === "text" ? "The text you pasted, saved first as a plain-text file."
      : "Each source as a plain-text file. The lab saves pasted text and passages as files first.",
    operation: "The Python reader reads it as plain text, turning its bytes into characters.",
    example: "For `kind = \"text\"`, the reader decodes the bytes as UTF-8, unless the file starts with a byte-order mark that names another encoding.",
  };
}

export function NewDatasetForm({ onCreated, onCancel, initialUpload = false, startWithSample = false }: NewDatasetFormProps) {
  const client = useQueryClient();
  const [uploadRecovery, setUploadRecovery] = useState(false);
  const [showUploads, setShowUploads] = useState(initialUpload ? 1 : 0);
  const [name, setName] = useState(startWithSample ? "My first dataset" : "");
  const [importPending, setImportPending] = useState(false);
  const [entries, setEntries] = useState<{ key: number; source: DatasetSource; label: string; passage?: OutpostPassage }[]>(startWithSample ? [{ key: 0, source: { type: "sample" }, label: "Built-in sample" }] : []);
  const [privacyChoice, setPrivacyChoice] = useState<boolean | null>(null);
  const [processor, setProcessor] = useState<Processor>("python");
  const [requestedSparkRecheck, setRequestedSparkRecheck] = useState(false);
  const processors = useQuery(datasetProcessorsQuery);
  const spark = processors.data?.spark;
  const sources = entries.map(entry => entry.source);
  const setupIssue = sparkSetupIssue(processors);
  const sparkIssue = setupIssue ?? sparkSourceIssue(spark, { sources });
  const blockedSpark = processor === "spark" && sparkIssue !== null;
  const privateByDefault = entries.some(entry => entry.source.type === "outpost_mcp");
  const sequence = useRef(startWithSample ? 1 : 0);
  const titleId = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  // Opening the form replaced the button that had focus, so move focus to the form's
  // heading before paint; Import ZIP moves it to the file chooser instead.
  useLayoutEffect(() => { if (!initialUpload) heading.current?.focus(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const nameId = useId();
  const missingId = useId();
  const processorIssueId = useId();
  const missing = !entries.length
    ? (name.trim() ? "Add a source." : "Enter a dataset name and add a source.")
    : (name.trim() ? "" : "Enter a dataset name.");
  // The server's limit on a name (`GET /api/limits`); the server checks it too.
  const nameLimit = useLimits().data?.text.dataset_name;
  const nameLimitId = useId();
  const nameOver = nameLimit !== undefined && !fitsTextLimit(name.trim(), nameLimit);
  const [lastAction, setLastAction] = useState("");
  const removeHelp = useExplained("datasets.new.remove_source", "action");
  const create = useMutation({
    // A reconnect must never replay a request to an outside host.
    networkMode: "always", retry: false,
    mutationFn: async (request: NewDataset) => {
      if (request.processor === "spark") {
        const check = client.getQueryState<DatasetProcessors>(datasetProcessorsQuery.queryKey);
        const issue = sparkSetupIssue(check) ?? sparkSourceIssue(check?.data?.spark, request);
        if (issue) throw new Error(issue);
      }
      for (const source of request.sources ?? []) if (source.type === "hub") await validateHubSource(source);
      return createDataset(request);
    },
    onError: error => { if (error instanceof ApiError && error.code === "upload_not_found") setUploadRecovery(true); },
    onSuccess: dataset => {
      client.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, list => [dataset, ...(list ?? [])]);
      void client.invalidateQueries({ queryKey: datasetsQuery.queryKey, exact: true });
      onCreated(dataset);
    },
  });
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (missing || nameOver || blockedSpark || create.isPending || importPending) return;
    const form = new FormData(event.currentTarget);
    const cleaning = cleaningFrom(form);
    create.mutate({ name: name.trim(), sources, ...(processor === "spark" ? { processor } : {}),
      ...(form.has("private") || privateByDefault ? { private: form.has("private") } : {}), ...(cleaning.length ? { cleaning } : {}) });
  }
  const showRecheck = requestedSparkRecheck || processors.isError || spark?.available === false ||
    (create.error instanceof ApiError && create.error.code === "spark_unavailable");
  function recheckSpark() {
    if (processors.isFetching) return;
    setRequestedSparkRecheck(true);
    create.reset();
    void processors.refetch({ cancelRefetch: false });
  }
  const makeDescription = [missing ? missingId : "", blockedSpark ? processorIssueId : ""].filter(Boolean).join(" ");
  return <section className="dataset-builder" aria-labelledby={titleId}>
    <h2 className="form-panel__title" id={titleId} ref={heading} tabIndex={-1}>New dataset</h2>
    <fieldset className="dataset-builder__body" disabled={create.isPending}><legend className="visually-hidden">Dataset settings</legend>
      <Sources startWithSample={startWithSample} showUploads={showUploads} onImportPending={setImportPending} addedPassages={entries.flatMap(entry => entry.passage ? [entry.passage] : [])} onAdd={(source, label, passage) => {
        const key = sequence.current++;
        setEntries(current => [...current, { key, source, label, passage }]);
        setLastAction(`Added ${label}.`);
        create.reset();
      }} />
      <form className="form-panel__form" onSubmit={submit} onChange={() => { if (create.isError) create.reset(); }}>
        {/* The draft comes first: what has been added is the evidence this form builds on (lab-12e item 8). */}
        <h3 className="dataset-builder__draft-title">Sources in reading order</h3>
        {entries.length === 0 ? <p className="field__help">Nothing added yet. Each source you add appears here, in the order the lab will read it.
          You can mix files, pasted text and Hugging Face sources.</p>
          : <p className="field__help">Switching source tabs keeps what you have added. The lab combines the selected text; it does not balance the amount from each source.</p>}
        {entries.length > 0 &&
          <ol className="source-list" aria-label="Sources in reading order">{entries.map(entry => <li key={entry.key}><span>{entry.label}</span>{" "}
            {uploadRecovery && entry.source.type === "upload" && <span className="field__help">Temporary upload ID: <code>{entry.source.id}</code> </span>}
            <button className="button button--small" type="button" aria-label={`Remove ${entry.label}`}
              data-action="datasets.new.remove_source" aria-describedby={removeHelp.control["aria-describedby"]}
              onClick={() => {
                setEntries(current => current.filter(item => item.key !== entry.key));
                setLastAction(`Removed ${entry.label}.`);
                create.reset();
              }}>Remove</button></li>)}</ol>}
        {entries.length > 0 && <ControlHelp {...removeHelp.help} />}
        <span className="visually-hidden" role="status">{lastAction}</span>
        {sources.some(source => source.type === "upload" || source.type === "outpost_mcp") && <p className="field__help">Uploaded sources remain temporary until the dataset is saved. An unfinished draft may need its sources imported again after a restart.</p>}
        <Explained id="datasets.new.name">
          {control => <div className="field"><span className="field__label"><label htmlFor={nameId}>Name</label> (required)</span>
            <input {...control} className="field__input" id={nameId} type="text" value={name} placeholder="Enter a dataset name" required
              aria-invalid={nameOver || undefined} aria-describedby={describedBy(control, nameLimit && nameLimitId)}
              onChange={event => setName(event.target.value)} />
            {nameLimit && <TextLimitNote id={nameLimitId} text={name.trim()} limit={nameLimit} />}</div>}
        </Explained>
        <DatasetCleaning />
        {/* Optional depth: the usual Python split needs no choice, so a first form
            does not open with Spark, UTF-8 and MiB. */}
        <details className="dataset-builder__advanced">
          <summary>Advanced: split processor, {processor === "spark" ? "Apache Spark" : "Python"}</summary>
          <DatasetProcessor processor={processor} onChange={setProcessor} limits={spark?.limits}
            issue={sparkIssue} issueId={processorIssueId}
            recheck={showRecheck ? { run: recheckSpark, pending: processors.isFetching } : undefined} />
        </details>
        <Explained id="datasets.new.private">
          {control => <label className="choice"><input {...control} type="checkbox" name="private" checked={privacyChoice ?? privateByDefault}
            onChange={event => setPrivacyChoice(event.target.checked)} />Mark this dataset private</label>}
        </Explained>
        <p className="field__help">A model can repeat private writing word for word. Consider who could read it before sharing,
          exporting or serving a model trained on notes. To check your own model, try Surprise on a passage or prompt with the start of a note.</p>
        {processor === "python" && sources.some(source => ["url", "public", "hub", "site"].includes(source.type)) &&
          <p className="note">Make dataset contacts the listed online sources. For Hugging Face it checks the selection again before fetching the chosen files.</p>}
        {importPending && <p role="status">Wait for selected ZIP files to finish adding before making the dataset.</p>}
        {missing && <p className="field__help" id={missingId}>{missing}</p>}
        <div className="form-panel__actions">
          <Explained action="datasets.new.make">
            {control => <button {...control} className="button button--primary" disabled={create.isPending || importPending || Boolean(missing) || blockedSpark}
              aria-describedby={[control["aria-describedby"], makeDescription].filter(Boolean).join(" ")}>
              {create.isPending ? "Making dataset…" : "Make dataset"}</button>}
          </Explained>
          <Explained action="datasets.new.cancel">
            {control => <button {...control} className="button" type="button" onClick={onCancel}>Cancel</button>}
          </Explained>
        </div>
        {create.isError && <ErrorState error={create.error} />}
        {create.error instanceof ApiError && create.error.code === "outpost_receipt_unavailable" && <p className="note">
          Choose Outpost library, connect to the same Outpost and select the passage again.
          Remove the old passage row before adding its replacement. This refreshes its local preview;
          it does not change Outpost.
        </p>}
        {uploadRecovery && <div className="note">
          <p>A temporary file is missing. Your dataset name and other source choices stay here.</p>
          <ol aria-label="Replace the missing upload">
            <li>Match the temporary upload ID in the error to the ID beside a source row. If the error gives no ID, keep your rows until you can tell which file is missing.</li>
            <li>Remove only that source row.</li>
            <li>Choose replacement files, then use <strong>Add source</strong> to put the replacement in the draft.</li>
            <li>Use <strong>Make dataset</strong> to try the build again.</li>
          </ol>
          <button className="button" type="button" data-no-explain="navigation" onClick={() => setShowUploads(value => value + 1)}>Choose replacement files</button>
        </div>}
      </form>
    </fieldset>
    <ExplainPanel topic="datasets_sources" fitted={plainTextContext(sources)} />
  </section>;
}
