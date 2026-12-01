import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useId, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import type { DatasetInfo, DatasetProcessor as Processor, DatasetProcessors, DatasetSource, NewDataset } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { ErrorState } from "../../components/StateViews";
import { cleaningFrom, DatasetCleaning } from "./DatasetCleaning";
import { DatasetProcessor, datasetProcessorsQuery, sparkSetupIssue, sparkSourceIssue } from "./DatasetProcessor";
import { validateHubSource } from "./HubSource";
import { createDataset, datasetsQuery } from "./queries";
import type { OutpostPassage } from "./SourceFields";
import { Sources } from "./Sources";
import "./sources.css";

export interface NewDatasetFormProps {
  onCreated: (dataset: DatasetInfo) => void;
  onCancel: () => void;
}

export function NewDatasetForm({ onCreated, onCancel }: NewDatasetFormProps) {
  const client = useQueryClient();
  const [name, setName] = useState("");
  const [importPending, setImportPending] = useState(false);
  const [entries, setEntries] = useState<{ key: number; source: DatasetSource; label: string; passage?: OutpostPassage }[]>([]);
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
  const sequence = useRef(0);
  const titleId = useId();
  const nameId = useId();
  const missingId = useId();
  const processorIssueId = useId();
  const missing = !entries.length
    ? (name.trim() ? "Add a source." : "Enter a dataset name and add a source.")
    : (name.trim() ? "" : "Enter a dataset name.");
  const [lastAction, setLastAction] = useState("");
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
    onSuccess: dataset => {
      client.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, list => [dataset, ...(list ?? [])]);
      void client.invalidateQueries({ queryKey: datasetsQuery.queryKey, exact: true });
      onCreated(dataset);
    },
  });
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (missing || blockedSpark || create.isPending || importPending) return;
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
    <h2 className="form-panel__title" id={titleId}>New dataset</h2>
    <fieldset className="dataset-builder__body" disabled={create.isPending}><legend className="visually-hidden">Dataset settings</legend>
      <Sources onImportPending={setImportPending} addedPassages={entries.flatMap(entry => entry.passage ? [entry.passage] : [])} onAdd={(source, label, passage) => {
        const key = sequence.current++;
        setEntries(current => [...current, { key, source, label, passage }]);
        setLastAction(`Added ${label}.`);
        create.reset();
      }} />
      <form className="form-panel__form" onSubmit={submit} onChange={() => { if (create.isError) create.reset(); }}>
        <div className="field"><span className="field__label"><label htmlFor={nameId}>Name</label> (required)</span>
          <input className="field__input" id={nameId} type="text" value={name} placeholder="Enter a dataset name" required
            onChange={event => setName(event.target.value)} /></div>
        <h3>Sources in reading order</h3>
        {entries.length === 0 ? <p className="field__help">Add a source to start your dataset.</p> :
          <ol className="source-list" aria-label="Sources in reading order">{entries.map(entry => <li key={entry.key}><span>{entry.label}</span>{" "}
            <button className="button button--small" type="button" aria-label={`Remove ${entry.label}`}
              onClick={() => {
                setEntries(current => current.filter(item => item.key !== entry.key));
                setLastAction(`Removed ${entry.label}.`);
                create.reset();
              }}>Remove</button></li>)}</ol>}
        <span className="visually-hidden" role="status">{lastAction}</span>
        <DatasetCleaning />
        <DatasetProcessor processor={processor} onChange={setProcessor} limits={spark?.limits}
          issue={sparkIssue} issueId={processorIssueId}
          recheck={showRecheck ? { run: recheckSpark, pending: processors.isFetching } : undefined} />
        <label className="choice"><input type="checkbox" name="private" checked={privacyChoice ?? privateByDefault}
          onChange={event => setPrivacyChoice(event.target.checked)} />Mark this dataset private</label>
        <p className="field__help">A model can repeat private writing word for word. Consider who could read it before sharing,
          exporting or serving a model trained on notes. To check your own model, try Surprise on a passage or prompt with the start of a note.</p>
        {processor === "python" && sources.some(source => ["url", "public", "hub", "site"].includes(source.type)) &&
          <p className="note">Make dataset contacts the listed online sources. For Hugging Face it checks the selection again before fetching the chosen files.</p>}
        {importPending && <p role="status">Wait for selected ZIP files to finish adding before making the dataset.</p>}
        {missing && <p className="field__help" id={missingId}>{missing}</p>}
        <div className="form-panel__actions">
          <button className="button button--primary" disabled={create.isPending || importPending || Boolean(missing) || blockedSpark}
            aria-describedby={makeDescription || undefined}>
            {create.isPending ? "Making dataset…" : "Make dataset"}</button>
          <button className="button" type="button" onClick={onCancel}>Cancel</button>
        </div>
        {create.isError && <ErrorState error={create.error} />}
      </form>
    </fieldset>
    <ExplainPanel topic="datasets_sources" />
  </section>;
}
