/**
 * "New dataset": a name, and where the text comes from (a folder, pre-filled with a
 * checkout of Outpost beside this repository, or the built-in sample). A refusal is
 * shown beside the form with what to do.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import type { DatasetInfo } from "../../api/types";
import { ErrorState } from "../../components/StateViews";
import { createDataset, datasetsQuery, defaultSourceQuery } from "./queries";

type Source = "folder" | "sample";

export interface NewDatasetFormProps {
  onCreated: (dataset: DatasetInfo) => void;
  onCancel: () => void;
}

export function NewDatasetForm({ onCreated, onCancel }: NewDatasetFormProps) {
  const client = useQueryClient();
  const defaultSource = useQuery(defaultSourceQuery);
  const [name, setName] = useState("");
  const [source, setSource] = useState<Source>("folder");
  // Null until the person edits it: until then the folder is the suggested one.
  const [typedFolder, setTypedFolder] = useState<string | null>(null);
  const folder = typedFolder ?? defaultSource.data?.path ?? "";
  const titleId = useId();
  const noteId = useId();
  const folderId = useId();
  const helpId = useId();

  const create = useMutation({
    mutationFn: createDataset,
    onSuccess: (dataset) => {
      client.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, (list) => [dataset, ...(list ?? [])]);
      void client.invalidateQueries({ queryKey: datasetsQuery.queryKey });
      onCreated(dataset);
    },
  });

  const submit = (event: FormEvent) => {
    event.preventDefault();
    create.mutate({ name: name.trim(), source_dir: source === "folder" ? folder.trim() : null });
  };

  // Any change makes the last refusal out of date.
  const edited = () => {
    if (create.isError) create.reset();
  };

  const suggestedMissing = defaultSource.data && !defaultSource.data.exists && folder === defaultSource.data.path;
  // The suggestion could not be fetched: the field is left empty, so say why.
  const suggestionFailed = defaultSource.isError && typedFolder === null;
  const noted = (suggestedMissing || suggestionFailed) && source === "folder";
  const ready = name.trim() !== "" && (source === "sample" || folder.trim() !== "");

  return (
    <section className="form-panel" aria-labelledby={titleId}>
      <form className="form-panel__form" onSubmit={submit}>
        <h2 className="form-panel__title" id={titleId}>
          New dataset
        </h2>
        <label className="field">
          <span className="field__label">Name</span>
          <input
            className="field__input"
            type="text"
            value={name}
            placeholder="Outpost docs"
            onChange={(event) => {
              setName(event.target.value);
              edited();
            }}
          />
        </label>
        <fieldset className="field">
          <legend className="field__label">Text from</legend>
          <div className="choices">
            <label className="choice">
              <input
                type="radio"
                name="source"
                checked={source === "folder"}
                onChange={() => {
                  setSource("folder");
                  edited();
                }}
              />
              A folder of .md and .txt files
            </label>
            <label className="choice">
              <input
                type="radio"
                name="source"
                checked={source === "sample"}
                onChange={() => {
                  setSource("sample");
                  edited();
                }}
              />
              Use the built-in sample (about 20,000 characters)
            </label>
          </div>
        </fieldset>
        <div className="field">
          <label className="field__label" htmlFor={folderId}>
            Folder
          </label>
          <input
            id={folderId}
            className="field__input field__input--mono"
            type="text"
            value={folder}
            disabled={source === "sample"}
            spellCheck={false}
            aria-describedby={noted ? `${helpId} ${noteId}` : helpId}
            onChange={(event) => {
              setTypedFolder(event.target.value);
              edited();
            }}
          />
          <span className="field__help" id={helpId}>
            Every .md and .txt file under it is read; nothing in it is changed.
          </span>
        </div>
        {suggestedMissing && source === "folder" ? (
          <p className="note" id={noteId}>
            There is no folder at <code>{defaultSource.data?.path}</code>. To learn from Outpost's documentation, clone Outpost beside this
            repository, so that the <code>outpost</code> folder sits next to this one. Or name any other folder of text, or use the built-in
            sample.
          </p>
        ) : null}
        {suggestionFailed && source === "folder" ? (
          <p className="note" id={noteId}>
            The lab could not suggest a folder ({defaultSource.error instanceof Error ? defaultSource.error.message : "the server did not answer"}). Type the path of
            a folder of text, or use the built-in sample.
          </p>
        ) : null}
        <div className="form-panel__actions">
          <button type="submit" className="button button--primary" disabled={!ready || create.isPending}>
            {create.isPending ? "Reading the text…" : "Make dataset"}
          </button>
          <button type="button" className="button" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </form>
      <div className="form-panel__aside">{create.isError ? <ErrorState error={create.error} /> : null}</div>
    </section>
  );
}
