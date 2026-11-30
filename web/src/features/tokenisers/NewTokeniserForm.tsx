/**
 * "New tokeniser": which dataset to learn from, which type, and for byte-pair the
 * vocabulary size. A refusal is shown beside the form with what to do.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import { Link } from "react-router";
import type { TokeniserInfo, TokeniserType } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { ReadyDatasetOption, UnavailableDatasets } from "../datasets/DatasetPickerOptions";
import { datasetIsUsable, datasetsQuery } from "../datasets/queries";
import { BPE_VOCAB, createTokeniser, tokenisersQuery } from "./queries";
import { OtherTokenisers } from "./OtherTokenisers";

export interface NewTokeniserFormProps {
  /** The dataset to choose first, if the person came from one. */
  datasetId?: string | null;
  onCreated: (tokeniser: TokeniserInfo) => void;
  onCancel: () => void;
}

export function NewTokeniserForm({ datasetId, onCreated, onCancel }: NewTokeniserFormProps) {
  const client = useQueryClient();
  const datasets = useQuery(datasetsQuery);
  const [chosenDataset, setChosenDataset] = useState<string | null>(datasetId ?? null);
  const [type, setType] = useState<TokeniserType>("bpe");
  const [vocabSize, setVocabSize] = useState(String(BPE_VOCAB.default));
  const titleId = useId();
  const sizeHelpId = useId();

  const create = useMutation({
    mutationFn: createTokeniser,
    onSuccess: (tokeniser) => {
      client.setQueryData<TokeniserInfo[]>(tokenisersQuery.queryKey, (list) => [tokeniser, ...(list ?? [])]);
      void client.invalidateQueries({ queryKey: tokenisersQuery.queryKey });
      onCreated(tokeniser);
    },
  });

  const list = (datasets.data ?? []).filter(datasetIsUsable);
  const unavailable = (datasets.data ?? []).filter((item) => !datasetIsUsable(item));
  // The chosen dataset if it exists, else the newest.
  const dataset = list.find((item) => item.id === chosenDataset) ?? list[0];

  const edited = () => {
    if (create.isError) create.reset();
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!dataset) return;
    // The server checks the size and explains a bad one; the form only sends a number.
    create.mutate({ dataset_id: dataset.id, type, vocab_size: type === "bpe" ? Number(vocabSize) : null });
  };

  let datasetField;
  if (datasets.isPending) datasetField = <Loading label="Loading datasets" />;
  else if (datasets.isError) datasetField = <ErrorState error={datasets.error} retry={() => void datasets.refetch()} />;
  else if (list.length === 0)
    datasetField = (
      <p className="note">
        {unavailable.length ? "No dataset is ready to tokenise yet." : <>A tokeniser learns from a dataset, and there is none yet. <Link to="/datasets">Make a dataset first</Link>.</>}
      </p>
    );
  else
    datasetField = (
      <label className="field">
        <span className="field__label">Dataset</span>
        <select
          className="field__input"
          value={dataset?.id}
          onChange={(event) => {
            setChosenDataset(event.target.value);
            edited();
          }}
        >
          {list.map((item) => (
            <ReadyDatasetOption key={item.id} item={item} />
          ))}
        </select>
      </label>
    );

  const sizeOk = type === "char" || vocabSize.trim() !== "";

  return (
    <section className="form-panel" aria-labelledby={titleId}>
      <form className="form-panel__form" onSubmit={submit}>
        <h2 className="form-panel__title" id={titleId}>
          New tokeniser
        </h2>
        <p className="section__note">The lab currently offers two types, Character and Byte-pair. Both learn their vocabulary from the dataset’s training text. For an existing model, use its original tokeniser so each ID means the piece the model learned.</p>
        {datasetField}
        <UnavailableDatasets items={unavailable} hasReady={list.length > 0} />
        <fieldset className="field">
          <legend className="field__label">Type</legend>
          <div className="choices">
            <label className="choice">
              <input
                type="radio"
                name="type"
                checked={type === "bpe"}
                onChange={() => {
                  setType("bpe");
                  edited();
                }}
              />
              <span>
                Byte-pair <span className="choice__help">Starts with every byte, then joins frequent pairs. A common word can take fewer tokens as the vocabulary grows. Trains in the background.</span>
              </span>
            </label>
            <label className="choice">
              <input
                type="radio"
                name="type"
                checked={type === "char"}
                onChange={() => {
                  setType("char");
                  edited();
                }}
              />
              <span>
                Character <span className="choice__help">Each letter, space or punctuation mark takes one token. Characters missing from the training text share an unknown ID. Ready at once.</span>
              </span>
            </label>
          </div>
        </fieldset>
        <OtherTokenisers />
        {type === "bpe" ? (
          <div className="field">
            <label className="field__label" htmlFor={`${titleId}-size`}>
              Vocabulary size
            </label>
            <input
              id={`${titleId}-size`}
              className="field__input field__input--mono field__input--short"
              type="number"
              min={BPE_VOCAB.min}
              max={BPE_VOCAB.max}
              step={1}
              value={vocabSize}
              aria-describedby={sizeHelpId}
              onChange={(event) => {
                setVocabSize(event.target.value);
                edited();
              }}
            />
            <span className="field__help" id={sizeHelpId}>
              The 256 bytes plus one token per merge: {formatCount(BPE_VOCAB.min)} to {formatCount(BPE_VOCAB.max)}. Training may stop sooner
              if no pair of tokens occurs twice.
            </span>
          </div>
        ) : null}
        <div className="form-panel__actions">
          <button type="submit" className="button button--primary" disabled={!dataset || !sizeOk || create.isPending}>
            {create.isPending ? "Making it…" : "Make tokeniser"}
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
