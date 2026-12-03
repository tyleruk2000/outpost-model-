/**
 * "New tokeniser": which dataset and method to fit, and how many entries to allow.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useEffect, useId, useRef, useState } from "react";
import { Link } from "react-router";
import type { TokeniserInfo, TokeniserType } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokenStrip } from "../../components/TokenStrip";
import { ReadyDatasetOption, UnavailableDatasets } from "../datasets/DatasetPickerOptions";
import { datasetIsUsable, datasetsQuery } from "../datasets/queries";
import { BPE_VOCAB, WORD_VOCAB, createTokeniser, tokenisersQuery, typeLabel } from "./queries";
import { exampleNewText, exampleTokens } from "./methodExample";
import { OtherTokenisers } from "./OtherTokenisers";

const methods = [
  { type: "char", why: "Use it to trace spelling in a small model. It reads each character in its own position. Unseen characters use the unknown ID." },
  { type: "word", why: "Known words occupy one position each. Spaces and punctuation stay separate. The unfamiliar spelling heloo uses the unknown piece � here." },
  { type: "bpe", why: "Many language models use pieces smaller than words. Byte-pair joins frequent neighbours to save positions and keeps the bytes it needs to spell new words." },
] as const;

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
  const [sizes, setSizes] = useState({ bpe: String(BPE_VOCAB.default), word: String(WORD_VOCAB.default) });
  const titleId = useId();
  const sizeHelpId = useId();
  const heading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    heading.current?.focus();
  }, []);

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
    create.mutate({ dataset_id: dataset.id, type, vocab_size: type === "char" ? null : Number(sizes[type]) });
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
      <label className="field tokeniser-builder__dataset">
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

  const sizeOk = type === "char" || sizes[type].trim() !== "";
  const limits = type === "bpe" ? BPE_VOCAB : WORD_VOCAB;

  return (
    <section className="form-panel tokeniser-builder" aria-labelledby={titleId}>
      <form className="form-panel__form" onSubmit={submit}>
        <h2 className="form-panel__title" id={titleId} ref={heading} tabIndex={-1}>
          New tokeniser
        </h2>
        {datasetField}
        <UnavailableDatasets items={unavailable} hasReady={list.length > 0} />
        <fieldset className="field">
          <legend className="field__label">Tokeniser type</legend>
          <p className="section__note"><strong>How would it cut <code>{exampleNewText}</code>?</strong> Each box takes one position in the model’s input. <code>␣</code> marks a space.</p>
          <div className="tokeniser-method-choices">
            {methods.map(method => {
              const label = typeLabel(method.type);
              const pieces = exampleTokens[method.type];
              return <div className="tokeniser-method-choice" key={method.type} data-chosen={type === method.type || undefined}>
                <label className="choice">
                  <input type="radio" name="type" checked={type === method.type} aria-describedby={`${titleId}-${method.type}-why`}
                    onChange={() => { setType(method.type); edited(); }} />
                  <strong>{label}</strong>
                </label>
                <TokenStrip tokens={pieces} label={`${label} example pieces`} showIds={false}
                  marks={method.type === "word" ? { 2: "unknown" } : undefined} />
                <p className="choice__help" id={`${titleId}-${method.type}-why`}><strong>{pieces.length} tokens.</strong> {method.why}</p>
              </div>;
            })}
          </div>
          <p className="section__note">The example uses three lines of <code>hello</code> followed by <code>help help</code> from the guided lesson. Your tokeniser learns its own vocabulary from the selected dataset’s training split.</p>
        </fieldset>
        <p className="section__note"><strong>Using a pretrained model?</strong> Keep the tokeniser supplied with it. Its splitting rules and the pieces assigned to its IDs must match the model’s weights.</p>
        <OtherTokenisers />
        {type !== "char" ? (
          <div className="field">
            <label className="field__label" htmlFor={`${titleId}-size`}>
              {type === "word" ? "Maximum vocabulary size" : "Vocabulary size"}
            </label>
            <input
              id={`${titleId}-size`}
              className="field__input field__input--mono field__input--short"
              type="number"
              min={limits.min}
              max={limits.max}
              step={1}
              value={sizes[type]}
              aria-describedby={sizeHelpId}
              onChange={(event) => {
                setSizes({ ...sizes, [type]: event.target.value });
                edited();
              }}
            />
            <span className="field__help" id={sizeHelpId}>
              {type === "bpe"
                ? `Choose ${formatCount(limits.min)} to ${formatCount(limits.max)} entries. The 256 bytes come first, plus one entry per learned merge. Fitting may stop sooner if no pair occurs twice.`
                : `Choose ${formatCount(limits.min)} to ${formatCount(limits.max)} entries, including the unknown ID. The remaining entries go to the most frequent eligible pieces from the fitting text.`}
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
      {create.isError && <div className="form-panel__aside"><ErrorState error={create.error} /></div>}
    </section>
  );
}
