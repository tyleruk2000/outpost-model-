/**
 * "New tokeniser": which dataset and method to fit, and how many entries to allow.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ChangeEvent, type FormEvent, useEffect, useId, useRef, useState } from "react";
import { Link } from "react-router";
import type { TokeniserInfo, TokeniserType } from "../../api/types";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokenStrip } from "../../components/TokenStrip";
import { ReadyDatasetOption, UnavailableDatasets } from "../../components/DatasetPickerOptions";
import { datasetIsReady, datasetIsUsable, datasetsQuery } from "../../api/datasetQueries";
import { BPE_VOCAB, WORD_VOCAB, createTokeniser, tokenisersQuery, typeLabel } from "../../api/tokeniserQueries";
import { exampleNewText, exampleTokens } from "./methodExample";
import { OtherTokenisers } from "./OtherTokenisers";

const methods = [
  { type: "char", why: "Use it to trace spelling in a small model. It reads each character in its own position. Unseen characters use the unknown ID." },
  { type: "word", why: "Known words occupy one position each. Spaces and punctuation stay separate. The unfamiliar spelling heloo uses the unknown token � here." },
  { type: "bpe", why: "Many language models use tokens smaller than words. Byte-pair joins frequent neighbours to save positions and keeps the bytes it needs to spell new words." },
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
  // The dataset the person came from, when it cannot be used: say so rather than silently choosing another.
  const asked = datasetId ? unavailable.find((item) => item.id === datasetId) : undefined;
  const askedReason = !asked ? "" : datasetIsReady(asked) ? "its source cannot be reached"
    : asked.status === "building" ? "it is still building" : "its build failed";
  // A link to a dataset that is not in the list at all (deleted, or a mistyped address).
  const askedMissing = !!datasetId && datasets.isSuccess && !datasets.data.some((item) => item.id === datasetId);
  const instead = dataset ? ` ${dataset.name} is chosen instead.` : unavailable.length > (asked ? 1 : 0) ? " No other dataset can be used now either." : "";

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
    // The note about the asked-for dataset already says no other can be used.
    datasetField = asked || (askedMissing && unavailable.length) ? null : (
      <p className="note">
        {unavailable.length ? "No dataset can be used to make a tokeniser now." : <>A tokeniser learns from a dataset, and there is none yet. <Link to="/datasets">Make a dataset first</Link>.</>}
      </p>
    );
  else
    datasetField = (
      <Explained id="tokenisers.new.dataset">
      {control => <label className="field tokeniser-builder__dataset">
        <span className="field__label">Dataset</span>
        <select
          {...control}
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
      </label>}
      </Explained>
    );

  const typeHelp = useExplained("tokenisers.new.type");
  const sizeOk = type === "char" || sizes[type].trim() !== "";
  const limits = type === "bpe" ? BPE_VOCAB : WORD_VOCAB;

  /** The size field's attributes, shared by the byte-pair and whole-word inputs (each names its own entry). */
  const sizeInput = (describedBy: string) => ({
    id: `${titleId}-size`,
    className: "field__input field__input--mono field__input--short",
    type: "number",
    min: limits.min,
    max: limits.max,
    step: 1,
    value: type === "char" ? "" : sizes[type],
    "aria-describedby": `${describedBy} ${sizeHelpId}`,
    onChange: (event: ChangeEvent<HTMLInputElement>) => {
      if (type === "char") return;
      setSizes({ ...sizes, [type]: event.target.value });
      edited();
    },
  });

  return (
    <section className="form-panel tokeniser-builder" aria-labelledby={titleId}>
      <form className="form-panel__form" onSubmit={submit}>
        <h2 className="form-panel__title" id={titleId} ref={heading} tabIndex={-1}>
          New tokeniser
        </h2>
        {asked && <p className="note" role="status">
          {asked.name} cannot be used to make a tokeniser now: {askedReason}.{instead}
        </p>}
        {askedMissing && (dataset || unavailable.length > 0) && <p className="note" role="status">
          The dataset in the link cannot be found.{instead}
        </p>}
        {datasetField}
        <UnavailableDatasets items={unavailable} hasReady={list.length > 0} />
        <fieldset className="field">
          <legend className="field__label">Tokeniser type</legend>
          <ControlHelp {...typeHelp.help} />
          <p className="section__note"><strong>How would it cut <code>{exampleNewText}</code>?</strong> Each box takes one position in the model’s input. <code>␣</code> marks a space.</p>
          <div className="tokeniser-method-choices">
            {methods.map(method => {
              const label = typeLabel(method.type);
              const pieces = exampleTokens[method.type];
              return <div className="tokeniser-method-choice" key={method.type} data-chosen={type === method.type || undefined}>
                <label className="choice">
                  <input type="radio" name="type" data-explain="tokenisers.new.type" checked={type === method.type}
                    aria-describedby={`${typeHelp.control["aria-describedby"]} ${titleId}-${method.type}-why`}
                    onChange={() => { setType(method.type); edited(); }} />
                  <strong>{label}</strong>
                </label>
                <TokenStrip tokens={pieces} label={`${label} example tokens`} showIds={false}
                  marks={method.type === "word" ? { 2: "unknown" } : undefined} />
                <p className="choice__help" id={`${titleId}-${method.type}-why`}><strong>{pieces.length} tokens.</strong> {method.why}</p>
              </div>;
            })}
          </div>
          <p className="section__note">The example uses three lines of <code>hello</code> followed by <code>help help</code> from the guided lesson. Your tokeniser learns its own vocabulary from the selected dataset’s training split.</p>
        </fieldset>
        <p className="section__note"><strong>Using a pretrained model?</strong> Keep the tokeniser supplied with it. Its splitting rules and the tokens assigned to its IDs must match the model’s weights.</p>
        <OtherTokenisers />
        {type !== "char" ? (
          <Explained id={type === "word" ? "tokenisers.new.word_vocab_size" : "tokenisers.new.bpe_vocab_size"}>
            {control => <div className="field">
              <label className="field__label" htmlFor={`${titleId}-size`}>
                {type === "word" ? "Maximum vocabulary size" : "Vocabulary size"}
              </label>
              {type === "word"
                ? <input data-explain="tokenisers.new.word_vocab_size" {...sizeInput(control["aria-describedby"])} />
                : <input data-explain="tokenisers.new.bpe_vocab_size" {...sizeInput(control["aria-describedby"])} />}
              <span className="field__help" id={sizeHelpId}>
                {type === "bpe"
                  ? `Choose ${formatCount(limits.min)} to ${formatCount(limits.max)} entries. The 256 bytes come first, plus one entry per learned merge. Fitting may stop sooner if no pair occurs twice.`
                  : `Choose ${formatCount(limits.min)} to ${formatCount(limits.max)} entries, including the unknown ID. The remaining entries go to the most frequent eligible tokens from the fitting text.`}
              </span>
            </div>}
          </Explained>
        ) : null}
        <div className="form-panel__actions">
          <Explained action="tokenisers.new.make">
            {control => <button {...control} type="submit" className="button button--primary" disabled={!dataset || !sizeOk || create.isPending}>
              {create.isPending ? "Making it…" : "Make tokeniser"}
            </button>}
          </Explained>
          <Explained action="tokenisers.new.cancel">
            {control => <button {...control} type="button" className="button" onClick={onCancel}>
              Cancel
            </button>}
          </Explained>
        </div>
      </form>
      {create.isError && <div className="form-panel__aside"><ErrorState error={create.error} /></div>}
    </section>
  );
}
