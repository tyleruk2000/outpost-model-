import { useInfiniteQuery } from "@tanstack/react-query";
import { type ChangeEvent, useEffect, useRef } from "react";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { corpusApi, volatileReads, type Split } from "./api";
import { passageTitle, splitNames } from "./Passages";
import type { EncoderInput } from "./scratchApi";

/** A saved-update picker: the inspected update, or the earlier or later of two compared. */
export function StepSelect({ use, steps, value, select }: {
  use: "saved" | "earlier" | "later"; steps: number[]; value: string; select: (step: string) => void;
}) {
  const change = (event: ChangeEvent<HTMLSelectElement>) => select(event.target.value);
  const options = <>
    <option value="">Choose a saved update</option>
    {value && !steps.some(step => String(step) === value) && <option value={value} disabled>Requested update {value} · unavailable</option>}
    {steps.map(step => <option value={step} key={step}>{step === 0 ? "Update 0 · starting weights" : `Update ${step}`}</option>)}
  </>;
  if (use === "earlier") return <Explained id="embeddings.ranks.earlier">{control => <label>Earlier saved update
    <select {...control} value={value} onChange={change}>{options}</select>
  </label>}</Explained>;
  if (use === "later") return <Explained id="embeddings.ranks.later">{control => <label>Later saved update
    <select {...control} value={value} onChange={change}>{options}</select>
  </label>}</Explained>;
  return <Explained id="embeddings.step.saved">{control => <label>Saved update
    <select {...control} value={value} onChange={change}>{options}</select>
  </label>}</Explained>;
}

/** A saved-question picker: the inspected question, the comparison question, or the evaluated question. */
export function SavedQuestionPicker({ use, bundle, split, allowFinal, value, select, preselectFirst = false }: {
  use: "primary" | "against" | "evaluation"; bundle: string; split: Split | ""; allowFinal: boolean; value: string; select: (id: string) => void;
  /** Choose the first listed question once, when nothing is chosen yet. Choosing computes nothing. */
  preselectFirst?: boolean;
}) {
  const list = useInfiniteQuery({ ...volatileReads, queryKey: ["encoder-question-picker", bundle, split],
    queryFn: ({ signal, pageParam }) => corpusApi.questions(bundle, split, pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const rows = list.data?.pages.flatMap(page => page.items).filter(item => allowFinal || item.split !== "final") ?? [];
  const change = (event: ChangeEvent<HTMLSelectElement>) => select(event.target.value);
  // Once only: a person who goes back to "Choose a question" keeps that choice.
  const preselected = useRef(false);
  const first = rows[0]?.id;
  useEffect(() => {
    if (!preselectFirst || preselected.current || !first) return;
    preselected.current = true;
    if (!value) select(first);
  }, [preselectFirst, first, value, select]);
  const options = <>
    <option value="">Choose a question</option>
    {value && !rows.some(item => item.id === value) && <option value={value} disabled>Requested question · {value}</option>}
    {rows.map(item => <option value={item.id} key={item.id}>{item.text}</option>)}
  </>;
  const disabled = !rows.length && !value;
  return <div className="corpus-stack">
    {use === "evaluation"
      ? <Explained id="embeddings.ranks.question">{control => <label>Saved evaluation question
        <select {...control} value={value} disabled={disabled} onChange={change}>{options}</select>
      </label>}</Explained>
      : use === "against"
        ? <Explained id="embeddings.inspect.against_question">{control => <label>Comparison question
          <select {...control} value={value} disabled={disabled} onChange={change}>{options}</select>
        </label>}</Explained>
        : <Explained id="embeddings.inspect.primary_question">{control => <label>Question to inspect
          <select {...control} value={value} disabled={disabled} onChange={change}>{options}</select>
        </label>}</Explained>}
    {list.isPending && <Loading label="Loading the saved questions" />}
    {list.isError && <ErrorState error={list.error} retry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())} />}
    {list.isSuccess && !rows.length && !list.hasNextPage && <Empty title="No available questions in this selection" />}
    {list.hasNextPage && !list.isFetchNextPageError && <button className="button" type="button" data-no-explain="paging" disabled={list.isFetchingNextPage}
      onClick={() => void list.fetchNextPage()}>Load more questions</button>}
  </div>;
}

function SavedPassagePicker({ against, bundle, value, select }: {
  against: boolean; bundle: string; value: string; select: (id: string) => void;
}) {
  const list = useInfiniteQuery({ ...volatileReads, queryKey: ["encoder-passage-picker", bundle],
    queryFn: ({ signal, pageParam }) => corpusApi.passages(bundle, "", "", pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const rows = list.data?.pages.flatMap(page => page.items) ?? [];
  const change = (event: ChangeEvent<HTMLSelectElement>) => select(event.target.value);
  const options = <>
    <option value="">Choose a passage</option>
    {value && !rows.some(item => item.id === value) && <option value={value} disabled>Requested passage · {value}</option>}
    {rows.map(item => <option value={item.id} key={item.id}>{passageTitle(item)} · {splitNames[item.split]}</option>)}
  </>;
  const disabled = !rows.length && !value;
  return <div className="corpus-stack">
    {against
      ? <Explained id="embeddings.inspect.against_passage">{control => <label>Comparison passage
        <select {...control} value={value} disabled={disabled} onChange={change}>{options}</select>
      </label>}</Explained>
      : <Explained id="embeddings.inspect.primary_passage">{control => <label>Passage to inspect
        <select {...control} value={value} disabled={disabled} onChange={change}>{options}</select>
      </label>}</Explained>}
    {list.isPending && <Loading label="Loading the saved passages" />}
    {list.isError && <ErrorState error={list.error} retry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())} />}
    {list.isSuccess && !rows.length && <Empty title="No available saved passages" />}
    {list.hasNextPage && !list.isFetchNextPageError && <button className="button" type="button" data-no-explain="paging" disabled={list.isFetchingNextPage}
      onClick={() => void list.fetchNextPage()}>Load more passages</button>}
  </div>;
}

export function EncoderInputPicker({ bundle, input, change, optional = false, allowFinal }: {
  bundle: string; input: EncoderInput | null; change: (input: EncoderInput | null) => void; optional?: boolean; allowFinal: boolean;
}) {
  const pick = (event: ChangeEvent<HTMLSelectElement>) => {
    const kind = event.target.value;
    if (kind === "text") change({ kind, text: "" });
    else if (kind === "query" || kind === "passage") change({ kind, id: "" });
    else change(null);
  };
  const kinds = <>
    {optional && <option value="">No comparison</option>}
    <option value="query">Saved question</option>
    <option value="passage">Saved passage</option>
    <option value="text">Your text</option>
  </>;
  const type = (event: ChangeEvent<HTMLTextAreaElement>) => change({ kind: "text", text: event.target.value });
  return <div className="corpus-stack scratch-inset">
    {optional
      ? <Explained id="embeddings.inspect.against_kind">{control => <label>Comparison input kind
        <select {...control} value={input?.kind ?? ""} onChange={pick}>{kinds}</select>
      </label>}</Explained>
      : <Explained id="embeddings.inspect.primary_kind">{control => <label>Primary input kind
        <select {...control} value={input?.kind ?? ""} onChange={pick}>{kinds}</select>
      </label>}</Explained>}
    {input?.kind === "text" && (optional
      ? <Explained id="embeddings.inspect.against_text">{control => <label>Comparison text
        <textarea {...control} value={input.text} rows={3} spellCheck={false} autoComplete="off" onChange={type} />
      </label>}</Explained>
      : <Explained id="embeddings.inspect.primary_text">{control => <label>Text to inspect
        <textarea {...control} value={input.text} rows={3} spellCheck={false} autoComplete="off" onChange={type} />
      </label>}</Explained>)}
    {input?.kind === "query" && <SavedQuestionPicker use={optional ? "against" : "primary"} preselectFirst={!optional}
      bundle={bundle} split="" allowFinal={allowFinal} value={input.id} select={id => change({ kind: "query", id })} />}
    {input?.kind === "passage" && <SavedPassagePicker against={optional}
      bundle={bundle} value={input.id} select={id => change({ kind: "passage", id })} />}
  </div>;
}
