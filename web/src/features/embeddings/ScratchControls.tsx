import { useInfiniteQuery } from "@tanstack/react-query";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { corpusApi, volatileReads, type Split } from "./api";
import { passageTitle, splitNames } from "./Passages";
import type { EncoderInput } from "./scratchApi";

export function StepSelect({ label, steps, value, select }: {
  label: string; steps: number[]; value: string; select: (step: string) => void;
}) {
  return <label>{label}
    <select value={value} onChange={event => select(event.target.value)}>
      <option value="">Choose a saved update</option>
      {value && !steps.some(step => String(step) === value) && <option value={value} disabled>Requested update {value} · unavailable</option>}
      {steps.map(step => <option value={step} key={step}>{step === 0 ? "Update 0 · starting weights" : `Update ${step}`}</option>)}
    </select>
  </label>;
}

export function SavedQuestionPicker({ label, bundle, split, allowFinal, value, select }: {
  label: string; bundle: string; split: Split | ""; allowFinal: boolean; value: string; select: (id: string) => void;
}) {
  const list = useInfiniteQuery({ ...volatileReads, queryKey: ["encoder-question-picker", bundle, split],
    queryFn: ({ signal, pageParam }) => corpusApi.questions(bundle, split, pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const rows = list.data?.pages.flatMap(page => page.items).filter(item => allowFinal || item.split !== "final") ?? [];
  return <div className="corpus-stack">
    <label>{label}
      <select value={value} disabled={!rows.length && !value} onChange={event => select(event.target.value)}>
        <option value="">Choose a question</option>
        {value && !rows.some(item => item.id === value) && <option value={value} disabled>Requested question · {value}</option>}
        {rows.map(item => <option value={item.id} key={item.id}>{item.text}</option>)}
      </select>
    </label>
    {list.isPending && <Loading label="Loading the saved questions" />}
    {list.isError && <ErrorState error={list.error} retry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())} />}
    {list.isSuccess && !rows.length && !list.hasNextPage && <Empty title="No available questions in this selection" />}
    {list.hasNextPage && !list.isFetchNextPageError && <button className="button" type="button" disabled={list.isFetchingNextPage}
      onClick={() => void list.fetchNextPage()}>Load more questions</button>}
  </div>;
}

function SavedPassagePicker({ label, bundle, value, select }: {
  label: string; bundle: string; value: string; select: (id: string) => void;
}) {
  const list = useInfiniteQuery({ ...volatileReads, queryKey: ["encoder-passage-picker", bundle],
    queryFn: ({ signal, pageParam }) => corpusApi.passages(bundle, "", "", pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: page => page.next_after });
  const rows = list.data?.pages.flatMap(page => page.items) ?? [];
  return <div className="corpus-stack">
    <label>{label}
      <select value={value} disabled={!rows.length && !value} onChange={event => select(event.target.value)}>
        <option value="">Choose a passage</option>
        {value && !rows.some(item => item.id === value) && <option value={value} disabled>Requested passage · {value}</option>}
        {rows.map(item => <option value={item.id} key={item.id}>{passageTitle(item)} · {splitNames[item.split]}</option>)}
      </select>
    </label>
    {list.isPending && <Loading label="Loading the saved passages" />}
    {list.isError && <ErrorState error={list.error} retry={() => void (list.isFetchNextPageError ? list.fetchNextPage() : list.refetch())} />}
    {list.isSuccess && !rows.length && <Empty title="No available saved passages" />}
    {list.hasNextPage && !list.isFetchNextPageError && <button className="button" type="button" disabled={list.isFetchingNextPage}
      onClick={() => void list.fetchNextPage()}>Load more passages</button>}
  </div>;
}

export function EncoderInputPicker({ bundle, input, change, optional = false, allowFinal }: {
  bundle: string; input: EncoderInput | null; change: (input: EncoderInput | null) => void; optional?: boolean; allowFinal: boolean;
}) {
  const side = optional ? "Comparison" : "Primary";
  return <div className="corpus-stack scratch-inset">
    <label>{side} input kind
      <select value={input?.kind ?? ""} onChange={event => {
        const kind = event.target.value;
        if (kind === "text") change({ kind, text: "" });
        else if (kind === "query" || kind === "passage") change({ kind, id: "" });
        else change(null);
      }}>
        {optional && <option value="">No comparison</option>}
        <option value="query">Saved question</option>
        <option value="passage">Saved passage</option>
        <option value="text">Your text</option>
      </select>
    </label>
    {input?.kind === "text" && <label>{optional ? "Comparison text" : "Text to inspect"}
      <textarea value={input.text} rows={3} spellCheck={false} autoComplete="off"
        onChange={event => change({ kind: "text", text: event.target.value })} />
    </label>}
    {input?.kind === "query" && <SavedQuestionPicker label={optional ? "Comparison question" : "Question to inspect"}
      bundle={bundle} split="" allowFinal={allowFinal} value={input.id} select={id => change({ kind: "query", id })} />}
    {input?.kind === "passage" && <SavedPassagePicker label={optional ? "Comparison passage" : "Passage to inspect"}
      bundle={bundle} value={input.id} select={id => change({ kind: "passage", id })} />}
  </div>;
}
