import { Explained } from "../../../components/ControlHelp";
import { useQuery } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../../api/client";
import type { TokeniserInfo } from "../../../api/types";
import { formatCount } from "../../../components/format";
import { Page } from "../../../components/Page";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { guideHref } from "../../../content/guideSlugs";
import { tokeniserName, useRecordNames, shortId } from "../../../components/recordNames";
import { tokenisersQuery } from "../../../api/tokeniserQueries";
import { CompareResults } from "./CompareResults";
import { compareTokenisers, MAX_CODE_POINTS, MAX_UTF8_BYTES, type Comparison } from "./compareApi";
import "./compare.css";

type Arm = "a" | "b";
type Selection = Record<Arm, string>;
type Status = { kind: "pending" } | { kind: "error"; error: unknown } | { kind: "ready"; result: Comparison };

function sizeOf(text: string) {
  let codePoints = 0;
  let validUnicode = true;
  for (const character of text) {
    codePoints += 1;
    const point = character.codePointAt(0)!;
    if (point >= 0xd800 && point <= 0xdfff) validUnicode = false;
  }
  return { codePoints, bytes: new TextEncoder().encode(text).length, validUnicode };
}

function ComparisonForm({ options, first }: { options: TokeniserInfo[]; first: string }) {
  const id = useId();
  const [selected, setSelected] = useState<Selection>({ a: first, b: "" });
  const [text, setText] = useState("");
  const [status, setStatus] = useState<Status>();
  const pins = useRef<Partial<Selection>>({});
  const names = useRecordNames();
  const active = useRef<AbortController | null>(null);
  const { codePoints, bytes, validUnicode } = sizeOf(text);
  const withinLimit = codePoints <= MAX_CODE_POINTS && bytes <= MAX_UTF8_BYTES;
  const hasPair = [selected.a, selected.b].every(value => options.some(option => option.id === value));
  // The server encodes an empty text or one tokeniser twice, but neither shows a learner a difference.
  const sameTwice = hasPair && selected.a === selected.b;
  const ready = hasPair && !sameTwice && codePoints > 0 && withinLimit && validUnicode;

  useEffect(() => () => active.current?.abort(), []);
  useEffect(() => {
    if (hasPair) return;
    active.current?.abort();
    active.current = null;
    setStatus(undefined);
  }, [hasPair]);

  function clear() {
    active.current?.abort();
    active.current = null;
    setStatus(undefined);
  }

  function choose(arm: Arm, value: string) {
    clear();
    delete pins.current[arm];
    setSelected(previous => ({ ...previous, [arm]: value }));
  }

  async function run(reload = false) {
    if (!ready || active.current) return;
    if (reload) pins.current = {};
    const controller = new AbortController();
    active.current = controller;
    setStatus({ kind: "pending" });
    try {
      const result = await compareTokenisers({
        text,
        a: { id: selected.a, expected_revision: pins.current.a },
        b: { id: selected.b, expected_revision: pins.current.b },
      }, codePoints, bytes, controller.signal);
      if (active.current !== controller) return;
      pins.current = { a: result.a.revision, b: result.b.revision };
      setStatus({ kind: "ready", result });
    } catch (error) {
      if (active.current === controller) setStatus({ kind: "error", error });
    } finally {
      if (active.current === controller) active.current = null;
    }
  }

  const armOptions = (arm: Arm) => <>
    <option value="">Choose a ready tokeniser</option>
    {selected[arm] && !options.some(option => option.id === selected[arm]) &&
      <option value={selected[arm]} disabled>Selected tokeniser unavailable</option>}
    {options.map(option => <option key={option.id} value={option.id}>
      {tokeniserName(option, names, { size: true })} · {shortId(option.id, "tokeniser")}
    </option>)}
  </>;

  const changed = status?.kind === "error" && status.error instanceof ApiError &&
    status.error.code === "tokeniser_compare_changed";
  return <div className="tokeniser-compare">
    <form className="section tokeniser-compare__form" onSubmit={event => { event.preventDefault(); void run(); }}>
      <div className="tokeniser-compare__selectors">
        <Explained id="tokenisers.compare.a">
          {control => <label className="field">
            <span className="field__label">Tokeniser A</span>
            <select {...control} className="field__input" value={selected.a} onChange={event => choose("a", event.currentTarget.value)}>
              {armOptions("a")}
            </select>
          </label>}
        </Explained>
        <Explained id="tokenisers.compare.b">
          {control => <label className="field">
            <span className="field__label">Tokeniser B</span>
            <select {...control} className="field__input" value={selected.b} onChange={event => choose("b", event.currentTarget.value)}>
              {armOptions("b")}
            </select>
          </label>}
        </Explained>
      </div>
      <Explained id="tokenisers.compare.text">
        {control => <label className="field">
          <span className="field__label">Text to compare</span>
          <textarea {...control} className="field__input" rows={3} value={text} spellCheck={false}
            aria-describedby={`${control["aria-describedby"]} ${id}-limit`} aria-invalid={!withinLimit || !validUnicode}
            onChange={event => { clear(); setText(event.currentTarget.value); }} />
        </label>}
      </Explained>
      <p id={`${id}-limit`} className="section__note">
        This comparison accepts up to {MAX_CODE_POINTS} code points and {MAX_UTF8_BYTES} UTF-8 bytes to keep both encodings and their token lists quick to inspect.
      </p>
      <div className="tokeniser-compare__submit">
        <Explained action="tokenisers.compare.run">
          {control => <button {...control} className="button button--primary" type="submit" disabled={!ready || status?.kind === "pending" || changed}>Compare</button>}
        </Explained>
        <span role="status" className="section__note">
          {formatCount(codePoints)} {codePoints === 1 ? "code point" : "code points"} · {formatCount(bytes)} UTF-8 {bytes === 1 ? "byte" : "bytes"}
        </span>
      </div>
      {codePoints === 0 && <p className="section__note">Type some text to compare: an empty text has no tokens to cut.</p>}
      {sameTwice && <p className="tokeniser-compare__invalid">Choose two different tokenisers: the same one twice cuts the text identically on both sides.</p>}
      {!withinLimit && <p className="tokeniser-compare__invalid">Shorten your text to compare.</p>}
      {!validUnicode && <p className="tokeniser-compare__invalid">Use valid Unicode text to compare.</p>}
    </form>
    {status?.kind === "pending" && <Loading label="Comparing the saved tokenisers" />}
    {status?.kind === "error" && <>
      <ErrorState error={status.error} retry={ready && !changed ? () => void run() : undefined} />
      {changed && <Explained action="tokenisers.compare.reload">
        {control => <button {...control} className="button" type="button" disabled={!ready} onClick={() => void run(true)}>Reload both and compare</button>}
      </Explained>}
    </>}
    {status?.kind === "ready" && hasPair && <CompareResults result={status.result} text={text} />}
  </div>;
}

export function TokeniserCompare() {
  const [search] = useSearchParams();
  const requested = search.get("a") ?? "";
  const first = /^[a-f0-9]{12}$/.test(requested) ? requested : "";
  const catalogue = useQuery(tokenisersQuery);
  const ready = catalogue.data?.filter(entry => entry.status === "ready" &&
    (entry.type === "char" || entry.type === "word" || entry.type === "bpe")) ?? [];
  return <Page title="Compare saved tokenisers" lede="See how two fitted vocabularies cut the same submitted text."
    actions={<Link className="button" to="/tokenisers">Back to tokenisers</Link>}>
    <p className="tokeniser-compare__intro">Two tokenisers can cut the same sentence into different tokens, with different ID numbers and a different count of tokens. <strong>To start:</strong> choose two tokenisers, type a short sentence and press Compare. Choosing a token on one side underlines the tokens on the other side that cover the same part of the text.</p>
    <p><Link to={guideHref("docs/compare-tokenisers.md")}>Compare from a terminal</Link></p>
    {catalogue.isPending ? <Loading label="Loading saved tokenisers" /> :
      catalogue.isError ? <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} /> :
        ready.length === 0 ? <Empty title="No ready saved tokenisers" hint="Make a tokeniser or wait for fitting to finish."
          action={<Link className="button" to="/tokenisers">Make a tokeniser</Link>} /> :
          <ComparisonForm key={first} first={first} options={ready} />}
  </Page>;
}
