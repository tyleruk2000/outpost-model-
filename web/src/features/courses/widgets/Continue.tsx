/**
 * The person's newest run continues their phrase with `POST /api/generate`, once per
 * temperature listed, 40 new tokens each. Nothing is saved.
 */
import { useEffect, useRef, useState } from "react";
import type { RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { generate } from "../../explore/index.generate";
import { savedAt } from "./Odds";

export const NEW_TOKENS = 40;

export function Continue({ run, starter, temperatures, onRan }: { run: RunInfo; starter: string; temperatures: readonly number[]; onRan: () => void }) {
  const [phrase, setPhrase] = useState(starter);
  const [results, setResults] = useState<{ temperature: number; phrase: string; text: string }[]>([]);
  const [state, setState] = useState<{ busy: boolean; error: unknown }>({ busy: false, error: null });
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);
  const go = async () => {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setState({ busy: true, error: null });
    setResults([]);
    try {
      for (const temperature of temperatures) {
        let text = "";
        const done = await generate({ run_id: run.id, text: phrase, max_new_tokens: NEW_TOKENS, temperature },
          step => { text += step.token.text; setResults(current => [...current.filter(row => row.temperature !== temperature), { temperature, phrase, text }]); },
          controller.signal);
        if (done) setResults(current => [...current.filter(row => row.temperature !== temperature), { temperature, phrase, text: done.text.slice(phrase.length) }]);
      }
      setState({ busy: false, error: null });
      onRan();
    } catch (error) {
      if (!controller.signal.aborted) setState({ busy: false, error });
    }
  };
  return <div className="course-widget course-continue">
    <Explained id="courses.continue.phrase">
      {control => <label className="field">
        <span className="field__label">Your phrase</span>
        <input {...control} className="field__input" type="text" maxLength={120} autoComplete="off" value={phrase} onChange={event => setPhrase(event.target.value)} />
      </label>}
    </Explained>
    <Explained action="courses.continue.run">
      {control => <button {...control} type="button" className="button" disabled={state.busy || phrase.trim() === ""} onClick={() => void go()}>Continue my phrase</button>}
    </Explained>
    {state.busy && <Loading label="Your model is writing" />}
    {state.error ? <ErrorState error={state.error} retry={() => void go()} /> : null}
    {results.length > 0 && <ul className="course-continue__results" aria-live="polite">
      {[...results].sort((a, b) => a.temperature - b.temperature).map(row => <li key={row.temperature}>
        <span className="course-continue__label">At temperature {row.temperature}:</span>{" "}
        <span className="course-continue__text">{row.phrase}<mark className="course-continue__new">{row.text}</mark></span>
      </li>)}
    </ul>}
    <p className="course-widget__note">{savedAt(run)} The highlighted part is what it wrote, {NEW_TOKENS} tokens at most. Nothing is saved.</p>
  </div>;
}
