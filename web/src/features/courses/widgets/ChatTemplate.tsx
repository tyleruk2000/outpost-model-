/**
 * The person's own system line and message, laid out as the lab's chat lays them out for
 * their newest model (`POST /api/courses/chat-script`: the chat's own
 * `script_with_system`, with the run's tokeniser; nothing runs). Each line of the script
 * is drawn with its tokens and their IDs.
 */
import { useMutation } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import { api } from "../../../api/client";
import type { RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState } from "../../../components/StateViews";
import { shownToken } from "./Odds";

export interface ScriptSegment { kind: "system" | "you" | "model" | "cue"; turn: number; start: number; tokens: number }
export interface ChatScript { run_id: string; prompt: string; tokens: { id: number; text: string }[]; segments: ScriptSegment[]; unknown_id: number | null }

export function chatScript(run: RunInfo, system: string, message: string, signal?: AbortSignal) {
  return api.post<ChatScript>("/api/courses/chat-script", { run_id: run.id, system, message }, { signal });
}

const LINE_NAMES: Record<ScriptSegment["kind"], string> = { system: "System line", you: "Your message", model: "Model's line", cue: "Where the reply begins" };

/** The script, line by line, each token with its ID. */
export function ScriptLines({ script, label }: { script: ChatScript; label: string }) {
  return <ol className="course-script" aria-label={label}>
    {script.segments.map(segment => <li key={`${segment.kind}-${segment.start}`} className="course-script__line" data-kind={segment.kind}>
      <span className="course-script__name">{LINE_NAMES[segment.kind]}, tokens {segment.start} to {segment.start + segment.tokens - 1}</span>
      <span className="course-script__tokens">
        {script.tokens.slice(segment.start, segment.start + segment.tokens).map((token, index) => <span key={index} className="course-script__token">
          <span className="course-token">{shownToken(token.text)}</span><span className="num">{token.id}</span>
        </span>)}
      </span>
    </li>)}
  </ol>;
}

export function ChatTemplateWidget({ run, onRan }: { run: RunInfo; onRan: () => void }) {
  const [system, setSystem] = useState("Answer in one short sentence.");
  const [message, setMessage] = useState("Where is the torch?");
  const systemId = useId(), messageId = useId();
  const script = useMutation({ mutationFn: () => chatScript(run, system, message) });
  const submit = (event: FormEvent) => { event.preventDefault(); if (message.trim()) { script.mutate(); onRan(); } };
  return <figure className="course-widget">
    <form className="course-script__form" onSubmit={submit}>
      <Explained id="courses.script.system">
        {control => <label className="field" htmlFor={systemId}>
          <span className="field__label">System line</span>
          <input {...control} id={systemId} className="field__input" type="text" maxLength={200} value={system} onChange={event => setSystem(event.target.value)} />
        </label>}
      </Explained>
      <Explained id="courses.script.message">
        {control => <label className="field" htmlFor={messageId}>
          <span className="field__label">Your message</span>
          <textarea {...control} id={messageId} className="field__input" rows={2} maxLength={200} value={message} onChange={event => setMessage(event.target.value)} />
        </label>}
      </Explained>
      <Explained action="courses.script.show">
        {control => <button {...control} type="submit" className="button button--primary" disabled={!message.trim() || script.isPending}>Show the script</button>}
      </Explained>
    </form>
    {script.isError && <ErrorState error={script.error} retry={() => script.mutate()} />}
    {script.data && <div className="course-script__result" role="status">
      <p>The exact text, {script.data.tokens.length.toLocaleString("en-GB")} tokens in all:</p>
      <pre className="course-script__text">{script.data.prompt}</pre>
      <ScriptLines script={script.data} label="The script line by line, each token with its ID" />
      <Unknown script={script.data} />
    </div>}
    <figcaption>Laid out by the lab's chat, as its chat API does with a system message, with the tokeniser of your newest run ({run.id}). Nothing is run and nothing is saved.</figcaption>
  </figure>;
}

/** The tokeniser's unknown token, shown "�" (character and word tokenisers; byte-pair has none), when the script holds it. */
function Unknown({ script }: { script: ChatScript }) {
  const unknown = script.tokens.filter(token => token.id === script.unknown_id);
  if (unknown.length === 0) return null;
  return <p className="course-widget__note">“�” is your tokeniser's unknown token, ID {script.unknown_id}: {unknown.length.toLocaleString("en-GB")} of the script's {unknown.length === 1 ? "tokens is" : "tokens are"} text it has no entry for, and your model reads {unknown.length === 1 ? "it" : "each of them"} as that one ID.</p>;
}
