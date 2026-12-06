import { useEffect, useId, useState, type ReactNode } from "react";
import { Explained } from "../../components/ControlHelp";
import { authoriseChatHandoff, selectChatHandoffStep, type ChatHandoff } from "./chatHandoff";
import { playbackPhases, ReplyPlaybackEvidence } from "./ReplyPlaybackEvidence";
import "./ReplyPlayback.css";
import { countNumber } from "../../components/partNumbers";

const lastPhase = playbackPhases.length - 1;
const delayMs = 1800;

export function ReplyPlayback({ receipt, playing, setPlaying, children }: {
  receipt: ChatHandoff;
  playing: boolean;
  setPlaying: (value: boolean) => void;
  children: ReactNode;
}) {
  const title = useId();
  const stage = useId();
  const [phase, setPhase] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [manual, setManual] = useState(() => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false);
  const { selected, point } = receipt;
  const turn = receipt.turns[selected.turn];
  const reply = turn?.role === "model" ? turn.reply : null;
  const count = reply?.steps.length ?? 0;
  const hasNext = selected.step + 1 < count;
  const atEnd = !hasNext && phase === lastPhase;
  const active = playing && !manual && !atEnd;

  useEffect(() => {
    if (!active) return;
    const timer = window.setTimeout(() => {
      if (!authoriseChatHandoff(receipt)) return;
      if (phase < lastPhase) {
        setPhase(phase + 1);
        if (!hasNext && phase + 1 === lastPhase) setPlaying(false);
      } else if (selectChatHandoffStep(receipt, receipt.selected.step + 1)) {
        setPhase(0);
      }
    }, delayMs / speed);
    return () => window.clearTimeout(timer);
  }, [active, hasNext, phase, receipt, setPlaying, speed]);

  function choosePhase(next: number) {
    setPlaying(false);
    setPhase(next);
  }

  function chooseToken(next: number) {
    setPlaying(false);
    if (selectChatHandoffStep(receipt, next)) setPhase(0);
  }

  if (!reply) return null;
  return <section className="reply-playback" aria-labelledby={title} data-static={manual || undefined}>
    <h2 className="section__title" id={title}>Reply playback</h2>
    <p>Watch how each recorded piece became part of the next input. The speed sets the reading pace.</p>
    <div className="reply-playback__controls" aria-label="Playback controls" role="group">
      <button className="button button--primary" type="button" data-no-explain="view" disabled={manual || atEnd} onClick={() => setPlaying(!active)}>{active ? "Pause" : "Play"}</button>
      <button className="button" type="button" data-no-explain="view" onClick={() => choosePhase(0)} disabled={!active && phase === 0}>Stop playback</button>
      <Explained id="chat.playback.speed">
        {control => <label className="reply-playback__setting">Speed
          <select {...control} className="field__input" value={speed} disabled={manual} onChange={event => setSpeed(Number(event.currentTarget.value))}>
            <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
          </select>
        </label>}
      </Explained>
      <Explained id="chat.playback.manual">
        {control => <label className="choice"><input {...control} type="checkbox" checked={manual} onChange={event => {
          setPlaying(false);
          setManual(event.currentTarget.checked);
        }} /> Manual mode</label>}
      </Explained>
    </div>
    <div className="reply-playback__controls" role="group" aria-label="Recorded token selection">
      <button className="button button--small" type="button" data-no-explain="selection" disabled={selected.step === 0} onClick={() => chooseToken(selected.step - 1)}>Previous token</button>
      <Explained id="chat.playback.token">
        {control => <label className="reply-playback__setting">Reply token
          <select {...control} className="field__input" value={selected.step} onChange={event => chooseToken(Number(event.currentTarget.value))}>
            {reply.steps.map((event, index) => <option key={index} value={index}>{index + 1} of {count} · ID {event.token.id}</option>)}
          </select>
        </label>}
      </Explained>
      <button className="button button--small" type="button" data-no-explain="selection" disabled={!hasNext} onClick={() => chooseToken(selected.step + 1)}>Next token</button>
    </div>
    <ol className="reply-playback__phases" aria-label="Phases of the recorded decision">
      {playbackPhases.map(({ label }, index) => <li key={label}>
        <button className="button button--small" type="button" data-no-explain="view" aria-current={phase === index ? "step" : undefined}
          aria-controls={stage} onClick={() => choosePhase(index)}>{label}</button>
        {index < lastPhase && <span aria-hidden="true">→</span>}
      </li>)}
    </ol>
    <div id={stage} className="reply-playback__stage">
      <div key={`${selected.step}/${phase}`} className="reply-playback__stage-content">
        <h3>{playbackPhases[phase]?.title}</h3>
        <ReplyPlaybackEvidence phase={phase} point={point} reply={reply} imported={receipt.imported}
          native={!receipt.imported && point.generation?.native_gpt === true} />
      </div>
    </div>
    <div className="reply-playback__controls" role="group" aria-label="Step between phases">
      <button className="button button--small" type="button" data-no-explain="view" disabled={phase === 0} onClick={() => choosePhase(phase - 1)}>Previous phase</button>
      <button className="button button--small" type="button" data-no-explain="view" disabled={phase === lastPhase} onClick={() => choosePhase(phase + 1)}>Next phase</button>
      <p className="visually-hidden" role="status" aria-live={active ? "off" : "polite"}>{playbackPhases[phase]?.title}, token {countNumber(selected.step)} of {count}</p>
    </div>
    {children}
  </section>;
}
