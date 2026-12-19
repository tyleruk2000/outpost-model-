import { useId } from "react";
import { ControlHelp, useExplained } from "../../../components/ControlHelp";
import { formatCount } from "../../../components/format";
import { frameGap } from "./savedFrames";
import "./savedPlayback.css";

export type PlaybackLabel = Readonly<{ step: number; label: string }>;

export function SavedPlayback({ frames, step, onStep, toggle, playing, notice, playDisabled = false, removed }: {
  frames: readonly PlaybackLabel[];
  step: number;
  onStep: (step: number) => void;
  toggle: () => void;
  playing: boolean;
  notice?: string;
  playDisabled?: boolean;
  /** Saves the run recorded whose files are gone, named where they fall in a gap. */
  removed?: readonly number[];
}) {
  const labelId = useId();
  const play = useExplained("microscope.playback.play", "action");
  const timeline = useExplained("microscope.playback.timeline");
  const descriptionId = useId();
  const at = frames.findIndex(frame => frame.step === step);
  const active = frames[at];
  const gap = frameGap(frames.map(frame => frame.step), step, removed);
  const move = (index: number) => {
    const next = frames[index];
    if (next && next.step !== step) onStep(next.step);
  };

  return <section className="saved-playback" aria-label="Saved-step playback">
    <div className="saved-playback__buttons">
    <div className="saved-playback__controls">
      <button type="button" className="button button--small" aria-label="Previous saved step" data-no-explain="navigation" disabled={at <= 0}
        onClick={() => move(at - 1)}>Previous</button>
      <button type="button" className="button button--small button--primary" {...play.control} data-action="microscope.playback.play"
        aria-label={playing ? "Pause playback" : "Play saved steps"}
        disabled={!playing && (!active || playDisabled || frames.length < 2)} onClick={toggle}>
        {playing ? "Pause" : "Play"}
      </button>
      <button type="button" className="button button--small" aria-label="Next saved step" data-no-explain="navigation"
        disabled={at < 0 || at >= frames.length - 1} onClick={() => move(at + 1)}>Next</button>
    </div>
    <ControlHelp {...play.help} />
    </div>
    <div className="saved-playback__track">
      <label htmlFor={labelId} className="visually-hidden">Saved step timeline</label>
      <input type="range" id={labelId} min={0} max={Math.max(0, frames.length - 1)} step={1}
        value={Math.max(0, at)} disabled={!active || frames.length < 2}
        data-explain="microscope.playback.timeline"
        aria-describedby={`${timeline.control["aria-describedby"]} ${descriptionId}`}
        aria-valuetext={active ? `${active.label}, ${formatCount(at + 1)} of ${formatCount(frames.length)}`
          : "Selected save unavailable"} onChange={event => move(Number(event.target.value))} />
      <p id={descriptionId} aria-live="polite">{active ? active.label : "Selected save unavailable"}{gap && ` · ${gap}`}</p>
      <ControlHelp {...timeline.help} />
    </div>
    {notice && <p role="status" className="saved-playback__notice">{notice}</p>}
    <details className="saved-playback__explanation">
      <summary>Why saved steps have gaps</summary>
      <p>A full checkpoint holds the weights and training state, such as the optimiser's stored values.
        A snapshot keeps the weights for inspection. Comparing saves shows how the model changed between them.
        A gap between consecutive saves leaves no weights to replay for the intervening updates.</p>
    </details>
  </section>;
}
