/**
 * The timeline's scrubber: a slider over the steps read so far, with Play and Pause,
 * a step back and forward, and the speed. While more steps are being read it says how
 * many have arrived; Play waits at the last one until the next arrives.
 *
 * The left and right arrow keys step back and forward, Home and End go to the ends
 * and Space plays or pauses, anywhere on the page except where a control has its own
 * use for the key (a text box, a menu, the slider itself, a chart or map that moves
 * with the arrows), so typing and moving about a chart are never taken over.
 */

import { useEffect, useId, useRef } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";

/** How long each step stays on screen while playing at 1×, in milliseconds. */
export const FRAME_MS = 900;
export const SPEEDS = [0.5, 1, 2, 4] as const;
export type Speed = (typeof SPEEDS)[number];

/** Controls with their own use for the arrow keys: boxes, menus, sliders, lists of options. */
const OWN_ARROWS = "input, select, textarea, [contenteditable], [role='listbox'], [role='option'], [role='slider'], [role='application']";
/** Elements that Space presses. */
const PRESSED_BY_SPACE = "button, a, summary";

/**
 * Whether the element with focus has its own use for `key`, so the scrubber must
 * stand aside. Editable text and controls that declare their own arrows also own
 * keys from their descendants. Besides the
 * controls above, anything made focusable on purpose (a tab index of 0 or more) that is
 * not a button or link moves with the arrows: the map, a heatmap, a chart, a table
 * that scrolls sideways.
 */
export function ownsKey(target: Element | null, key: string): boolean {
  if (!(target instanceof HTMLElement || target instanceof SVGElement)) return false;
  if (target.closest("[contenteditable='true'], [contenteditable=''], [data-own-arrows]") || target.matches(OWN_ARROWS)) return true;
  const pressable = target.matches(PRESSED_BY_SPACE);
  const madeFocusable = target.hasAttribute("tabindex") && target.tabIndex >= 0;
  return key === " " ? pressable || madeFocusable : madeFocusable && !pressable;
}

export interface ScrubberProps {
  /** The steps that can be shown, in order. */
  steps: number[];
  /** The index in `steps` shown now. */
  index: number;
  onIndex: (index: number) => void;
  playing: boolean;
  onPlaying: (playing: boolean) => void;
  speed: Speed;
  onSpeed: (speed: Speed) => void;
  /** Steps still to read, and how many the timeline covers, while it loads. */
  loading?: { read: number; of: number } | null;
}

/** Advance `index` every frame while `playing`: to the end, then wait there while more load, else stop. */
export function usePlayer({ steps, index, onIndex, playing, onPlaying, speed, loading }: ScrubberProps) {
  // The latest callbacks, so the timer is not restarted when a parent passes new ones.
  const latest = useRef({ onIndex, onPlaying });
  latest.current = { onIndex, onPlaying };
  const waiting = loading !== null && loading !== undefined;
  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => {
      if (index < steps.length - 1) latest.current.onIndex(index + 1);
      else if (!waiting) latest.current.onPlaying(false);
    }, FRAME_MS / speed);
    return () => clearTimeout(timer);
    // `steps.length` restarts the wait once a new step has arrived.
  }, [playing, index, steps.length, speed, waiting]);
}

export function Scrubber(props: ScrubberProps) {
  const { steps, index, onIndex, playing, onPlaying, speed, onSpeed, loading } = props;
  const sliderId = useId();
  const speedId = useId();
  usePlayer(props);
  const last = steps.length - 1;
  const step = steps[index];

  const move = (to: number) => {
    onPlaying(false);
    onIndex(Math.max(0, Math.min(last, to)));
  };
  const play = () => {
    if (playing) onPlaying(false);
    else {
      // From the start, unless part-way through already.
      if (index >= last && !loading) onIndex(0);
      onPlaying(true);
    }
  };

  // Keys anywhere on the page, unless a control uses them itself.
  const keys = useRef({ move, play, index, last });
  keys.current = { move, play, index, last };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target instanceof Element ? event.target : null;
      if (ownsKey(target, event.key)) return;
      const { move: go, play: toggle, index: at, last: end } = keys.current;
      if (event.key === "ArrowLeft") go(at - 1);
      else if (event.key === "ArrowRight") go(at + 1);
      else if (event.key === "Home") go(0);
      else if (event.key === "End") go(end);
      else if (event.key === " ") toggle();
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="scrubber" role="group" aria-label="Steps of the run">
      <div className="scrubber__buttons">
        <button type="button" className="button button--small" data-no-explain="navigation" onClick={() => move(index - 1)} disabled={index <= 0} aria-label="Previous step">
          ‹ Back
        </button>
        <button type="button" className="button button--small button--primary scrubber__play" data-no-explain="view" onClick={play} disabled={steps.length < 2 && !loading}>
          {playing ? "Pause" : "Play"}
        </button>
        <button type="button" className="button button--small" data-no-explain="navigation" onClick={() => move(index + 1)} disabled={index >= last} aria-label="Next step">
          Next ›
        </button>
        <Explained id="runs.timeline.speed">
          {control => <label className="scrubber__speed" htmlFor={speedId}>
          <span className="scrubber__label">Speed</span>
          <select {...control} id={speedId} className="field__input field__input--short" value={speed} onChange={(event) => onSpeed(Number(event.target.value) as Speed)}>
            {SPEEDS.map((value) => (
              <option key={value} value={value}>
                {value}×
              </option>
            ))}
          </select>
        </label>}
        </Explained>
      </div>
      <div className="scrubber__track">
        <Explained id="runs.timeline.step">
          {control => <>
        <label className="visually-hidden" htmlFor={sliderId}>
          Step
        </label>
        <input
          {...control}
          id={sliderId}
          className="scrubber__slider"
          type="range"
          min={0}
          max={Math.max(0, last)}
          step={1}
          value={index}
          disabled={steps.length < 2}
          aria-valuetext={step === undefined ? "No steps yet" : `Step ${formatCount(step)}, ${index + 1} of ${steps.length}`}
          onChange={(event) => move(Number(event.target.value))}
        />
          </>}
        </Explained>
        <p className="scrubber__step" aria-live="polite">
          {step === undefined ? (
            "No steps read yet"
          ) : (
            <>
              Step <span className="num">{formatCount(step)}</span>{" "}
              <span className="scrubber__meta">
                · {index + 1} of {steps.length}
              </span>
            </>
          )}
        </p>
      </div>
      {loading ? (
        <div className="scrubber__loading" role="status">
          <progress className="scrubber__progress" max={loading.of || 1} value={loading.read} aria-label="Steps read" />
          <span>
            {loading.read === loading.of
              ? `${steps.length === loading.of ? "All " : ""}${formatCount(steps.length)} ${steps.length === 1 ? "step is" : "steps are"} on the scrubber. Waiting for the remaining views.`
              : `Read ${formatCount(loading.read)} of ${formatCount(loading.of)} steps; move through those here while the rest arrive.`}
          </span>
        </div>
      ) : null}
      <p className="scrubber__keys">← and → step, Space plays or pauses (when no box or chart has the keyboard).</p>
    </div>
  );
}
