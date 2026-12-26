/**
 * The timeline's vocabulary map: Explore's map of the token embeddings, one frame per
 * saved step, each turned (or reflected) on the server to match one reference step and
 * never scaled, all drawn within the same bounds so a change in spread shows as one.
 *
 * While playing, the points glide from one frame to the next. The positions in
 * between are drawn, not read from the model, so the readout says so and hovering
 * names nothing until the frame is reached; with reduced motion, or when paused, the
 * map jumps straight to the step's own frame. Each frame's fit to the reference and
 * the share of the spread its two axes show are given beside it and charted over the
 * steps, so it can be seen when the picture starts to mean something.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import type { Token, VocabPoint } from "../../api/types";
import { formatProbability, formatCount } from "../../components/format";
import { ReproduceThis } from "../../components/ReproduceThis";
import { LineChart } from "../../components/LineChart";
import { boundsOf, VocabScatter } from "../explore/index.vocabMap";
import type { MapFrame, MapMeta } from "./timelineHelpers";

/** A fit above this means the frame shares little with the reference: its placement is a best guess. */
export const POOR_FIT = 0.5;

const fits = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** A frame's fit to the reference: "0.04", or "none" when the reference has no spread. */
export function formatFit(fit: number | null): string {
  return fit === null ? "none" : fits.format(fit);
}

/** Whether the person's system asks for less motion; follows a change of the setting. */
export function useReducedMotion(): boolean {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduced, setReduced] = useState(() => typeof window.matchMedia === "function" && window.matchMedia(query).matches);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const list = window.matchMedia(query);
    const onChange = () => setReduced(list.matches);
    list.addEventListener?.("change", onChange);
    return () => list.removeEventListener?.("change", onChange);
  }, []);
  return reduced;
}

type Points = { x: number; y: number }[];

/** `from` moved a share `t` (0 to 1) of the way to `to`, point by point. */
export function between(from: Points, to: Points, t: number): Points {
  return to.map((point, index) => {
    const start = from[index] ?? point;
    return { x: start.x + (point.x - start.x) * t, y: start.y + (point.y - start.y) * t };
  });
}

/** Eased so the points start and stop gently. */
function ease(t: number): number {
  return t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
}

/**
 * The points to draw for `target`: straight away, or (`glide`) moving there from where
 * they were over `duration` ms. Returns the points and whether they are part-way.
 */
function useGlide(target: Points | null, glide: boolean, duration: number): { points: Points | null; moving: boolean } {
  const [drawn, setDrawn] = useState<{ points: Points | null; moving: boolean }>({ points: target, moving: false });
  const current = useRef<Points | null>(target);
  useEffect(() => {
    if (target === null || current.current === null || !glide || typeof requestAnimationFrame !== "function") {
      current.current = target;
      setDrawn({ points: target, moving: false });
      return;
    }
    const from = current.current;
    if (from === target) return;
    let start: number | null = null;
    let frame = requestAnimationFrame(function tick(now) {
      start ??= now;
      const t = Math.min(1, (now - start) / duration);
      const points = t >= 1 ? target : between(from, target, ease(t));
      current.current = points;
      setDrawn({ points, moving: t < 1 });
      if (t < 1) frame = requestAnimationFrame(tick);
    });
    return () => {
      cancelAnimationFrame(frame);
    };
  }, [target, glide, duration]);
  return drawn;
}

export interface TimelineMapProps {
  snippetRunId?: string | null;
  meta: MapMeta;
  /** The final step on the page's current list, which can change as newer steps are read. */
  lastCoveredStep?: number;
  frames: { step: number; frame: MapFrame }[];
  /** The step on the scrubber. */
  step: number;
  /** Whether that step's map could not be read (its file gone or broken). */
  missing: boolean;
  /** The prompt's tokens, labelled on the map (those the map draws), and the chosen one. */
  labels: Token[];
  position: number;
  playing: boolean;
  /** How long each step is shown while playing, so a glide ends before the next. */
  frameMs: number;
  /** Whether more steps are still to come: the range drawn may widen when they do. */
  loading?: boolean;
}

export function TimelineMap({ snippetRunId, meta, lastCoveredStep, frames, step, missing, labels, position, playing, frameMs, loading = false }: TimelineMapProps) {
  const reduced = useReducedMotion();
  const at = frames.find((one) => one.step === step);
  const target = at ? at.frame.points : null;
  // One range for every frame read: a frame drawn smaller has embeddings closer together.
  const bounds = useMemo(() => boundsOf(frames.map((one) => one.frame.points)), [frames]);
  const { points, moving } = useGlide(target, playing && !reduced, Math.min(600, frameMs * 0.6));
  const drawn: VocabPoint[] = useMemo(
    () => (points ?? []).map((point, index) => ({ id: meta.tokens[index]?.id ?? index, text: meta.tokens[index]?.text ?? "", ...point })),
    [points, meta.tokens],
  );
  const reference = meta.reference_step;
  const series = useMemo(
    () => [
      { name: "Fit to the reference (0 is exact)", points: frames.flatMap(({ step: x, frame }) => (frame.fit === null ? [] : [{ x, y: frame.fit }])), dots: true },
      { name: "Spread the two axes show", points: frames.map(({ step: x, frame }) => ({ x, y: frame.explained })), dots: true, dash: "6 3" },
    ],
    [frames],
  );
  const markers = useMemo(() => [{ x: step, label: `step ${formatCount(step)}` }], [step]);
  // Ids the map draws: a token past the first `shown` is not on it.
  const onMap = labels.filter((token) => token.id < meta.shown);
  const chosen = labels[position];
  const mapPosition = chosen ? onMap.indexOf(chosen) : -1;

  return (
    <div className="timeline-map">
      <p className="timeline__note">
        Every frame is turned, or turned over, to lie as close as it can to reference step <span className="num">{formatCount(reference)}</span>.
        A turn keeps distances between points. Both axes are drawn to the same scale.{" "}
        {meta.final === lastCoveredStep && reference !== meta.final ? (
          <>
            Step <span className="num">{formatCount(meta.final)}</span> could not be opened when the map was first read. Step {formatCount(reference)} became its reference.{" "}
          </>
        ) : null}
        {meta.chosen_by === "first" ? (
          <>
            The first <span className="num">{formatCount(meta.shown)}</span> of the <span className="num">{formatCount(meta.of)}</span> tokens are drawn (by id).
          </>
        ) : (
          <>
            All <span className="num">{formatCount(meta.of)}</span> tokens are drawn.
          </>
        )}
        {loading ? " Until every step has been read, the picture may rescale as wider frames arrive." : ""}
      </p>
      {at && points ? (
        <>
          <p className="timeline__figures" aria-live="polite">
            {moving ? "Arriving at step" : "Step"} <span className="num">{formatCount(step)}</span>: fit to step {formatCount(reference)} <span className="num">{formatFit(at.frame.fit)}</span> (0 is exact) · the
            two axes show <span className="num">{formatProbability(at.frame.explained)}</span> of the spread
          </p>
          {at.frame.fit !== null && at.frame.fit > POOR_FIT ? (
            <p className="note">
              This frame lies far from step {formatCount(reference)} even after the best turn. The fit counts a difference in size as well as in shape: usually such a frame is
              still near its random start, smaller, and lying in a different plane of the embeddings, so where its points sit means little beside the later frames.
            </p>
          ) : null}
          <VocabScatter
            points={drawn}
            tokens={onMap}
            position={mapPosition}
            bounds={bounds}
            equalScale
            moving={moving}
            caption={
              <>
                Step {formatCount(step)}: {formatCount(drawn.length)} tokens placed by the two directions in which that step's embeddings differ most, turned to match step{" "}
                {formatCount(reference)}; the prompt's tokens are labelled.
              </>
            }
          />
        </>
      ) : (
        <p className="timeline__note" role="status">
          {missing ? `Step ${formatCount(step)}'s file could not be opened, so it has no map.` : `The map of step ${formatCount(step)} has not been read yet.`}
        </p>
      )}
      {snippetRunId && at ? <ReproduceThis name="timeline_map" request={{ run_id: snippetRunId, step, reference_step: reference }} /> : null}
      <LineChart series={series} xLabel="Step" yLabel="Fit and spread" markers={markers} height={160} formatY={(value) => fits.format(value)} />
    </div>
  );
}
