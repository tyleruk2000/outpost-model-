/**
 * A histogram drawn as plain SVG: equal-width buckets from `min` to `max` and how
 * many values fall in each, as `training/loop.py` `histogram` counts them. Its width
 * follows its container; under it, a sentence says what it shows.
 */

import { useEffect, useRef, useState } from "react";
import type { Histogram as HistogramData } from "../api/types";
import { formatValue } from "./chart";
import "./Chart.css";

export interface HistogramProps {
  histogram: HistogramData;
  /** What the values are; the chart's accessible name. */
  label: string;
  /** Which `--series-N` colour the bars take. */
  colour?: number;
  height?: number;
}

const MARGIN = { top: 6, right: 8, bottom: 22, left: 8 };
const counts = new Intl.NumberFormat("en-GB");

/** The sentence under the chart: how many values, their range, and where most of them are. */
export function describeHistogram({ min, max, counts: buckets }: HistogramData): string {
  const total = buckets.reduce((sum, count) => sum + count, 0);
  if (!total) return "No values were counted.";
  if (max <= min) return `All ${counts.format(total)} values are ${formatValue(min)}.`;
  const highest = Math.max(...buckets);
  const modes = buckets.flatMap((count, index) => count === highest ? [index] : []);
  const width = (max - min) / buckets.length;
  if (modes.length > 1) {
    const ranges = modes.slice(0, 3).map(index => `${formatValue(min + index * width)} to ${formatValue(min + (index + 1) * width)}`);
    return `${counts.format(total)} values from ${formatValue(min)} to ${formatValue(max)}. ${counts.format(modes.length)} ranges tie at ${counts.format(highest)} values each. ${ranges.join(", ")}${modes.length > ranges.length ? ` and ${counts.format(modes.length - ranges.length)} more` : ""}.`;
  }
  const from = min + modes[0]! * width;
  return `${counts.format(total)} values from ${formatValue(min)} to ${formatValue(max)}; the most, ${counts.format(
    highest,
  )}, between ${formatValue(from)} and ${formatValue(from + width)}.`;
}

export function Histogram({ histogram, label, colour = 1, height = 120 }: HistogramProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(280);
  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => {
      const measured = entries[0]?.contentRect.width;
      if (measured && measured > 0) setWidth(Math.round(measured));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const { min, max, counts: buckets } = histogram;
  const plotWidth = Math.max(20, width - MARGIN.left - MARGIN.right);
  const plotHeight = Math.max(20, height - MARGIN.top - MARGIN.bottom);
  const highest = Math.max(1, ...buckets);
  const barWidth = plotWidth / Math.max(1, buckets.length);
  const bucketWidth = (max - min) / Math.max(1, buckets.length);
  // Where zero falls, if it is inside the range: weights and gradients centre on it.
  const zero = min < 0 && max > 0 ? (-min / (max - min)) * plotWidth : null;

  return (
    <figure className="histogram">
      <div className="histogram__plot" ref={ref}>
        <svg width={width} height={height} role="img" aria-label={label}>
          <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
            {/* Buckets are positions in a fixed order, so their index is their key. */}
            {buckets.map((count, index) => {
              const barHeight = (count / highest) * plotHeight;
              const from = min + index * bucketWidth;
              return (
                <rect
                  key={index}
                  className="histogram__bar"
                  x={(index * barWidth + 0.5).toFixed(1)}
                  y={(plotHeight - barHeight).toFixed(1)}
                  width={Math.max(0.5, barWidth - 1).toFixed(1)}
                  height={barHeight.toFixed(1)}
                  style={{ fill: `var(--series-${colour})` }}
                >
                  <title>
                    {max > min
                      ? `${formatValue(from)} to ${formatValue(from + bucketWidth)}: ${counts.format(count)}`
                      : `${formatValue(min)}: ${counts.format(count)}`}
                  </title>
                </rect>
              );
            })}
            <line className="chart__axis" x1={0} x2={plotWidth} y1={plotHeight} y2={plotHeight} />
            {zero !== null ? <line className="histogram__zero" x1={zero} x2={zero} y1={0} y2={plotHeight} /> : null}
            <g className="chart__tick">
              <text x={0} y={plotHeight + 15} textAnchor="start">
                {formatValue(min)}
              </text>
              {zero !== null && zero > 30 && plotWidth - zero > 30 ? (
                <text x={zero} y={plotHeight + 15} textAnchor="middle">
                  0
                </text>
              ) : null}
              <text x={plotWidth} y={plotHeight + 15} textAnchor="end">
                {formatValue(max)}
              </text>
            </g>
          </g>
        </svg>
      </div>
      <figcaption className="histogram__caption">{describeHistogram(histogram)}</figcaption>
    </figure>
  );
}
