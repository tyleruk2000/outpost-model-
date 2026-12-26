import { useCallback, useRef, useState } from "react";

/**
 * The width of the element `ref` is put on, in whole pixels, kept up to date as it
 * changes; `fallback` until it is first measured. It is read as the element attaches,
 * before the first paint, and then followed with a ResizeObserver; where there is
 * none, that first reading stays. A zero measurement (the element hidden) keeps the
 * last width. The frames it measures have no padding, so `clientWidth` and the
 * observer's content width agree. The charts whose width follows their container use
 * it: LineChart, Histogram, the vocabulary map, the walkthrough's flow view and the
 * Tiny laboratory's function plot.
 *
 * `ref` is a callback ref, so the observer follows the element itself: a chart that
 * starts empty draws its frame only once its data comes, and an element that goes or
 * is replaced stops being observed (React calls the returned cleanup).
 */
export function useWidth(fallback: number) {
  const [width, setWidth] = useState(fallback);
  // The width last set, so an unchanged measurement does not render the chart again
  // (React may render once more before it bails out of an equal state).
  const current = useRef(fallback);
  const ref = useCallback((element: HTMLDivElement | null) => {
    if (!element) return;
    const take = (measured: number | undefined) => {
      if (!measured || measured <= 0) return;
      const rounded = Math.round(measured);
      if (rounded === current.current) return;
      current.current = rounded;
      setWidth(rounded);
    };
    // Set during the commit, so React renders again before the browser paints.
    take(element.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver((entries) => take(entries[0]?.contentRect.width));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}
