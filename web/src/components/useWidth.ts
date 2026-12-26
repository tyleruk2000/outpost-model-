import { useEffect, useRef, useState } from "react";

/**
 * The width of the element `ref` is put on, in whole pixels, kept up to date as it
 * changes; `fallback` until it is first measured, and always where there is no
 * ResizeObserver. A zero measurement (the element hidden) keeps the last width.
 * The charts whose width follows their container use it: LineChart, Histogram and
 * the vocabulary map.
 */
export function useWidth(fallback: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(fallback);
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
  return [ref, width] as const;
}
