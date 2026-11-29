/**
 * A table that scrolls sideways inside its own box when it is wider than the screen,
 * so the page never does. It grows to its full height (no height cap): a list scrolls
 * with the page.
 *
 * The box is a labelled region (its table's caption, as `label`), so it can be found
 * and named. While the table is wider than the box it can also be focused, with a
 * visible ring, and scrolled with the arrow keys; while it fits, it is not a tab stop.
 */

import { type ReactNode, useLayoutEffect, useRef, useState } from "react";

export interface TableScrollProps {
  /** What the table is: its caption. */
  label: string;
  children: ReactNode;
}

export function TableScroll({ label, children }: TableScrollProps) {
  const ref = useRef<HTMLDivElement>(null);
  const [overflows, setOverflows] = useState(false);
  useLayoutEffect(() => {
    const box = ref.current;
    if (!box) return;
    // A pixel of slack: sub-pixel widths can leave scrollWidth one above clientWidth.
    const measure = () => setOverflows(box.scrollWidth > box.clientWidth + 1);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    // The box changes with the window; the table inside it with its rows.
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    for (const child of box.children) observer.observe(child);
    return () => observer.disconnect();
  }, []);
  return (
    <div ref={ref} className="table-scroll table-scroll--sideways" role="region" aria-label={label} tabIndex={overflows ? 0 : undefined}>
      {children}
    </div>
  );
}
