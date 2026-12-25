/**
 * Keyboard focus that is not dropped when the control holding it is disabled (lab-j04).
 *
 * Many screens disable the button just pressed while its request runs. A browser cannot
 * keep focus on a disabled control, so it moves focus to the page body: a screen reader
 * loses its place and the next Tab starts again from the page's top. Seen in Chrome on
 * 25 December 2026 after Settings' Preview deletion.
 *
 * Rather than change each of the hundred-odd screens that do this, one keeper watches the
 * whole page. When the control that has focus is disabled (itself, or by a disabled
 * fieldset around it), focus moves to the nearest element around it that can take it,
 * made focusable for as long as it holds focus, so focus stays where the person was. When
 * the control is enabled again and focus has not moved, focus goes back to it. A screen
 * that moves focus somewhere better when its operation ends (a status line, a result)
 * still can: `focusIsLost` counts the held place as lost.
 */

const HELD = "data-focus-held";

/** True when nothing the person chose has focus: the page body, a disabled control, or a place the keeper holds. */
export function focusIsLost(doc: Document = document): boolean {
  const active = doc.activeElement;
  if (!active || active === doc.body) return true;
  if (active.hasAttribute(HELD)) return true;
  return active.matches(":disabled");
}

/** Watch `doc` for a focused control being disabled. Returns the function that stops watching. */
export function installFocusKeeper(doc: Document = document): () => void {
  const view = doc.defaultView;
  if (!view) return () => {};
  /** The element that last took focus, even if the browser has since moved focus to the body. */
  let last: Element | null = doc.activeElement === doc.body ? null : doc.activeElement;
  /** Where focus is held, for which control, and whether the keeper made it focusable. */
  let held: { holder: HTMLElement; control: HTMLElement; added: boolean } | null = null;

  const release = () => {
    if (!held) return;
    const { holder, added } = held;
    held = null;
    holder.removeAttribute(HELD);
    if (added) holder.removeAttribute("tabindex");
  };

  const onFocusIn = (event: FocusEvent) => {
    if (held && event.target !== held.holder) release();
    if (event.target instanceof view.Element && !(event.target as Element).hasAttribute(HELD)) last = event.target as Element;
  };

  // Focus leaving the held place (to another element or to nothing) ends the hold. An
  // enabled control left for nothing (a click on empty space) is forgotten, so being
  // disabled later does not pull focus back to it. A control being disabled is kept:
  // Chrome reports that as focus leaving it. So is focus kept while the window is away.
  const onFocusOut = (event: FocusEvent) => {
    if (held && event.target === held.holder) { release(); return; }
    if (event.target === last && event.relatedTarget === null && doc.hasFocus() && !(last as Element).matches(":disabled")) last = null;
  };

  /** Focus the nearest element above `from` that can take focus. */
  const hold = (control: HTMLElement, from: Element | null) => {
    for (let element = from; element && element !== doc.body && element !== doc.documentElement; element = element.parentElement) {
      if (!(element instanceof view.HTMLElement)) continue;
      const holder = element as HTMLElement;
      if (holder.matches(":disabled") || holder.closest("[inert]")) continue;
      const added = !holder.hasAttribute("tabindex");
      if (added) holder.setAttribute("tabindex", "-1");
      holder.setAttribute(HELD, "");
      holder.focus({ preventScroll: true });
      if (doc.activeElement === holder) {
        held = { holder, control, added };
        return;
      }
      holder.removeAttribute(HELD);
      if (added) holder.removeAttribute("tabindex");
    }
  };

  const observer = new view.MutationObserver(records => {
    for (const record of records) {
      const target = record.target;
      if (!(target instanceof view.HTMLElement)) continue;
      const changed = target as HTMLElement;
      const control = last;
      if (held && (changed === held.control || changed.contains(held.control))) {
        // Enabled again: give focus back if it is still held for this control.
        if (!held.control.matches(":disabled") && held.control.isConnected && doc.activeElement === held.holder) {
          const back = held.control;
          release();
          back.focus({ preventScroll: true });
        }
        continue;
      }
      if (!(control instanceof view.HTMLElement) || !(changed === control || changed.contains(control))) continue;
      if (!(control as HTMLElement).matches(":disabled")) continue;
      const active = doc.activeElement;
      // Only focus the browser dropped (or, where it keeps it, focus on the disabled control).
      if (active && active !== doc.body && active !== control) continue;
      hold(control as HTMLElement, changed.parentElement);
    }
  });
  observer.observe(doc.documentElement, { subtree: true, attributes: true, attributeFilter: ["disabled"] });
  doc.addEventListener("focusin", onFocusIn);
  doc.addEventListener("focusout", onFocusOut);
  return () => {
    observer.disconnect();
    doc.removeEventListener("focusin", onFocusIn);
    doc.removeEventListener("focusout", onFocusOut);
    release();
  };
}
