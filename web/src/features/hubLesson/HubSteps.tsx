/**
 * The lesson's five steps as navigation, in the Panel index style (DESIGN.md, "Panel
 * index"): each step a link to its own address with one line on what it holds; the open
 * one in the button's on state with `aria-current="page"`. The arrow keys (and Home and
 * End) open the neighbouring step at once, keeping focus in the list. On a phone the
 * list folds into one button that names the open step ("Step 2 of 5: Read the code").
 *
 * `StepFrame` draws one step: its position, its title (focused when the step was chosen
 * from the list or the links under it, so keyboard focus follows the choice), its
 * content, then links to the steps either side.
 */
import { type KeyboardEvent, type MouseEvent, type ReactNode, useId, useLayoutEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router";

export type StepId = "card" | "code" | "run" | "yourself" | "kinds";

export interface StepInfo {
  id: StepId;
  title: string;
  line: string;
}

export const STEPS: readonly StepInfo[] = [
  { id: "card", title: "Read the card", line: "What the model is for, its size, licence and gating; download it." },
  { id: "code", title: "Read the code", line: "The example Python, one line at a time." },
  { id: "run", title: "Run it here", line: "Your picture and phrases in; the masks and their numbers out." },
  { id: "yourself", title: "Run it yourself", line: "The same run from Terminal, without the lab." },
  { id: "kinds", title: "Other kinds of model", line: "Other tasks, and a small open model for each." },
];

export const LESSON_PATH = "/hub-model";
export const stepPath = (id: StepId) => `${LESSON_PATH}/${id}`;

/** Set on a navigation that should move focus to the step's title. */
interface FocusState { focusStep?: boolean }

const STEP_KEYS: Record<string, (here: number, last: number) => number> = {
  ArrowDown: (here, last) => Math.min(last, here + 1),
  ArrowRight: (here, last) => Math.min(last, here + 1),
  ArrowUp: (here) => Math.max(0, here - 1),
  ArrowLeft: (here) => Math.max(0, here - 1),
  Home: () => 0,
  End: (_here, last) => last,
};

const plainClick = (event: MouseEvent) => event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;

/** The step list. `current` is null on the lesson's first screen, before any step is open. */
export function StepIndex({ current }: { current: StepId | null }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const list = useRef<HTMLElement>(null);
  const navigate = useNavigate();
  const here = STEPS.findIndex((step) => step.id === current);
  const summary = here >= 0 ? `Step ${here + 1} of ${STEPS.length}: ${STEPS[here]!.title}` : `The ${STEPS.length} steps`;

  const step = (event: KeyboardEvent<HTMLElement>) => {
    const move = STEP_KEYS[event.key];
    const from = (event.target as HTMLElement).getAttribute("data-step");
    if (!move || from === null) return;
    event.preventDefault();
    const at = STEPS.findIndex((s) => s.id === from);
    const next = STEPS[move(at, STEPS.length - 1)];
    if (next === undefined || next.id === from) return;
    navigate(stepPath(next.id), { replace: true });
    list.current?.querySelector<HTMLElement>(`[data-step="${next.id}"]`)?.focus();
  };

  return (
    <nav ref={list} className={open ? "hub-steps hub-steps--open" : "hub-steps"} aria-label="Steps of this lesson" onKeyDown={step}>
      <button type="button" className="hub-steps__toggle" aria-expanded={open} onClick={() => setOpen((was) => !was)}>
        {summary}
        <span className="hub-steps__chevron" aria-hidden="true">{open ? "▴" : "▾"}</span>
      </button>
      <div className="hub-steps__body">
        <p className="hub-steps__caption">One step at a time. The arrow keys open the next step.</p>
        <ol className="hub-steps__list">
          {STEPS.map((info, index) => {
            const isHere = info.id === current;
            const lineId = `${id}-${info.id}`;
            return (
              <li key={info.id}>
                <Link
                  to={stepPath(info.id)}
                  state={{ focusStep: true } satisfies FocusState}
                  className={isHere ? "hub-steps__link hub-steps__link--here selectable" : "hub-steps__link selectable"}
                  data-step={info.id}
                  aria-current={isHere ? "page" : undefined}
                  aria-label={info.title}
                  aria-describedby={lineId}
                  onClick={(event) => { if (plainClick(event)) setOpen(false); }}
                >
                  <span className="hub-steps__title"><span className="hub-steps__number" aria-hidden="true">{index + 1}</span>{info.title}</span>
                  <span className="hub-steps__line" id={lineId}>{info.line}</span>
                </Link>
              </li>
            );
          })}
        </ol>
      </div>
    </nav>
  );
}

/** One step: where it is among the five, its title, its content and the way on. */
export function StepFrame({ step, children }: { step: StepId; children: ReactNode }) {
  const location = useLocation();
  const heading = useRef<HTMLHeadingElement>(null);
  const at = STEPS.findIndex((s) => s.id === step);
  const info = STEPS[at]!;
  const before = STEPS[at - 1];
  const after = STEPS[at + 1];
  const focus = (location.state as FocusState | null)?.focusStep === true;
  useLayoutEffect(() => {
    if (focus) heading.current?.focus();
  }, [focus, location.key]);
  return (
    <section className="hub-step" aria-labelledby={`hub-step-${step}`}>
      <p className="hub-step__position">Step {at + 1} of {STEPS.length}</p>
      <h2 className="hub-step__title" id={`hub-step-${step}`} ref={heading} tabIndex={-1}>{info.title}</h2>
      {children}
      <nav className="hub-step__neighbours" aria-label="Neighbouring steps">
        {before ? <Link to={stepPath(before.id)} state={{ focusStep: true } satisfies FocusState}>
          <span aria-hidden="true">← </span>Previous: {before.title}
        </Link> : <Link to={LESSON_PATH}><span aria-hidden="true">← </span>Back to the start</Link>}
        {after ? <Link to={stepPath(after.id)} state={{ focusStep: true } satisfies FocusState} className="hub-step__next">
          Next: {after.title}<span aria-hidden="true"> →</span>
        </Link> : null}
      </nav>
    </section>
  );
}
