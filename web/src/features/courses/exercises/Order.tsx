/**
 * Put in order: a list with Move up and Move down beside each item (focus follows the
 * item that moved), then Check. Wrong answers say how many are in place, and the right
 * order is one action away.
 */
import { type FormEvent, useLayoutEffect, useRef, useState } from "react";
import { GlossedText } from "../../../components/GlossedText";
import { COMMON } from "../../../content/courses/strings";
import { CheckButton, Feedback, Hint, type ExerciseContext } from "./shared";

/** A fixed starting order that is never the answer: the items sorted by a simple hash of their text. */
export function startingOrder(items: readonly string[]): string[] {
  const hash = (text: string) => [...text].reduce((sum, char) => (sum * 31 + char.codePointAt(0)!) % 9973, 7);
  const shuffled = [...items].sort((a, b) => hash(a) - hash(b) || a.localeCompare(b));
  if (shuffled.every((item, index) => item === items[index])) shuffled.push(shuffled.shift()!);
  return shuffled;
}

export function Order({ items, context }: { items: readonly string[]; context: ExerciseContext }) {
  const [order, setOrder] = useState(() => startingOrder(items));
  const [checked, setChecked] = useState<{ order: string[]; attempt: number } | null>(null);
  const [shown, setShown] = useState(false);
  const attempts = useRef(0);
  const moved = useRef<{ item: string; direction: "up" | "down" } | null>(null);
  const buttons = useRef(new Map<string, HTMLButtonElement | null>());
  useLayoutEffect(() => {
    if (!moved.current) return;
    const { item, direction } = moved.current;
    moved.current = null;
    const at = order.indexOf(item);
    // At the end of the list the button that moved it is unavailable: use the other one.
    const which = (direction === "up" && at === 0) || (direction === "down" && at === order.length - 1) ? (direction === "up" ? "down" : "up") : direction;
    buttons.current.get(`${item}:${which}`)?.focus();
  }, [order]);
  const move = (index: number, direction: "up" | "down") => {
    const target = direction === "up" ? index - 1 : index + 1;
    if (target < 0 || target >= order.length) return;
    moved.current = { item: order[index]!, direction };
    setChecked(null);
    setOrder(current => {
      const next = [...current];
      [next[index], next[target]] = [next[target]!, next[index]!];
      return next;
    });
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    attempts.current += 1;
    setChecked({ order, attempt: attempts.current });
    setShown(false);
    context.record(order.every((item, index) => item === items[index]) ? "right" : "wrong");
  };
  const inPlace = checked ? checked.order.filter((item, index) => item === items[index]).length : 0;
  const right = checked !== null && inPlace === items.length;
  return <form className="course-exercise" onSubmit={submit}>
    <p className="course-exercise__prompt">{context.gloss("prompt")}</p>
    <ol className="course-order">
      {order.map((item, index) => <li key={item} className="course-order__item">
        <span className="course-order__number" aria-hidden="true">{index + 1}</span>
        <span className="course-order__text"><GlossedText text={item} terms={COMMON} />
          {checked && checked.order[index] === item && items[index] === item && <span className="course-order__place"> · in place</span>}</span>
        <span className="course-order__moves">
          <button type="button" className="button button--small" data-no-explain="selection" aria-label={`Move “${item}” up`} disabled={index === 0}
            ref={node => { buttons.current.set(`${item}:up`, node); }} onClick={() => move(index, "up")}>↑</button>
          <button type="button" className="button button--small" data-no-explain="selection" aria-label={`Move “${item}” down`} disabled={index === order.length - 1}
            ref={node => { buttons.current.set(`${item}:down`, node); }} onClick={() => move(index, "down")}>↓</button>
        </span>
      </li>)}
    </ol>
    <div className="course-exercise__actions"><CheckButton /></div>
    <Hint>{context.gloss("hint")}</Hint>
    {checked && <Feedback verdict={right ? "right" : "wrong"} attempt={checked.attempt} recordError={context.recordError} retryRecord={context.retryRecord} next={context.next}
      title={right ? "Right" : `Not yet: ${inPlace} of ${items.length} in place`}>
      {right ? <p>{context.gloss("why")}</p> : <>
        <p className="course-feedback__again">Move the others and check again, or see the right order.</p>
        <button type="button" className="button button--small" aria-expanded={shown} data-no-explain="disclosure" onClick={() => setShown(value => !value)}>
          {shown ? "Hide the right order" : "Show the right order"}</button>
        {shown && <><ol className="course-feedback__list">{items.map(item => <li key={item}>{item}</li>)}</ol><p>{context.gloss("why")}</p></>}
      </>}
    </Feedback>}
  </form>;
}
