/** The prompt box: typed freely, run only when submitted (Enter, or the button). */

import { Explained } from "../../components/ControlHelp";
import { type FormEvent, type KeyboardEvent, useId, useState } from "react";

export interface PromptFormProps {
  /** The prompt now being shown. */
  text: string;
  onSubmit: (text: string) => void;
  /** A prompt is being run. */
  busy: boolean;
}

export function PromptForm({ text, onSubmit, busy }: PromptFormProps) {
  const [draft, setDraft] = useState(text);
  const hintId = useId();
  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (draft !== "") onSubmit(draft);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter runs the prompt; Shift+Enter is a new line, which a prompt may well want.
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };
  return (
    <form className="prompt-form" onSubmit={submit}>
      <Explained id="explore.prompt.text">
        {control => <label className="field prompt-form__field">
        <span className="field__label">Prompt</span>
        <textarea
          {...control}
          className="field__input field__input--mono prompt-form__box"
          value={draft}
          rows={2}
          spellCheck={false}
          aria-describedby={`${control["aria-describedby"]} ${hintId}`}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={onKeyDown}
        />
      </label>}
      </Explained>
      <div className="prompt-form__actions">
        <Explained action="explore.prompt.run">
          {control => <button {...control} type="submit" className="button button--primary" disabled={draft === ""}>
            Run the prompt
          </button>}
        </Explained>
        <span className="field__help" id={hintId}>
          {draft === "" ? "Type some text to run through the model." : busy ? "Running…" : "Enter runs it; Shift+Enter starts a new line."}
        </span>
      </div>
    </form>
  );
}
