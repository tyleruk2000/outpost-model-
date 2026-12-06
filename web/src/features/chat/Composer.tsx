/**
 * The box the person writes in. One line, since each message is one line of the
 * script; disabled while a reply is being written, when Stop takes Send's place.
 */

import { Explained } from "../../components/ControlHelp";
import { type FormEvent, useEffect, useId, useRef, useState } from "react";

export interface ComposerProps {
  blocked: boolean;
  /** Why Send must wait (settings out of range, limits not yet read); null: it need not. */
  held?: string | null;
  streaming: boolean;
  onSend: (text: string) => void;
  onStop: () => void;
}

export function Composer({ blocked, held = null, streaming, onSend, onStop }: ComposerProps) {
  const [draft, setDraft] = useState("");
  const helpId = useId();
  const input = useRef<HTMLInputElement | null>(null);

  // When a reply ends, focus goes back to the box if nothing else holds it (the Stop
  // button that had it is gone, and the box was disabled).
  useEffect(() => {
    if (!streaming && (document.activeElement === document.body || document.activeElement === null)) input.current?.focus();
  }, [streaming]);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (blocked || held || streaming || draft.trim() === "") return;
    onSend(draft);
    setDraft("");
  };

  return (
    <form className="chat-composer" onSubmit={submit}>
      <Explained id="chat.composer.message">
      {control => <label className="field chat-composer__field">
        <span className="field__label">Your message</span>
        <input
          {...control}
          ref={input}
          type="text"
          className="field__input"
          value={draft}
          disabled={streaming}
          autoComplete="off"
          aria-describedby={`${helpId} ${control["aria-describedby"]}`}
          onChange={(event) => setDraft(event.target.value)}
        />
      </label>}
      </Explained>
      <div className="chat-composer__actions">
        {streaming ? (
          <Explained action="chat.composer.stop">
            {control => <button type="button" className="button" {...control} onClick={onStop}>
              Stop
            </button>}
          </Explained>
        ) : (
          <Explained action="chat.composer.send">
            {control => <button type="submit" className="button button--primary" {...control} disabled={blocked || held !== null || draft.trim() === ""}>
              Send
            </button>}
          </Explained>
        )}
        <span className="field__help" id={helpId}>
          {streaming ? "The model is writing its reply…" : held ?? "Each message is one line of the script, and the whole conversation is sent with every message."}
        </span>
      </div>
    </form>
  );
}
