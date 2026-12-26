/**
 * The add form: a name, the machine's address and its fleet key, sent once to this lab's
 * server, which checks the address, sends the machine one signed `hello` and stores the
 * machine with its identity pinned (`POST /api/fleet/machines`).
 *
 * The key is held only by the password field itself (an uncontrolled input): never in
 * React state, a query or mutation cache, storage, a URL, an error or a log. The field is
 * emptied, and hidden again, as soon as the add has finished or failed. After an add,
 * only the key's short id is shown, to compare with the machine's terminal.
 *
 * Keyboard: the form opens with focus on Name; Enter in any field adds; while the lab
 * waits, the button keeps its focus (it is marked unavailable, not disabled, and a
 * second press is ignored); a refusal puts focus on the field to fix, or on the words
 * saying what happened; Cancel and Escape close the form and return focus to its opener.
 */

import { type FormEvent, type KeyboardEvent, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { ApiError } from "../../api/client";
import { systemQuery } from "../../api/queries";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { guideHref } from "../../content/guideSlugs";
import { addMachine, type MachineView } from "./api";
import { type FieldName, stateWords, type StateWords } from "./fleetWords";

const TUNNEL_GUIDE = guideHref("docs/running-on-another-machine.md", "use-an-ssh-tunnel");

/** Attributes that keep a secret out of password managers, autofill history and spelling services. */
const SECRET_FIELD = {
  autoComplete: "off",
  autoCorrect: "off",
  autoCapitalize: "none",
  spellCheck: false,
  "data-1p-ignore": "",
  "data-lpignore": "true",
  "data-bwignore": "",
  "data-form-type": "other",
} as const;

/** What is wrong with a key's form, in words that never repeat it; null if it is one. */
export function keyProblem(key: string): string | null {
  if (!/^[0-9a-f]*$/.test(key)) return "It holds characters other than 0 to 9 and a to f.";
  const length = Array.from(key).length;
  return length === 64 ? null : `It has ${length} characters; a fleet key has 64.`;
}

interface Refusal extends StateWords {
  key: number;
}

export function AddMachine({ onAdded, onClose }: { onAdded: (machine: MachineView) => void; onClose: () => void }) {
  const system = useQuery(systemQuery);
  const nameField = useRef<HTMLInputElement>(null);
  const addressField = useRef<HTMLInputElement>(null);
  const keyField = useRef<HTMLInputElement>(null);
  const refusalBox = useRef<HTMLDivElement>(null);
  const pending = useRef(false);
  const [waiting, setWaiting] = useState(false);
  const [showKey, setShowKey] = useState(false);
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    nameField.current?.focus();
    return () => { mounted.current = false; };
  }, []);

  // A refusal takes focus where it can be fixed, before paint.
  useLayoutEffect(() => {
    if (!refusal) return;
    const field = { name: nameField, address: addressField, key: keyField }[refusal.field ?? ("" as FieldName)];
    (field?.current ?? refusalBox.current)?.focus();
  }, [refusal]);

  const forgetKey = () => {
    if (keyField.current) {
      keyField.current.value = "";
      keyField.current.type = "password";
    }
    setShowKey(false);
  };

  const refuse = (words: StateWords) => setRefusal(previous => ({ ...words, key: (previous?.key ?? 0) + 1 }));

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (pending.current) return;
    const name = nameField.current?.value.trim() ?? "";
    const address = addressField.current?.value.trim() ?? "";
    // White space is never part of a key: `cat` ends it with a newline, a terminal may wrap it.
    const key = keyField.current?.value.replace(/\s+/g, "") ?? "";
    const missing: [boolean, FieldName, string][] = [[!name, "name", "Give the machine a name."],
      [!address, "address", "Give the machine's address."], [!key, "key", "Give the machine's fleet key."]];
    const first = missing.find(([absent]) => absent);
    if (first) {
      refuse({ title: "Missing", tone: "warn", what: first[2], next: "Every field is needed.", field: first[1] });
      return;
    }
    const form = keyProblem(key);
    if (form) {
      forgetKey();
      refuse({ ...stateWords("fleet_key_format"), title: "Not added", what: `That is not a fleet key. ${form}` });
      return;
    }
    pending.current = true;
    setWaiting(true);
    setRefusal(null);
    try {
      const added = await addMachine({ name, address, key });
      forgetKey();
      onAdded(added);
    } catch (problem) {
      forgetKey();
      if (!mounted.current) return;
      const code = problem instanceof ApiError ? problem.code : "server_unreachable";
      const fields = problem instanceof ApiError ? problem.fields : {};
      const serverWords = problem instanceof ApiError
        ? { message: problem.message, hint: problem.hint }
        : { message: "The lab's server did not answer.", hint: "Check that the lab's server is running, then try again." };
      refuse({ ...stateWords(code, fields, { adding: true, dataDir: system.data?.data_dir ?? null, serverWords }), title: "Not added" });
    } finally {
      pending.current = false;
      if (mounted.current) setWaiting(false);
    }
  }

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape" && !pending.current) {
      event.preventDefault();
      forgetKey();
      onClose();
    }
  };

  return (
    <section className="fleet-add" aria-labelledby="fleet-add-title" onKeyDown={onKeyDown}>
      <h2 className="fleet-add__title" id="fleet-add-title">Add a machine</h2>
      <div className="note fleet-add__note">
        <p>
          <strong>Signed, not encrypted.</strong> Every message between the two labs carries
          a <GlossaryTerm term="Message signature">message signature</GlossaryTerm> made with the fleet key, so nobody
          without the key can change or forge one. Nothing is encrypted: anyone who can see the network traffic between
          the two computers can read what is sent. That is this lab's name and identity, what the machine reports about itself and what it is doing, and, for each run you
          send, a run's settings and its data: the dataset's text and document names and the tokeniser. The send screen lists every item before it leaves. To encrypt it, reach the machine through
          an <Link to={TUNNEL_GUIDE}>SSH tunnel</Link> or a private network such as Tailscale.
        </p>
        <p>
          Type the key on this lab's own computer, or over a tunnel. A page reached over plain HTTP from another
          computer sends what you type across the network readable.
        </p>
      </div>
      <form className="fleet-add__form" autoComplete="off" noValidate onSubmit={event => { void submit(event); }}>
        <Explained id="fleet.add.name">
          {control => <label className="field">
            <span className="field__label">Name</span>
            <input {...control} ref={nameField} className="field__input" type="text" maxLength={80} autoComplete="off" spellCheck={false} />
          </label>}
        </Explained>
        <Explained id="fleet.add.address">
          {control => <label className="field">
            <span className="field__label">Address</span>
            <input {...control} ref={addressField} className="field__input field__input--mono" type="text" inputMode="url"
              placeholder="http://192.168.1.20:8321" maxLength={300} autoComplete="off" autoCapitalize="none" spellCheck={false} />
          </label>}
        </Explained>
        <Explained id="fleet.add.key">
          {control => <div className="field">
            <label className="field__label" htmlFor="fleet-add-key">Fleet key</label>
            <div className="fleet-add__key">
              <input {...control} {...SECRET_FIELD} ref={keyField} id="fleet-add-key" className="field__input field__input--mono"
                type={showKey ? "text" : "password"} maxLength={200}
                aria-describedby={`${control["aria-describedby"]} fleet-add-key-where`} />
              <button type="button" className="button" aria-pressed={showKey} aria-controls="fleet-add-key"
                data-no-explain="view" onClick={() => setShowKey(shown => !shown)}>Show the key</button>
            </div>
            <p className="field__help" id="fleet-add-key-where">
              On the other computer, the lab's start-up lines name the file that holds the key and the command that reads
              it (cat …/fleet-key). Anyone with this key can make that machine train, so keep it as private as a password.
            </p>
          </div>}
        </Explained>
        <div className="fleet-add__actions">
          <Explained action="fleet.add.add">
            {control => <button {...control} type="submit" className="button button--primary" aria-disabled={waiting}>
              Add the machine
            </button>}
          </Explained>
          <button type="button" className="button" data-no-explain="disclosure" onClick={() => {
            if (pending.current) return;
            forgetKey();
            onClose();
          }}>Cancel</button>
        </div>
        {waiting ? <p role="status">Asking the machine who it is…</p> : null}
        {refusal ? (
          <div key={refusal.key} className="state state--error fleet-add__refusal" role="alert" tabIndex={-1} ref={refusalBox}>
            <p className="state__message"><strong>{refusal.title}.</strong> {refusal.what}</p>
            {refusal.next ? <p className="state__hint">{refusal.next}</p> : null}
            {refusal.command ? <p><code>{refusal.command}</code></p> : null}
          </div>
        ) : null}
      </form>
    </section>
  );
}
