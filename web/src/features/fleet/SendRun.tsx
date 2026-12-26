/**
 * Run these settings on another machine: the send flow on a GPT run's page (task 11 of
 * the fleet plan; server `fleet/send.py`).
 *
 * 1. **Choose a machine.** The machines are read from this lab's own records; no machine
 *    is asked anything when the run's page or this panel opens.
 * 2. **See what would be sent.** One press asks the chosen machine `hello` and `have`
 *    (which of this run's data it already holds); the export of the dataset, when it is
 *    needed, is made here and measured. Nothing of the run or its data leaves.
 * 3. **The consent screen** lists everything that would leave this computer: the
 *    dataset's name, size, private mark, source labels and document names; the tokeniser;
 *    every setting, the sample prompt among them; the run's name; this lab's name as the
 *    machine will see it; the machine's name, address and the kind of address, with who
 *    can read the traffic, which is signed but not encrypted. Sending the data is its own
 *    tick; private data a second tick with its own words, every time. The button that
 *    sends is never the default (there is no form to submit with Enter), never focused for
 *    the person, and marked unavailable until the ticks it needs are made.
 * 4. **The steps** (dataset, preparing, tokeniser, run) are taken one request at a time by
 *    this page while it is open and in view, every 2 seconds (`pageDriven.ts`); each step
 *    is shown as it happens and announced once.
 *
 * A send that stopped part-way is listed on opening with Continue and Abandon; it is not
 * carried on until the person presses Continue. The server makes a double press one
 * send; the page also ignores a second press while the first is answered.
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import {
  abandonSend, advanceSend, confirmSend, type LeavingItem, machinesQuery, previewSend, remoteRunPath, remoteRunsQuery,
  type SendStep, type SendView, sendsQuery,
} from "./api";
import { addressKindWords, stateWords, type StateWords } from "./fleetWords";
import { shown, when } from "./MachineCard";
import { reportedCount } from "./remoteRows";
import { type Step, usePageDriven } from "./pageDriven";
import "./fleet.css";

const TUNNEL_GUIDE = guideHref("docs/running-on-another-machine.md", "use-an-ssh-tunnel");
const NAME = 80;
const ITEM = 120;
const VALUE = 4000;
const DEVICE = /^[a-z]{2,8}(:[0-9]{1,3})?$/;

/** Errors after which asking again cannot help until the person acts: the send waits for Continue. */
const PAUSES: ReadonlySet<string> = new Set([
  "fleet_address_changed", "fleet_export_changed", "fleet_identity_changed", "fleet_key_rejected", "fleet_machine_unknown",
  "unsafe_fleet_store", "fleet_send_unknown",
]);

function machineNameOf(send: SendView): string {
  return shown(send.machine_name, NAME) ?? "the machine";
}

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** The words of each step, as the person reads them. */
export function stepWords(step: SendStep | string | null, machineName: string): string {
  switch (step) {
    case "announce":
    case "upload": return "Sending the dataset";
    case "preparing": return `${sentence(machineName)} is building it into a dataset`;
    case "tokeniser": return "Sending the tokeniser";
    case "run": return `Queuing the run on ${machineName}`;
    case "done": return `Queued on ${machineName}`;
    default: return "Not started";
  }
}

function errorWords(error: unknown, machineName: string): StateWords {
  if (error instanceof ApiError) {
    return stateWords(error.code, error.fields, { machineName, serverWords: { message: error.message, hint: error.hint ?? "Try again." } });
  }
  return stateWords("server_unreachable", {}, { machineName, serverWords: {
    message: "The lab's server did not answer.", hint: "Check that the lab's server is running, then try again." } });
}

/** What stopped a send. `afterConfirming`: the send was under way, so something may have left. */
function recordWords(error: Record<string, unknown>, machineName: string, afterConfirming = false): StateWords {
  const code = typeof error.code === "string" ? error.code : "";
  const message = shown(error.message, 300) ?? "Something went wrong.";
  return stateWords(code, error, { machineName, afterConfirming, serverWords: { message, hint: shown(error.hint, 300) ?? "" } });
}

/** What a send left on the machine, in words. */
function leftWords(left: readonly string[], machineName: string): string | null {
  const things = left.filter(item => item === "dataset" || item === "tokeniser").map(item => `the ${item}`);
  if (things.length === 0) return null;
  return `Left on ${machineName}: ${things.join(" and ")}, sent by this send. ${things.length === 1 ? "It stays" : "They stay"} there; the person at ${machineName} can delete ${things.length === 1 ? "it" : "them"} on its Datasets and Tokenisers screens.`;
}

function resendWords(resends: number): string | null {
  if (!resends) return null;
  return `The machine lost the data it was sent, so it was sent again ${resends} time${resends === 1 ? "" : "s"}.`;
}

/** A state in words, with a machine's own words quoted and labelled. */
function Words({ words, machineName, alert = false, children }: { words: StateWords; machineName: string; alert?: boolean; children?: ReactNode }) {
  return (
    <div className={`fleet-card__words fleet-card__words--${words.tone === "danger" ? "danger" : "warn"}`} role={alert ? "alert" : undefined}>
      <p><strong>{words.title}.</strong> {words.what}</p>
      {words.quote ? (
        <blockquote className="fleet-card__quote">
          {sentence(machineName)} said: “{shown(words.quote.message, 300) ?? ""}”{shown(words.quote.hint, 300) ? ` and suggested: “${shown(words.quote.hint, 300)}”` : ""}
        </blockquote>
      ) : null}
      {children}
      {words.next ? <p>{words.next}</p> : null}
    </div>
  );
}

// ---------------------------------------------------------------- what would leave

function List({ items, total, limit, more }: { items: unknown; total: unknown; limit: number; more: (count: number) => string }) {
  const names = Array.isArray(items) ? items.slice(0, limit).map(item => shown(item, ITEM)).filter((item): item is string => item !== null) : [];
  const count = reportedCount(total);
  const left = count === null ? 0 : Math.max(0, count - names.length);
  if (names.length === 0 && left === 0) return <>none</>;
  return <>
    <ul className="fleet-send__names">{names.map((name, index) => <li key={index}>{name}</li>)}</ul>
    {left > 0 ? <p className="fleet-card__hint">{more(left)}</p> : null}
  </>;
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return <div className="fleet-card__fact"><dt>{name}</dt><dd>{children}</dd></div>;
}

const bytes = (value: unknown) => {
  const count = reportedCount(value);
  if (count === null) return "not measured";
  // Under a kilobyte `formatBytes` already gives the exact count; said once, not twice.
  return count < 1000 ? formatBytes(count) : `${formatBytes(count)} (${formatCount(count)} bytes)`;
};
const yesNo = (value: unknown) => value === true ? "Yes: marked private" : "No";

function DatasetItem({ item }: { item: LeavingItem }) {
  return (
    <section className="fleet-send__item" aria-labelledby="fleet-send-dataset">
      <h4 id="fleet-send-dataset">The dataset “{shown(item.name, NAME) ?? "unnamed"}”</h4>
      <dl className="fleet-card__facts">
        <Fact name="Size of the export">{bytes(item.bytes)}</Fact>
        <Fact name="Passages">{reportedCount(item.passages) === null ? "not recorded" : formatCount(item.passages as number)}</Fact>
        <Fact name="Private">{yesNo(item.private)}</Fact>
        <Fact name="Documents">{reportedCount(item.documents) === null ? "not recorded" : formatCount(item.documents as number)}</Fact>
      </dl>
      <p className="fleet-card__hint">
        The export holds the training and validation text three times over (plain text, JSON lines and Parquet), with its
        source labels, document names and a README.
      </p>
      <div className="fleet-send__lists">
        <div><h5>Source labels</h5><List items={item.sources} total={item.sources_total} limit={50} more={count => `and ${formatCount(count)} more sources not listed here`} /></div>
        <div><h5>Document names</h5><List items={item.document_names} total={item.documents} limit={50} more={count => `and ${formatCount(count)} more documents not listed here`} /></div>
      </div>
    </section>
  );
}

function TokeniserItem({ item }: { item: LeavingItem }) {
  return (
    <section className="fleet-send__item" aria-labelledby="fleet-send-tokeniser">
      <h4 id="fleet-send-tokeniser">The <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm></h4>
      <dl className="fleet-card__facts">
        <Fact name="Kind">{shown(item.kind, 40) ?? "not recorded"}</Fact>
        <Fact name="Vocabulary">{reportedCount(item.vocab_size) === null ? "not recorded" : `${formatCount(item.vocab_size as number)} tokens`}</Fact>
        <Fact name="Size">{bytes(item.bytes)}</Fact>
        <Fact name="Private">{item.private === true ? "Yes: made from private writing" : "No"}</Fact>
      </dl>
    </section>
  );
}

function settingValue(value: unknown): string {
  return shown(JSON.stringify(value) ?? "null", VALUE) ?? "";
}

function SettingsItem({ item, settings, device }: { item: LeavingItem | undefined; settings: Record<string, unknown> | null; device: string }) {
  // The device sent is the one chosen below (the server sets it on confirming), not the run's own.
  const entries = Object.entries({ ...(settings ?? {}), device }).sort(([a], [b]) => a.localeCompare(b));
  return (
    <section className="fleet-send__item" aria-labelledby="fleet-send-settings">
      <h4 id="fleet-send-settings">The run “{shown(item?.name, NAME) ?? "unnamed"}” and every setting ({bytes(item?.bytes)})</h4>
      <p className="fleet-card__hint">Every setting below leaves as written, the sample prompt among them; the device is the one you choose below.</p>
      <dl className="fleet-send__settings">
        {entries.map(([name, value]) => <div key={name}><dt><code>{shown(name, 64)}</code></dt><dd><code>{settingValue(value)}</code></dd></div>)}
      </dl>
    </section>
  );
}

/** What a person on the network path can read: measured in the T9 review between two labs. */
function SignedNotEncrypted({ machineName }: { machineName: string }) {
  return (
    <div className="note fleet-send__plain">
      <p>
        <strong>Signed, not encrypted.</strong> Every message carries a <GlossaryTerm term="Message signature">message
        signature</GlossaryTerm> made with the fleet key, so nobody without the key can change or forge it. Nothing is
        encrypted: anyone who can see the network traffic on the way to {machineName} can read
      </p>
      <ul>
        <li>this lab's name and both labs' identities;</li>
        <li>what {machineName} reports about itself: its name, versions, devices, memory and free disk;</li>
        <li>the data's fingerprints (hashes);</li>
        <li>the dataset's name, size and private mark and, when it is sent, the whole export: the training and validation text, source labels, document names and a README;</li>
        <li>the tokeniser, when it is sent;</li>
        <li>the run's name and every setting, including the sample prompt;</li>
        <li>the run's reports and rows as it trains, including the generated sample text.</li>
      </ul>
      <p>
        Never the fleet key: it is not sent. To encrypt the traffic, reach the machine through an <Link to={TUNNEL_GUIDE}>SSH
        tunnel</Link>.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------- the consent screen

function SendPreview({ send, onClose, onConfirmed, onLookAgain }: {
  send: SendView; onClose: () => void; onConfirmed: (send: SendView) => void; onLookAgain: () => void;
}) {
  const machineName = machineNameOf(send);
  const heading = useRef<HTMLHeadingElement>(null);
  const dataBox = useRef<HTMLInputElement>(null);
  const privateBox = useRef<HTMLInputElement>(null);
  const pending = useRef(false);
  const [waiting, setWaiting] = useState(false);
  const [device, setDevice] = useState("auto");
  const [sendData, setSendData] = useState(false);
  const [privateOk, setPrivateOk] = useState(false);
  const [refusal, setRefusal] = useState<{ words: StateWords; lookAgain: boolean; key: number } | null>(null);
  const ids = useId();

  // What is listed takes focus, never the button that sends.
  useLayoutEffect(() => { heading.current?.focus(); }, []);

  const refuse = (words: StateWords, lookAgain = false) => setRefusal(previous => ({ words, lookAgain, key: (previous?.key ?? 0) + 1 }));

  if (send.state === "refused" && send.refusal) {
    return (
      <section className="fleet-send__preview" aria-labelledby={`${ids}-refused`}>
        <h3 id={`${ids}-refused`} ref={heading} tabIndex={-1}>What would leave this computer: nothing, it was refused</h3>
        <Words words={recordWords(send.refusal, machineName)} machineName={machineName} alert />
        <div className="fleet-card__actions">
          <button type="button" className="button" data-no-explain="disclosure" onClick={onClose}>Close</button>
        </div>
      </section>
    );
  }

  const needs = send.needs ?? { dataset: true, tokeniser: true };
  const needsData = needs.dataset || needs.tokeniser;
  const leaving = Array.isArray(send.leaving) ? send.leaving : [];
  const dataset = leaving.find(item => item.what === "dataset");
  const tokeniser = leaving.find(item => item.what === "tokeniser");
  const settingsItem = leaving.find(item => item.what === "settings");
  const devices = Array.isArray(send.devices) ? send.devices.filter((item): item is string => typeof item === "string" && DEVICE.test(item)) : [];
  const kind = addressKindWords(send.address_kind);
  const ready = (!needsData || sendData) && (!send.private_needed || privateOk);
  const here = shown(send.lab_versions?.here, 80);
  const there = shown(send.lab_versions?.there, 80);
  const privateDataset = dataset?.private === true;
  const notSent = Array.isArray(send.not_sent) ? send.not_sent.map(name => shown(name, 64)).filter((name): name is string => name !== null) : [];
  const label = needsData ? "Send a copy of the data and the run" : "Send the run";

  const press = () => {
    if (pending.current) return;
    if (needsData && !sendData) {
      refuse({ ...stateWords("fleet_data_needed", {}, { machineName }), next: `Tick “Send the data listed above to ${machineName}” first, or choose another machine.` });
      dataBox.current?.focus();
      return;
    }
    if (send.private_needed && !privateOk) {
      refuse(stateWords("private_dataset", {}, { machineName }));
      privateBox.current?.focus();
      return;
    }
    pending.current = true;
    setWaiting(true);
    setRefusal(null);
    confirmSend({ request_id: send.request_id, confirmation: send.confirmation ?? "", device, send_data: needsData && sendData, confirm_private: send.private_needed && privateOk })
      .then(onConfirmed, (error: unknown) => {
        pending.current = false;
        setWaiting(false);
        const code = error instanceof ApiError ? error.code : "";
        refuse(errorWords(error, machineName), !["private_dataset", "fleet_data_needed", "fleet_device_unavailable", "fleet_send_busy"].includes(code));
      });
  };
  const cancel = () => {
    if (pending.current) return;
    // The preview's export goes with it; nothing was sent.
    void abandonSend(send.request_id).catch(() => undefined);
    onClose();
  };

  return (
    <section className="fleet-send__preview" aria-labelledby={`${ids}-title`}>
      <h3 id={`${ids}-title`} ref={heading} tabIndex={-1}>What would leave this computer, and where it would go</h3>
      <p>
        The run and its data have not left. To ask {machineName} which of this run's data it already holds, this lab
        sent it the SHA-256 hashes of the text and the tokeniser: fingerprints that identify them without containing them.
      </p>

      <dl className="fleet-card__facts">
        <Fact name="To">{machineName}</Fact>
        <Fact name="Address">{shown(send.address, 300) ?? "not recorded"}</Fact>
        <Fact name="Kind of address">{kind.title}</Fact>
        <Fact name="This lab, as the machine will see it">{shown(send.controller_name, NAME) ?? "not recorded"}</Fact>
      </dl>
      <p>{kind.who}</p>
      <SignedNotEncrypted machineName={machineName} />
      {here && there && here !== there ? (
        <p className="note">
          Lab versions differ: this lab runs {here}, {machineName} runs {there}. The training code may differ, so a difference
          in loss can come from that as well as from the hardware.
        </p>
      ) : null}

      <section className="fleet-send__leaving" aria-labelledby={`${ids}-leaving`}>
        <h4 id={`${ids}-leaving`}>What would be sent</h4>
        {needsData ? null : (
          <p>
            {sentence(machineName)} already holds this run's dataset and tokeniser (the same text and tokeniser, checked by their
            fingerprints), so only the settings leave.
          </p>
        )}
        {needs.dataset && dataset ? <DatasetItem item={dataset} /> : null}
        {needs.tokeniser && tokeniser ? <TokeniserItem item={tokeniser} /> : null}
        <SettingsItem item={settingsItem} settings={send.settings} device={device} />
        {notSent.length > 0 ? (
          <details className="fleet-details">
            <summary>What stays here</summary>
            <p>These fields of the run's record are not sent: {notSent.join(", ")}. The data is named by its fingerprints instead.</p>
          </details>
        ) : null}
      </section>

      <div className="fleet-send__choices" role="group" aria-labelledby={`${ids}-choose`}>
        <h4 id={`${ids}-choose`}>Your choices for this send</h4>
        <Explained id="fleet.send.device">
          {control => <label className="field">
            <span className="field__label">Device</span>
            <select {...control} className="field__input" value={device} onChange={event => setDevice(event.target.value)}>
              <option value="auto">auto</option>
              {devices.map(name => <option key={name} value={name}>{name}</option>)}
            </select>
          </label>}
        </Explained>
        {devices.length === 0 ? <p className="fleet-card__hint">{sentence(machineName)} reported no devices, so only auto is offered.</p> : null}
        {needsData ? (
          <Explained id="fleet.send.send_data">
            {control => <label className="choice">
              <input {...control} ref={dataBox} type="checkbox" checked={sendData} aria-labelledby={`${ids}-data ${ids}-data-to`}
                onChange={event => setSendData(event.target.checked)} />
              <span><span id={`${ids}-data`}>Send the data listed above</span> <span id={`${ids}-data-to`}>to {machineName}</span></span>
            </label>}
          </Explained>
        ) : null}
        {send.private_needed ? (
          <fieldset className="fleet-send__private">
            <legend>Private data</legend>
            <p>
              {privateDataset
                ? `The dataset is marked private. Sending it gives ${machineName} a copy of that writing, and anyone who can see the network traffic on the way can read it, because it is sent without encryption.`
                : `The tokeniser was made from writing marked private. Sending it gives ${machineName} its vocabulary, learnt from that writing, and anyone who can see the network traffic on the way can read it, because it is sent without encryption.`}
              {" "}Tick the box only if you mean that. It is asked again every time.
            </p>
            <Explained id="fleet.send.confirm_private">
              {control => <label className="choice">
                <input {...control} ref={privateBox} type="checkbox" checked={privateOk} aria-labelledby={`${ids}-private ${ids}-private-to`}
                  onChange={event => setPrivateOk(event.target.checked)} />
                <span><span id={`${ids}-private`}>Send this private data</span> <span id={`${ids}-private-to`}>to {machineName} without encryption</span></span>
              </label>}
            </Explained>
          </fieldset>
        ) : null}
      </div>

      <div className="fleet-card__actions">
        <Explained action="fleet.send.confirm">
          {control => <button {...control} type="button" className="button" aria-disabled={!ready || waiting} onClick={press}>{label}</button>}
        </Explained>
        <Explained action="fleet.send.cancel">
          {control => <button {...control} type="button" className="button" onClick={cancel}>Cancel</button>}
        </Explained>
      </div>
      {when(send.expires_at) ? <p className="fleet-card__hint">This list can be sent until {when(send.expires_at)}; after that, look again.</p> : null}
      {waiting ? <p role="status">Confirming with this lab…</p> : null}
      {refusal ? (
        <div key={refusal.key}>
          <Words words={refusal.words} machineName={machineName} alert />
          {refusal.lookAgain ? <LookAgain onPress={onLookAgain} /> : null}
        </div>
      ) : null}
    </section>
  );
}

function LookAgain({ onPress }: { onPress: () => void }) {
  return <div className="fleet-card__actions">
    <Explained action="fleet.send.look_again">
      {control => <button {...control} type="button" className="button" onClick={onPress}>Look again</button>}
    </Explained>
  </div>;
}

// ---------------------------------------------------------------- the steps

const ORDER = ["upload", "preparing", "tokeniser", "run"] as const;

function StepList({ send, machineName }: { send: SendView; machineName: string }) {
  const needs = send.needs ?? { dataset: true, tokeniser: true };
  const steps = ORDER.filter(step => step === "run" || (step === "tokeniser" ? needs.tokeniser : needs.dataset));
  const current = send.step === "announce" ? "upload" : send.step;
  const done = send.state === "done";
  const at = done ? steps.length : steps.indexOf(current as (typeof ORDER)[number]);
  const datasetThere = send.left_on_machine.includes("dataset");
  return (
    <ol className="fleet-send__steps">
      {steps.map((step, index) => {
        const state = index < at
          ? ((step === "upload" || step === "preparing") && !datasetThere ? `not needed: ${machineName} held it already` : "done")
          : index === at && send.state === "confirmed" ? (send.error ? "waiting to try again" : "now") : send.state === "confirmed" ? "to come" : "not done";
        return (
          <li key={step} aria-current={index === at && send.state === "confirmed" ? "step" : undefined}
            className={index === at && send.state === "confirmed" ? "fleet-send__step fleet-send__step--now" : "fleet-send__step"}>
            <span>{stepWords(step, machineName)}</span> <span className="fleet-send__step-state">· {state}</span>
          </li>
        );
      })}
    </ol>
  );
}

function SendProgress({ initial, onLookAgain, onClose, onChanged }: {
  initial: SendView; onLookAgain: () => void; onClose: () => void; onChanged: (send: SendView) => void;
}) {
  const [send, setSend] = useState(initial);
  const [failure, setFailure] = useState<unknown>(null);
  const [paused, setPaused] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const announced = useRef<string | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const abandoning = useRef(false);
  const ids = useId();
  const machineName = machineNameOf(send);

  useLayoutEffect(() => { heading.current?.focus(); }, []);

  const show = useCallback((next: SendView) => {
    setSend(next);
    onChanged(next);
    const key = `${next.state}:${next.step}`;
    if (announced.current !== key) {
      announced.current = key;
      const name = machineNameOf(next);
      setAnnouncement(next.state === "done" ? `${stepWords("done", name)}.` : next.state === "confirmed" ? `Now: ${stepWords(next.step, name)}.`
        : next.state === "abandoned" ? "Send abandoned." : "The send stopped.");
    }
  }, [onChanged]);

  const step = useCallback(async (): Promise<Step> => {
    try {
      const next = await advanceSend(send.request_id);
      setFailure(null);
      show(next);
      if (next.state !== "confirmed") return "stop";
      const code = typeof next.error?.code === "string" ? next.error.code : null;
      if (code && PAUSES.has(code)) {
        setPaused(true);
        return "stop";
      }
      setPaused(false);
      return code ? "failed" : "ok";
    } catch (error) {
      if (error instanceof ApiError && error.code === "fleet_send_busy") return "ok";
      setFailure(error);
      if (error instanceof ApiError && PAUSES.has(error.code)) {
        setPaused(true);
        return "stop";
      }
      return "failed";
    }
  }, [send.request_id, show]);

  const { now, failures } = usePageDriven({ step, enabled: send.state === "confirmed" && !paused });

  const carryOn = () => {
    setPaused(false);
    void now();
  };
  const abandon = () => {
    if (abandoning.current) return;
    abandoning.current = true;
    abandonSend(send.request_id).then(show, (error: unknown) => setFailure(error)).finally(() => { abandoning.current = false; });
  };

  const left = leftWords(send.left_on_machine, machineName);
  const resent = resendWords(send.resends);
  const remote = send.remote_run;
  const kept = send.state === "confirmed" && send.error ? recordWords(send.error, machineName, true) : null;
  const failed = failure ? errorWords(failure, machineName) : null;

  return (
    <section className="fleet-send__progress" aria-labelledby={`${ids}-title`}>
      <h3 id={`${ids}-title`} ref={heading} tabIndex={-1}>Sending to {machineName}</h3>
      <StepList send={send} machineName={machineName} />
      <p className="visually-hidden" role="status">{announcement}</p>

      {send.state === "confirmed" ? <>
        {kept ? <Words words={kept} machineName={machineName} /> : null}
        {failed ? <Words words={failed} machineName={machineName} /> : null}
        <p className="fleet-card__hint">
          {paused ? "The send waits for you: press Continue to try this step again, or abandon it."
            : `This page takes the send one step further every ${failures >= 3 ? 10 : 2} seconds while it is open and in view. Nothing happens while it is hidden or closed; it waits where it is.`}
        </p>
        {send.create_tried && !remote ? <p className="note">The run was sent to {machineName}, but its answer did not come back. The next step asks again with the same request, which never queues a second run.</p> : null}
        {resent ? <p>{resent}</p> : null}
        <div className="fleet-card__actions">
          {paused ? <Explained action="fleet.send.continue">
            {control => <button {...control} type="button" className="button" onClick={carryOn}>Continue</button>}
          </Explained> : null}
          <Explained action="fleet.send.abandon">
            {control => <button {...control} type="button" className="button" onClick={abandon}>Abandon this send</button>}
          </Explained>
        </div>
      </> : null}

      {send.state === "done" ? <div className="fleet-send__done">
        <p><strong>{stepWords("done", machineName)}.</strong> It trains there in its queue, beside that machine's own runs.</p>
        {remote ? <p><Link to={remoteRunPath(remote.machine, remote.run_id)}>Follow the run on {machineName}</Link></p> : null}
        {resent ? <p>{resent}</p> : null}
        {left ? <p className="fleet-card__hint">{left}</p> : null}
      </div> : null}

      {send.state === "refused" ? <>
        <Words words={send.error ? recordWords(send.error, machineName, true) : stateWords("", {}, { machineName })} machineName={machineName} alert>
          {left ? <p>{left}</p> : null}
        </Words>
        {resent ? <p>{resent}</p> : null}
        <div className="fleet-card__actions">
          <LookAgain onPress={onLookAgain} />
          <button type="button" className="button" data-no-explain="disclosure" onClick={onClose}>Close</button>
        </div>
      </> : null}

      {send.state === "abandoned" ? <>
        <p>
          <strong>Abandoned</strong>{send.abandoned_at_step ? ` at: ${stepWords(send.abandoned_at_step, machineName).toLowerCase()}` : ""}.
          Nothing more will be sent.
        </p>
        {left ? <p className="fleet-card__hint">{left}</p> : null}
        {send.create_tried && !remote ? <p className="note">The run was sent before you abandoned it, but its answer did not come back: {machineName} may have queued it. Its Runs screen shows it as sent by this lab.</p> : null}
        <div className="fleet-card__actions">
          <button type="button" className="button" data-no-explain="disclosure" onClick={onClose}>Close</button>
        </div>
      </> : null}
    </section>
  );
}

// ---------------------------------------------------------------- the panel

type Phase =
  | { at: "choose"; error: unknown }
  | { at: "previewing" }
  | { at: "preview"; send: SendView }
  | { at: "sending"; send: SendView };

function ChooseMachine({ machine, onChoose, onPreview, phase }: {
  machine: string | null; onChoose: (machine: string) => void; onPreview: () => void; phase: Phase;
}) {
  const machines = useQuery(machinesQuery);
  const help = useExplained("fleet.send.machine");
  const ids = useId();
  if (machines.isPending) return <Loading label="Loading machines" />;
  if (machines.isError) return <ErrorState error={machines.error} retry={() => void machines.refetch()} />;
  const usable = machines.data.filter(item => !item.damaged);
  if (usable.length === 0) {
    return <div className="state state--empty">
      <h4 className="state__title">No machine added yet</h4>
      <p className="state__hint">Add another computer running Model lab with fleet access on, on <Link to="/machines">Machines</Link>, then come back to this run.</p>
    </div>;
  }
  const chosen = usable.find(item => item.machine === machine);
  const failure = phase.at === "choose" && phase.error ? errorWords(phase.error, shown(chosen?.name, NAME) ?? "the machine") : null;
  return <>
    <fieldset className="fleet-send__machines">
      <legend>Choose a machine</legend>
      <span hidden id={`${ids}-to`}>Send to</span>
      {usable.map(item => {
        const state = item.identity_changed ? "identity changed" : item.last_state === "reachable" ? "reachable when last checked"
          : item.last_state ? stateWords(item.last_state).title.toLowerCase() + " when last checked" : "not checked yet";
        return (
          <label key={item.machine} className="choice fleet-send__machine">
            <input type="radio" name={`${ids}-machine`} data-explain="fleet.send.machine" aria-describedby={help.help.describedId}
              aria-labelledby={`${ids}-to ${ids}-${item.machine}`} checked={machine === item.machine} onChange={() => onChoose(item.machine)} />
            <span><span id={`${ids}-${item.machine}`}>{shown(item.name, NAME)}</span> <span className="fleet-card__hint">· {shown(item.address, 300)} · {state}</span></span>
          </label>
        );
      })}
    </fieldset>
    <ControlHelp {...help.help} />
    <p className="fleet-card__hint">
      See what would be sent asks the machine which of this run's data it already holds, by sending it the SHA-256
      hashes of the text and the tokeniser (fingerprints that identify them without containing them), and makes the
      dataset's export here if it needs it. The run and its data leave only when you send them on the next screen.
    </p>
    <div className="fleet-card__actions">
      <Explained action="fleet.send.preview">
        {control => <button {...control} type="button" className="button" aria-disabled={!machine || phase.at === "previewing"}
          onClick={() => { if (machine && phase.at !== "previewing") onPreview(); }}>See what would be sent</button>}
      </Explained>
    </div>
    {phase.at === "previewing" ? <p role="status">Asking {shown(chosen?.name, NAME) ?? "the machine"} what it holds…</p> : null}
    {failure ? <Words words={failure} machineName={shown(chosen?.name, NAME) ?? "the machine"} alert /> : null}
  </>;
}

/** Sends of this run kept by this lab: one not finished (Continue, Abandon), and finished ones (links to their copies). */
function EarlierSends({ runId, following, onContinue }: { runId: string; following: string | null; onContinue: (send: SendView) => void }) {
  const client = useQueryClient();
  const sends = useQuery(sendsQuery);
  const abandoning = useRef(new Set<string>());
  if (!sends.data) return null;
  const mine = sends.data.filter(send => send.run === runId && send.request_id !== following);
  const open = mine.filter(send => send.state === "confirmed");
  const done = mine.filter(send => send.state === "done" && send.remote_run);
  if (open.length === 0 && done.length === 0) return null;
  const abandon = (send: SendView) => {
    if (abandoning.current.has(send.request_id)) return;
    abandoning.current.add(send.request_id);
    void abandonSend(send.request_id).catch(() => undefined).finally(() => {
      abandoning.current.delete(send.request_id);
      void client.invalidateQueries({ queryKey: sendsQuery.queryKey });
    });
  };
  return <>
    {open.map(send => {
      const machineName = machineNameOf(send);
      const kept = send.error ? recordWords(send.error, machineName, true) : null;
      return (
        <div key={send.request_id} className="fleet-card__words">
          <p>A send of this run to {machineName} has not finished: it stopped at “{stepWords(send.step, machineName)}”. Nothing happens to it until you continue it here.</p>
          {kept ? <p>Last time: {kept.what}</p> : null}
          {leftWords(send.left_on_machine, machineName) ? <p>{leftWords(send.left_on_machine, machineName)}</p> : null}
          <div className="fleet-card__actions">
            <Explained action="fleet.send.continue">
              {control => <button {...control} type="button" className="button" onClick={() => onContinue(send)}>Continue</button>}
            </Explained>
            <Explained action="fleet.send.abandon">
              {control => <button {...control} type="button" className="button" onClick={() => abandon(send)}>Abandon this send</button>}
            </Explained>
          </div>
        </div>
      );
    })}
    {done.length > 0 ? (
      <ul className="fleet-send__sent">
        {done.map(send => (
          <li key={send.request_id}>
            <Link to={remoteRunPath(send.remote_run!.machine, send.remote_run!.run_id)}>Run sent to {machineNameOf(send)}</Link>
            {when(send.confirmed_at) ? <span className="fleet-card__hint"> · sent {when(send.confirmed_at)}</span> : null}
          </li>
        ))}
      </ul>
    ) : null}
  </>;
}

export function SendRun({ runId }: { runId: string }) {
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const [machine, setMachine] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>({ at: "choose", error: null });
  const opener = useRef<HTMLButtonElement>(null);
  const previewing = useRef(false);
  const ids = useId();

  const preview = useCallback((target: string | null) => {
    if (!target || previewing.current) return;
    previewing.current = true;
    setPhase({ at: "previewing" });
    previewSend(target, runId).then(
      send => setPhase({ at: "preview", send }),
      (error: unknown) => setPhase({ at: "choose", error }),
    ).finally(() => { previewing.current = false; });
  }, [runId]);

  const close = useCallback(() => {
    setOpen(false);
    setPhase({ at: "choose", error: null });
    void client.invalidateQueries({ queryKey: sendsQuery.queryKey });
    requestAnimationFrame(() => opener.current?.focus());
  }, [client]);

  const changed = useCallback((send: SendView) => {
    if (send.state !== "confirmed") {
      void client.invalidateQueries({ queryKey: sendsQuery.queryKey });
      void client.invalidateQueries({ queryKey: remoteRunsQuery.queryKey });
    }
  }, [client]);

  // Escape closes the panel while nothing is being sent.
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape" && (phase.at === "choose" || phase.at === "preview")) {
      event.preventDefault();
      if (phase.at === "preview" && phase.send.state === "preview") void abandonSend(phase.send.request_id).catch(() => undefined);
      close();
    }
  };

  useEffect(() => { if (!open) previewing.current = false; }, [open]);

  return (
    <section className="run-section fleet-send" aria-labelledby={`${ids}-heading`}>
      <h2 className="section__title" id={`${ids}-heading`}>Run on another machine</h2>
      <p>
        Send this run's settings to another computer running Model lab, added on <Link to="/machines">Machines</Link>, to train
        the same run there with the same data. Nothing is asked of a machine until you choose one and ask what would be sent.
        While the sent run's page is open, this lab fetches its rows into a copy here.
      </p>
      <EarlierSends runId={runId} following={phase.at === "sending" ? phase.send.request_id : null}
        onContinue={send => { setOpen(true); setPhase({ at: "sending", send }); }} />
      <button ref={opener} type="button" className="button" aria-expanded={open} aria-controls={`${ids}-panel`} data-no-explain="disclosure"
        onClick={() => setOpen(true)}>Run these settings on another machine</button>
      {open ? (
        <div id={`${ids}-panel`} className="fleet-send__panel" onKeyDown={onKeyDown}>
          {phase.at === "choose" || phase.at === "previewing"
            ? <ChooseMachine machine={machine} phase={phase} onChoose={setMachine} onPreview={() => preview(machine)} /> : null}
          {phase.at === "preview"
            ? <SendPreview key={phase.send.request_id} send={phase.send} onClose={close} onLookAgain={() => preview(phase.send.machine ?? machine)}
              onConfirmed={send => setPhase({ at: "sending", send })} /> : null}
          {phase.at === "sending"
            ? <SendProgress key={phase.send.request_id} initial={phase.send} onClose={close} onChanged={changed}
              onLookAgain={() => preview(phase.send.machine ?? machine)} /> : null}
        </div>
      ) : null}
    </section>
  );
}
