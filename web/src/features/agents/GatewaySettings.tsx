/**
 * The gateway's settings: the cache and its time to live, the bucket, the route (first
 * model and fallback, from the models Connect listed) and the two time limits. Save writes
 * `settings.json` through `PUT /api/gateway/settings` and sends nothing to Ollama.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import type { Connection } from "./api";
import { gatewayOverviewKey, type GatewayOverview, type GatewaySettings, type RoutedModel, saveGatewaySettings } from "./gatewayApi";
import { ttlWords } from "./gatewayWords";

const keyOf = (m: RoutedModel) => `${m.name}@${m.digest}`;
const short = (digest: string) => digest.slice(0, 12);
const seconds = (n: number) => `${n.toLocaleString("en-GB")} ${n === 1 ? "second" : "seconds"}`;

/** What is wrong with a routed model now, against what Connect listed; null when it is there with the same digest or Connect was not pressed. */
export function routeProblem(model: RoutedModel, connection: Connection | undefined): string | null {
  if (!connection) return null;
  const found = connection.models.find(m => m.name === model.name);
  if (!found) return `${model.name} is not installed in Ollama now, so a request routed to it will fail.`;
  if (found.digest !== model.digest) return `${model.name} has a different digest now (${short(found.digest)}, saved ${short(model.digest)}): its weights changed since it was saved, so replies kept for the old weights no longer match. Choose it again and save.`;
  return null;
}

export function GatewaySettingsForm({ gateway, connection, locked }: { gateway: GatewayOverview; connection: Connection | undefined; locked: string | null }) {
  const client = useQueryClient();
  const [draft, setDraft] = useState<GatewaySettings>(gateway.settings);
  // When the saved settings change (this form's Save, or another tab's), the form shows them; a read
  // that finds them unchanged keeps what the person is editing.
  const savedText = JSON.stringify(gateway.settings);
  useEffect(() => { setDraft(JSON.parse(savedText) as GatewaySettings); }, [savedText]);
  // Save is disabled once saved (nothing has changed), which drops its focus: the "Saved" line takes it.
  const savedLine = useRef<HTMLParagraphElement>(null);
  const save = useMutation({ mutationFn: saveGatewaySettings, onSuccess: saved => {
    setDraft(saved.settings);
    void client.invalidateQueries({ queryKey: gatewayOverviewKey });
  } });
  useEffect(() => { if (save.isSuccess) savedLine.current?.focus(); }, [save.isSuccess]);
  const saved = gateway.settings;
  const choices = gateway.choices;
  // The models to choose from: what Connect listed, and the saved route's models (so the saved choice is always shown).
  const known = new Map<string, RoutedModel & { label: string }>();
  for (const m of [saved.route?.first, saved.route?.fallback]) if (m) known.set(keyOf(m), { ...m, label: `${m.name} (saved, digest ${short(m.digest)})` });
  for (const m of connection?.models ?? []) if (!known.has(`${m.name}@${m.digest}`)) known.set(`${m.name}@${m.digest}`, { name: m.name, digest: m.digest, label: m.name });
  const models = [...known.entries()];
  const first = draft.route?.first;
  const fallback = draft.route?.fallback ?? null;
  const set = (patch: Partial<GatewaySettings>) => { save.reset(); setDraft(old => ({ ...old, ...patch })); };
  const chooseFirst = (key: string) => {
    const m = known.get(key);
    set({ route: m ? { first: { name: m.name, digest: m.digest }, fallback: fallback && fallback.name !== m.name ? fallback : null } : null });
  };
  const chooseFallback = (key: string) => {
    if (!first) return;
    const m = known.get(key);
    set({ route: { first, fallback: m ? { name: m.name, digest: m.digest } : null } });
  };
  const changed = JSON.stringify(draft) !== JSON.stringify(saved);
  const overallTooShort = draft.limits.overall_seconds < draft.limits.attempt_seconds;
  const blocked = locked ?? (overallTooShort ? "The overall limit cannot be less than the attempt limit." : !changed ? "Nothing has changed since the settings were saved." : null);
  const problems = [saved.route?.first, saved.route?.fallback].flatMap(m => m ? [routeProblem(m, connection)].filter(Boolean) as string[] : []);

  return <div className="ag-stack">
    {!saved.route && <p className="note">{connection ? "No model is routed yet: choose a first model below and save." : "Press Connect to choose the models (above): the gateway has none to send to yet."}</p>}
    {saved.route && !connection && <p className="ag-note">The saved route is shown. Press Connect above to choose other models or check that these are still installed.</p>}
    {problems.map(p => <p key={p} className="note">{p}</p>)}
    <fieldset className="ag-gw-fields">
      <legend>The cache</legend>
      <Explained id="agents.gateway.cache_on">
        {control => <label className="field"><span className="field__label">Cache</span>
          <select {...control} value={draft.cache.on ? "on" : "off"} disabled={!!locked}
            onChange={event => set({ cache: { ...draft.cache, on: event.target.value === "on" } })}>
            <option value="on">On: keep replies and answer repeats from them</option>
            <option value="off">Off: every request goes to a model</option>
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.ttl">
        {control => <label className="field"><span className="field__label">Time to live</span>
          <select {...control} value={draft.cache.ttl_seconds} disabled={!!locked}
            onChange={event => set({ cache: { ...draft.cache, ttl_seconds: Number(event.target.value) } })}>
            {choices.ttl_seconds.map(n => <option key={n} value={n}>{ttlWords(n)}</option>)}
          </select></label>}
      </Explained>
    </fieldset>
    <fieldset className="ag-gw-fields">
      <legend>The rate limit, per caller</legend>
      <Explained id="agents.gateway.capacity">
        {control => <label className="field"><span className="field__label">Permits in the bucket</span>
          <select {...control} value={draft.limit.capacity} disabled={!!locked}
            onChange={event => set({ limit: { ...draft.limit, capacity: Number(event.target.value) } })}>
            {choices.capacity.map(n => <option key={n} value={n}>{n}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.refill">
        {control => <label className="field"><span className="field__label">One permit added every</span>
          <select {...control} value={draft.limit.refill_seconds} disabled={!!locked}
            onChange={event => set({ limit: { ...draft.limit, refill_seconds: Number(event.target.value) } })}>
            {choices.refill_seconds.map(n => <option key={n} value={n}>{seconds(n)}</option>)}
          </select></label>}
      </Explained>
    </fieldset>
    <fieldset className="ag-gw-fields">
      <legend>The route and its time limits</legend>
      <Explained id="agents.gateway.first">
        {control => <label className="field"><span className="field__label">First model</span>
          <select {...control} value={first ? keyOf(first) : ""} disabled={!!locked || !models.length} onChange={event => chooseFirst(event.target.value)}>
            <option value="">{models.length ? "Choose a model" : "Press Connect to list the models"}</option>
            {models.map(([key, m]) => <option key={key} value={key}>{m.label}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.fallback">
        {control => <label className="field"><span className="field__label">Fallback model</span>
          <select {...control} value={fallback ? keyOf(fallback) : ""} disabled={!!locked || !first} onChange={event => chooseFallback(event.target.value)}>
            <option value="">No fallback</option>
            {models.filter(([, m]) => m.name !== first?.name).map(([key, m]) => <option key={key} value={key}>{m.label}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.attempt">
        {control => <label className="field"><span className="field__label">Attempt limit</span>
          <select {...control} value={draft.limits.attempt_seconds} disabled={!!locked}
            onChange={event => set({ limits: { ...draft.limits, attempt_seconds: Number(event.target.value) } })}>
            {choices.attempt_seconds.map(n => <option key={n} value={n}>{seconds(n)}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.overall">
        {control => <label className="field"><span className="field__label">Overall limit</span>
          <select {...control} value={draft.limits.overall_seconds} disabled={!!locked}
            onChange={event => set({ limits: { ...draft.limits, overall_seconds: Number(event.target.value) } })}>
            {choices.overall_seconds.map(n => <option key={n} value={n}>{seconds(n)}</option>)}
          </select></label>}
      </Explained>
    </fieldset>
    <p className="ag-note" id="ag-gw-save-sends">Save writes the gateway’s settings file and sends nothing to Ollama. Kept replies are not deleted: a reply kept for
      another model or digest simply stops matching.</p>
    <Explained action="agents.gateway.save">
      {control => <button {...control} type="button" className="button button--primary"
        aria-describedby={`ag-gw-save-sends ${control["aria-describedby"] ?? ""}`.trim()}
        disabled={!!blocked || save.isPending} onClick={() => save.mutate(draft)}>Save the gateway’s settings</button>}
    </Explained>
    {(locked || overallTooShort) && <p className="note">{blocked}</p>}
    <p className="visually-hidden" role="status" aria-live="polite">{save.isSuccess ? "The gateway’s settings were saved. Nothing was sent to Ollama." : ""}</p>
    {save.isSuccess && <p ref={savedLine} className="ag-note" tabIndex={-1}>Saved. Nothing was sent to Ollama.</p>}
    {save.isError && <ErrorState error={save.error} />}
  </div>;
}
