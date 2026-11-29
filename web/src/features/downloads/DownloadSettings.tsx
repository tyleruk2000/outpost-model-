import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../api/client";
import type { DownloadLists, DownloadSettings } from "../../api/types";
import { ErrorState, Loading } from "../../components/StateViews";
import { planKey, settingsKey, useSettings } from "./queries";

function SettingsForm({ settings }: { settings: DownloadSettings }) {
  const client = useQueryClient();
  // Fields the person has not edited follow changes made in another tab.
  const [concurrency, setConcurrency] = useState<number>();
  const [rate, setRate] = useState<string>();
  const stored = settings.rate_limit_bytes_per_second;
  const rateText = rate ?? (stored === null ? "" : String(stored / 1000));
  const change = useMutation({
    mutationFn: (fields: Partial<DownloadSettings>) => api.put<DownloadSettings>("/api/downloads/settings", fields),
    onSuccess: (saved) => {
      client.setQueryData(settingsKey, saved);
      setConcurrency(undefined);
      setRate(undefined);
      void client.invalidateQueries({ queryKey: planKey });
    },
  });
  const dirty = concurrency !== undefined || rate !== undefined;
  return <form className="dl-settings" onSubmit={(event) => {
    event.preventDefault();
    const fields: Partial<DownloadSettings> = {};
    if (concurrency !== undefined) fields.concurrency = concurrency;
    if (rate !== undefined) fields.rate_limit_bytes_per_second = rate === "" ? null : Math.round(Number(rate) * 1000);
    change.mutate(fields);
  }}>
    <label className="field"><span className="field__label">Downloads at once</span>
      <select className="field__input num" value={concurrency ?? settings.concurrency} disabled={change.isPending}
        onChange={(event) => setConcurrency(Number(event.target.value))}>
        {Array.from({ length: 8 }, (_, i) => <option key={i + 1}>{i + 1}</option>)}
      </select>
    </label>
    <label className="field"><span className="field__label">Shared speed limit (kB/s)</span>
      <input className="field__input num" type="number" min="16" step="0.001" value={rateText} disabled={change.isPending}
        aria-describedby="download-rate-help" onChange={(event) => setRate(event.target.value)} />
    </label>
    <button type="submit" className="button" disabled={!dirty || change.isPending}>Save settings</button>
    <p className="dl-meta" id="download-rate-help">Leave the limit blank for unlimited speed, or enter at least 16 kB/s.</p>
    {change.isError && <ErrorState error={change.error} />}
    {change.isSuccess && !dirty && <p role="status">Download settings saved.</p>}
  </form>;
}

export function DownloadSettingsPanel({ lists }: { lists: DownloadLists }) {
  const query = useSettings();
  const client = useQueryClient();
  const bulk = useMutation({
    mutationFn: (action: "pause" | "resume") => api.post<{ paused?: number; resumed?: number }>(`/api/downloads/${action}-all`),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["downloads"] });
      void client.invalidateQueries({ queryKey: ["tasks"] });
    },
  });
  return <section className="dl-section" aria-labelledby="download-settings">
    <h2 id="download-settings">Download settings</h2>
    {query.isPending && <Loading label="Loading settings" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && <SettingsForm settings={query.data} />}
    {lists.in_progress.some((d) => d.state === "paused") &&
      <p className="dl-meta">Resuming contacts the sources listed under In progress to fetch the rest of the paused files.</p>}
    <div className="dl-actions">
      <button type="button" className="button" disabled={bulk.isPending || !lists.in_progress.some((d) => d.state !== "paused")} onClick={() => bulk.mutate("pause")}>Pause all</button>
      <button type="button" className="button" disabled={bulk.isPending || !lists.in_progress.some((d) => d.state === "paused")} onClick={() => bulk.mutate("resume")}>Resume all</button>
    </div>
    {bulk.isError && <ErrorState error={bulk.error} />}
    {bulk.data && <p role="status">{bulk.data.paused !== undefined ? `Downloads paused: ${bulk.data.paused}` : `Downloads resumed: ${bulk.data.resumed}`}.</p>}
  </section>;
}
