import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { DownloadLists, DownloadSettings } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { locationsQuery } from "../../api/locationQueries";
import { planKey, settingsKey, useSettings } from "./queries";

function SettingsForm({ settings, running }: { settings: DownloadSettings; running: number }) {
  const client = useQueryClient();
  // Fields the person has not edited follow changes made in another tab.
  const [concurrency, setConcurrency] = useState<number>();
  const [rate, setRate] = useState<string>();
  const locations = useQuery(locationsQuery);
  const [destination, setDestination] = useState<string>();
  const stored = settings.rate_limit_bytes_per_second;
  const rateText = rate ?? (stored === null ? "" : String(stored / 1000));
  const change = useMutation({
    mutationFn: (fields: Partial<DownloadSettings>) => api.put<DownloadSettings>("/api/downloads/settings", fields),
    onSuccess: (saved) => {
      client.setQueryData(settingsKey, saved);
      setConcurrency(undefined);
      setRate(undefined);
      setDestination(undefined);
      void client.invalidateQueries({ queryKey: planKey });
    },
  });
  const dirty = concurrency !== undefined || rate !== undefined || destination !== undefined;
  return <form className="dl-settings" onSubmit={(event) => {
    event.preventDefault();
    const fields: Partial<DownloadSettings> = {};
    if (concurrency !== undefined) fields.concurrency = concurrency;
    if (rate !== undefined) fields.rate_limit_bytes_per_second = rate === "" ? null : Math.round(Number(rate) * 1000);
    if (destination !== undefined) fields.download_location_id = destination;
    change.mutate(fields);
  }}>
    <Explained id="downloads.settings.location">
      {control => <label className="field"><span className="field__label">Location for new downloads</span>
        <select {...control} className="field__input" value={destination ?? settings.download_location_id ?? "local"} disabled={change.isPending}
          onChange={event => setDestination(event.target.value)}>
          <option value="local">Lab data folder</option>
          {locations.data?.locations.filter(item => item.id !== "local").map(item =>
            <option key={item.id} value={item.id} disabled={!item.connected}>{item.name}{item.connected ? "" : " (disconnected)"}</option>)}
        </select></label>}
    </Explained>
    {locations.isPending && <p role="status">Loading download locations…</p>}
    {locations.isError && <p className="dl-meta">Could not read download locations. <button className="button" type="button" data-no-explain="view" onClick={() => void locations.refetch()}>Try locations again</button></p>}
    <p className="dl-meta">To list another drive here, add it on <Link to="/storage">Storage</Link>.</p>
    <Explained id="downloads.settings.concurrency">
      {control => <label className="field"><span className="field__label">Downloads at once</span>
        <select {...control} className="field__input num" value={concurrency ?? settings.concurrency} disabled={change.isPending}
          onChange={(event) => setConcurrency(Number(event.target.value))}>
          {Array.from({ length: 8 }, (_, i) => <option key={i + 1}>{i + 1}</option>)}
        </select>
      </label>}
    </Explained>
    {/* service.py DownloadService._admit starts the next download only while fewer than `concurrency` run; nothing stops a running one. */}
    {concurrency !== undefined && concurrency < running && <p className="dl-meta" role="status">
      {running} downloads are running now. Saving {concurrency} stops none of them: each finishes, and a waiting download starts only when fewer than {concurrency} {concurrency === 1 ? "is" : "are"} running.</p>}
    <Explained id="downloads.settings.rate">
      {control => <label className="field"><span className="field__label">Shared speed limit (kB/s)</span>
        <input {...control} className="field__input num" type="number" min="16" step="0.001" value={rateText} disabled={change.isPending}
          placeholder="No limit" onChange={(event) => setRate(event.target.value)} />
      </label>}
    </Explained>
    <Explained action="downloads.settings.save">
      {control => <button type="submit" className="button" {...control} disabled={!dirty || change.isPending}>Save settings</button>}
    </Explained>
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
    {query.data && <SettingsForm settings={query.data} running={lists.in_progress.filter(d => d.state === "running").length} />}
    {lists.in_progress.some((d) => d.state === "paused") &&
      <p className="dl-meta">Resuming contacts the sources listed under In progress to fetch the rest of the paused files.</p>}
    <div className="dl-actions">
      <Explained action="downloads.bulk.pause">
        {control => <button type="button" className="button" {...control} disabled={bulk.isPending || !lists.in_progress.some((d) => d.state !== "paused")} onClick={() => bulk.mutate("pause")}>Pause all</button>}
      </Explained>
      <Explained action="downloads.bulk.resume">
        {control => <button type="button" className="button" {...control} disabled={bulk.isPending || !lists.in_progress.some((d) => d.state === "paused")} onClick={() => bulk.mutate("resume")}>Resume all</button>}
      </Explained>
    </div>
    {bulk.isError && <ErrorState error={bulk.error} />}
    {bulk.data && <p role="status">{bulk.data.paused !== undefined ? `Downloads paused: ${bulk.data.paused}` : `Downloads resumed: ${bulk.data.resumed}`}.</p>}
  </section>;
}
