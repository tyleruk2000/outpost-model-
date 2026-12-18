/**
 * Start a Hugging Face dataset split's download from the Downloads page (lab-52o).
 *
 * Two steps, each only when the person presses its button: Plan asks the Hub for the
 * split's Parquet files (`POST /api/downloads/hub/plan`): their sizes, the SHA-256 the
 * Hub publishes for each, the licence and the total. Nothing is downloaded. Start
 * (`POST /api/downloads/hub/start`) names the total the person saw; the server plans
 * again and queues one checked download per file only if it is unchanged.
 */
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";

export interface HubPlan {
  dataset_id: string; renamed_from: string | null; config: string; split: string; url: string;
  revision: string | null; licence: string | null; licence_note: string | null; partial: boolean;
  files: { url: string; file_name: string; bytes: number; sha256: string | null }[];
  total_bytes: number; cap_bytes: number; fits: boolean; room: string | null;
}

type Choice = { dataset_id: string; config: string; split: string };

export function HubDownload() {
  const client = useQueryClient();
  const [choice, setChoice] = useState<Choice>({ dataset_id: "", config: "default", split: "train" });
  const [plan, setPlan] = useState<HubPlan | null>(null);
  const [busy, setBusy] = useState<"plan" | "start" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [started, setStarted] = useState<number | null>(null);
  const result = useRef<HTMLHeadingElement>(null);
  const done = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => { if (plan) result.current?.focus(); }, [plan]);
  useLayoutEffect(() => { if (started !== null) done.current?.focus(); }, [started]);
  const ready = choice.dataset_id.trim() && choice.config.trim() && choice.split.trim();

  function change(field: keyof Choice, value: string) {
    setChoice(previous => ({ ...previous, [field]: value }));
    setPlan(null);
    setStarted(null);
    setError(null);
  }
  async function planIt(event: FormEvent) {
    event.preventDefault();
    if (!ready || busy) return;
    setBusy("plan"); setError(null); setPlan(null); setStarted(null);
    try {
      setPlan(await api.post<HubPlan>("/api/downloads/hub/plan", { ...choice, dataset_id: choice.dataset_id.trim() }));
    } catch (problem) { setError(problem); } finally { setBusy(null); }
  }
  async function startIt() {
    if (!plan || busy) return;
    setBusy("start"); setError(null);
    try {
      const reply = await api.post<{ downloads: unknown[] }>("/api/downloads/hub/start",
        { dataset_id: plan.dataset_id, config: plan.config, split: plan.split, confirm_total_bytes: plan.total_bytes });
      setStarted(reply.downloads.length);
      setPlan(null);
      void client.invalidateQueries({ queryKey: ["downloads"] });
    } catch (problem) { setError(problem); } finally { setBusy(null); }
  }

  return <section className="dl-section dl-hub" aria-labelledby="dl-hub-heading">
    <h2 id="dl-hub-heading">Download a Hugging Face dataset</h2>
    <p>The <GlossaryTerm term="Hugging Face Hub">Hugging Face Hub</GlossaryTerm> keeps public datasets, and for many of them publishes a copy as <GlossaryTerm term="Parquet">Parquet</GlossaryTerm> files, a column-by-column file format for tables. Name a dataset, one
      of its configurations (a version or subset) and a split (such as train), then plan: the lab asks the Hub what the files
      are and how large, and shows the licence before anything is fetched. Nothing is sent until you press a button.</p>
    <form className="dl-settings dl-hub__fields" onSubmit={event => void planIt(event)}>
      <Explained id="downloads.hub.dataset">{control => <label className="field">
        <span className="field__label">Hub dataset</span>
        <input {...control} className="field__input" value={choice.dataset_id} placeholder="owner/name" spellCheck={false} maxLength={200}
          onChange={event => change("dataset_id", event.target.value)} />
      </label>}</Explained>
      <Explained id="downloads.hub.config">{control => <label className="field">
        <span className="field__label">Hub configuration</span>
        <input {...control} className="field__input" value={choice.config} spellCheck={false} maxLength={200}
          onChange={event => change("config", event.target.value)} />
      </label>}</Explained>
      <Explained id="downloads.hub.split">{control => <label className="field">
        <span className="field__label">Hub split</span>
        <input {...control} className="field__input" value={choice.split} spellCheck={false} maxLength={200}
          onChange={event => change("split", event.target.value)} />
      </label>}</Explained>
      <Explained action="downloads.hub.plan">{control => <button {...control} type="submit" className="button" disabled={!ready || busy !== null}>Plan the download</button>}</Explained>
    </form>
    {busy === "plan" && <Loading label="Asking the Hub for the split's files" />}
    {busy === "start" && <Loading label="Queueing the downloads" />}
    {error !== null && <ErrorState error={error} />}
    {started !== null && <p ref={done} tabIndex={-1} role="status">{formatCount(started)} {started === 1 ? "download" : "downloads"} queued. Each file is
      checked against its size and SHA-256 when it arrives; follow them above. They are kept in Downloads: to make a
      dataset of the text, choose the same split in <Link to="/datasets">Datasets</Link>, which reads these files where
      they are, if they are unchanged since their SHA-256 was checked, instead of fetching them again.</p>}
    {plan && <div className="dl-hub__plan">
      <h3 ref={result} tabIndex={-1}>{plan.dataset_id} · {plan.config} · {plan.split}</h3>
      {plan.renamed_from && <p>The Hub knows {plan.renamed_from} by this newer name.</p>}
      <dl className="dl-hub__facts">
        <dt>Licence</dt><dd>{plan.licence ?? plan.licence_note} · <a href={plan.url} target="_blank" rel="noreferrer">dataset page</a></dd>
        <dt>Files</dt><dd>{formatCount(plan.files.length)} Parquet {plan.files.length === 1 ? "file" : "files"}, {formatBytes(plan.total_bytes)} ({formatCount(plan.total_bytes)} bytes) in all</dd>
        <dt>Checked</dt><dd>{plan.files.every(file => file.sha256) ? "Every file has a SHA-256 published by the Hub; each download is checked against it."
          : `${formatCount(plan.files.filter(file => !file.sha256).length)} of the files have no published SHA-256; those are checked by size only.`}</dd>
        <dt>Room</dt><dd>{plan.fits ? "Fits in the space the download location has free." : plan.room}</dd>
      </dl>
      {plan.partial && <p>The Hub converted only the start of this dataset, so these files hold part of it.</p>}
      <p>Read the licence on the dataset page before you use the text. Starting fetches every file listed, from Hugging Face&apos;s storage, from the lab computer.</p>
      <Explained action="downloads.hub.start">{control => <button {...control} type="button" className="button button--primary"
        disabled={!plan.fits || busy !== null} onClick={() => void startIt()}>Start downloads</button>}</Explained>
    </div>}
  </section>;
}
