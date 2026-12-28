import { useLayoutEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LearningFlow } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import { formatBytes, formatCount, formatLearningRate } from "../../components/format";
import { runOptionLabel, useRecordNames } from "../../components/recordNames";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { canGrow, figure, treeLimitsQuery, treeQuery, treesQuery, useTreeJob, type NodeId, type TreeLimits, type TreeSummary } from "./api";
import { TreeView, treeGuide } from "./TreeView";
import "./modelTree.css";

const NODES: NodeId[] = ["base", "fine_tune", "adapter", "merged", "average", "int8", "int4"];
const stages: Record<string, string> = {
  opening: "Opening the fine-tune’s first and last saves", measuring: "Measuring the base and the full fine-tune",
  adapter: "Training the adapter", merging: "Merging", quantising: "Quantising", saving: "Saving the files",
};

/** Choose a finished fine-tune, the adapter's rank and learning rate, and grow its tree. */
function GrowForm({ limits, onGrown }: { limits: TreeLimits; onGrown: (id: string) => void }) {
  const runs = useQuery(readOnlyRunsQuery);
  const names = useRecordNames();
  const [runId, setRunId] = useState("");
  const [rank, setRank] = useState(String(limits.default_rank));
  const [rate, setRate] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const job = useTreeJob(onGrown);
  const stop = useExplained("modelTree.grow.stop", "action");
  if (runs.isError) return <ErrorState error={runs.error} retry={() => void runs.refetch()} />;
  if (runs.isPending) return <Loading label="Loading your runs" />;
  const eligible = runs.data.filter(canGrow);
  if (!eligible.length) return <Empty title="No finished fine-tune yet"
    hint="A tree grows from a fine-tune: a saved GPT trained further on new text. Its first save holds the original weights (the base) and its last save the fine-tuned ones. Fine-tune a GPT you trained, then come back."
    action={<Link className="button" to="/train/fine-tune">Fine-tune a saved GPT</Link>} />;
  const run = eligible.find(r => r.id === runId) ?? eligible[0]!;
  // As the server decides: private unless the run records that its data was not (model_tree/build.py _child).
  const isPrivate = (run.config.trained_on as { dataset_private?: boolean } | undefined)?.dataset_private !== false;
  const rateValue = rate.trim() === "" ? null : Number(rate);
  const rateValid = rateValue === null || (Number.isFinite(rateValue) && rateValue >= limits.min_learning_rate && rateValue <= limits.max_learning_rate);
  const fineTuneRate = typeof run.config.learning_rate === "number" ? run.config.learning_rate : undefined;
  function grow() {
    if (!rateValid || job.busy || (isPrivate && !confirmed)) return;
    void job.start({ run_id: run.id, rank: Number(rank), learning_rate: rateValue, confirm_private: isPrivate && confirmed });
  }
  const s = job.status;
  return <form className="tree-form" onSubmit={event => { event.preventDefault(); grow(); }}>
    <fieldset disabled={job.busy} className="tree-fields">
      <legend>Grow a tree</legend>
      <Explained id="modelTree.grow.run">{control => <label>Fine-tune to grow from<select {...control} value={run.id} onChange={e => { setRunId(e.target.value); setConfirmed(false); }}>
        {eligible.map(r => <option key={r.id} value={r.id}>{runOptionLabel(r, names, [`${formatCount(r.total_steps)} updates`, `validation loss ${r.last_val_loss === null ? "not measured" : figure(r.last_val_loss)}`])}</option>)}
      </select></label>}</Explained>
      <Explained id="modelTree.grow.rank">{control => <label>Adapter rank<select {...control} value={rank} onChange={e => setRank(e.target.value)}>
        {limits.ranks.map(r => <option key={r} value={r}>{r}</option>)}
      </select></label>}</Explained>
      <Explained id="modelTree.grow.learning_rate">{control => <label>Adapter learning rate<input {...control} type="number" inputMode="decimal" step="any"
        min={limits.min_learning_rate} max={limits.max_learning_rate} placeholder={fineTuneRate === undefined ? "the fine-tune’s" : `${formatLearningRate(fineTuneRate)} (the fine-tune’s)`}
        value={rate} onChange={e => setRate(e.target.value)} /></label>}</Explained>
      {isPrivate && <Explained id="modelTree.grow.confirm_private">{control => <label className="tree-check-field"><input {...control} type="checkbox" checked={confirmed} onChange={e => setConfirmed(e.target.checked)} />Use this fine-tune’s private data</label>}</Explained>}
    </fieldset>
    {!rateValid && <p role="alert">Choose a learning rate from {formatLearningRate(limits.min_learning_rate)} to {formatLearningRate(limits.max_learning_rate)}, or leave it empty to use the fine-tune’s.</p>}
    <div className="tree-actions">
      <Explained action="modelTree.grow.grow">{control => <button {...control} className="button button--primary" disabled={!rateValid || job.busy || (isPrivate && !confirmed)}>Grow the tree</button>}</Explained>
      {job.busy && <><button type="button" className="button" data-action="modelTree.grow.stop" aria-describedby={stop.help.describedId} onClick={job.cancel}>Stop growing</button><ControlHelp {...stop.help} /></>}
    </div>
    <div role="status" className="tree-status">
      {job.busy && !s && "Waiting for the lab…"}
      {s?.state === "running" && <>{stages[s.stage] ?? s.stage} · {s.elapsed_seconds.toFixed(1)} s{s.total > 0 && <> · update {formatCount(s.done)} of {formatCount(s.total)} <progress value={s.done} max={s.total} aria-label={stages[s.stage] ?? s.stage} /></>}</>}
      {s?.state === "completed" && `Grown in ${s.elapsed_seconds.toFixed(2)} s on this computer.`}
      {s?.state === "cancelled" && "Stopped. Nothing was kept."}
    </div>
    {job.error != null && <ErrorState error={job.error} />}
  </form>;
}

/** One saved tree, opened (a private one only after the person confirms). */
function SavedTree({ id, isPrivate, node, onNode }: { id: string; isPrivate: boolean; node: NodeId; onNode: (id: NodeId, focus: boolean) => void }) {
  const [confirmed, setConfirmed] = useState(false);
  const tree = useQuery({ ...treeQuery(id, confirmed), enabled: !isPrivate || confirmed });
  if (isPrivate && !confirmed) return <div className="tree-section">
    <p>This tree was grown from private data. Its weights and measurements come from that data.</p>
    <Explained id="modelTree.trees.confirm_private">{control => <label className="tree-check-field"><input {...control} type="checkbox" checked={confirmed} onChange={e => setConfirmed(e.target.checked)} />Open this private tree</label>}</Explained>
  </div>;
  if (tree.isError) return <ErrorState error={tree.error} retry={() => void tree.refetch()} />;
  if (tree.isPending) return <Loading label="Opening the tree" />;
  return <TreeView tree={tree.data} node={node} onNode={onNode} />;
}

/** The Model tree screen: make a full fine-tune's siblings by hand (adapter, merges, quantised copies) and compare them. */
export function ModelTree() {
  const [search, setSearch] = useSearchParams();
  const client = useQueryClient();
  const limits = useQuery(treeLimitsQuery);
  const trees = useQuery(treesQuery);
  const requested = search.get("node") as NodeId | null;
  const node: NodeId = requested && NODES.includes(requested) ? requested : "base";
  const chosen = trees.data?.find(t => t.id === search.get("tree")) ?? trees.data?.[0];
  const [deleted, setDeleted] = useState<string | null>(null);
  const deletedLine = useRef<HTMLParagraphElement>(null);
  // The deleted tree's question is gone with it: focus the line saying what went.
  useLayoutEffect(() => { if (deleted) deletedLine.current?.focus(); }, [deleted]);
  function choose(next: Record<string, string>) {
    setSearch(previous => { const params = new URLSearchParams(previous); for (const [key, value] of Object.entries(next)) params.set(key, value); return params; }, { replace: true });
  }
  function grown(id: string) {
    setDeleted(null);
    void client.invalidateQueries({ queryKey: ["modelTree", "trees"] }).then(() => choose({ tree: id, node: "base" }));
  }
  return <Page title="Model tree" lede={<>On the <GlossaryTerm term="Hugging Face Hub">Hugging Face Hub</GlossaryTerm>, a model’s page shows its model tree: the base model and the models made from it, sorted into fine-tunes, adapters, merges and quantisations. Here you make one of each yourself, from a GPT you trained, and measure what really changed. Sizes are in bytes, <GlossaryTerm term="Kibibyte">KiB</GlossaryTerm> (1,024 bytes) or MiB (1,024 KiB).</>}
    actions={<Link className="button" to={treeGuide}>Read the guide</Link>}>
    <div className="model-tree">
      <section className="tree-section" aria-labelledby="tree-idea-heading">
        <h2 id="tree-idea-heading">Four ways to make a new model from one you have</h2>
        <p>A trained model is a long list of numbers, its <GlossaryTerm term="Parameter">weights</GlossaryTerm>. The model you start from is the <GlossaryTerm term="Base model">base model</GlossaryTerm>. Each kind on the Hub’s tree is a different way of making new numbers from it, and each costs a different amount to store and to run. The <GlossaryTerm term="Held-back loss">held-back loss</GlossaryTerm> measures how well each result predicts text it never trained on: lower is better.</p>
        <LearningFlow label="The four branches of the tree" steps={[
          { label: "Full fine-tune", detail: "Train every weight further on new text. The lab’s Train screen already does this; its first save keeps the base.", why: "The most freedom to change, and a whole new full-size file.", next: "The tree's first branch." },
          { label: "Adapter (LoRA)", detail: <>Freeze the base and learn two thin <GlossaryTerm term="Matrix rank">matrices</GlossaryTerm> per attention layer whose product is added to that layer’s weight.</>, why: "A tiny file, but it needs the base beside it to run.", next: "Folded into the base, or kept separate." },
          { label: "Merge", detail: "Fold the adapter into the base (W0 + B @ A), and separately average the full fine-tune with that result.", why: "One file again, nothing extra to load; averaging combines two fine-tunes without training.", next: "The merged model is quantised." },
          { label: "Quantisation", detail: <>Store the merged model’s weights as <GlossaryTerm term="Affine quantisation">8-bit or 4-bit</GlossaryTerm> whole numbers with a scale per row.</>, why: "A smaller file, at the cost of a little rounding error in every weight.", next: "Compare sizes and held-back losses." },
        ]} />
      </section>
      <section className="tree-section" aria-labelledby="tree-grow-heading">
        <h2 id="tree-grow-heading">Grow a tree from your fine-tune</h2>
        <p>The lab reads your fine-tune’s first save (the base) and last save (the full fine-tune), trains the adapter on the same text, makes the merges and the quantised copies, measures every one on the fine-tune’s held-back text and saves each as a <GlossaryTerm term="Safetensors">safetensors</GlossaryTerm> file. Nothing already saved is changed. Here, a 2-layer GPT 32 wide (narrower than the Tiny preset’s 64) with a 200-update fine-tune took about half a second.</p>
        {limits.isError ? <ErrorState error={limits.error} retry={() => void limits.refetch()} /> : limits.isPending ? <Loading label="Loading the choices" /> : <GrowForm limits={limits.data} onGrown={grown} />}
      </section>
      <section className="tree-section" aria-labelledby="tree-saved-heading">
        <h2 id="tree-saved-heading">Saved trees</h2>
        {deleted ? <p className="note" role="status" tabIndex={-1} ref={deletedLine}>{deleted}</p> : null}
        {trees.isError ? <ErrorState error={trees.error} retry={() => void trees.refetch()} /> : trees.isPending ? <Loading label="Loading saved trees" /> : !trees.data.length || !chosen
          ? <Empty title="No tree grown yet" hint="Grow one above: every model in it is made and measured on this computer." />
          : <Explained id="modelTree.trees.tree">{control => <label className="tree-picker">Saved tree<select {...control} value={chosen.id} onChange={e => choose({ tree: e.target.value })}>
            {trees.data.map(t => <option key={t.id} value={t.id}>{t.made_at.replace("T", " ").slice(0, 16)} · fine-tune {t.fine_tune_run} · rank {t.rank}{t.private ? " · private" : ""}</option>)}
          </select></label>}</Explained>}
        {chosen && <p>The tree’s 8-bit and 4-bit copies save file space but compute at 32 bits. To time the fine-tune itself in six number formats, from a cold start, open <Link to={`/edge?run=${encodeURIComponent(chosen.fine_tune_run)}`}>Speed, size and quality</Link> with it chosen.</p>}
        {chosen && <ConfirmDeletion key={chosen.id} label="Delete this tree" title="Delete this model tree?"
          load={serverDeletion("model-tree", chosen.id).load} confirm={serverDeletion("model-tree", chosen.id).confirm}
          keeps={<p>The fine-tune it was grown from is kept, with its own saves.</p>}
          onDeleted={preview => {
            const gone = chosen.id;
            const name = preview.items[0]?.name.replace(/^Model tree/, "the model tree") ?? "the model tree";
            setDeleted(`Deleted ${name}${preview.bytes == null ? "" : ` (${formatBytes(preview.bytes)})`}.`);
            setSearch(previous => { const params = new URLSearchParams(previous); params.delete("tree"); params.delete("node"); return params; }, { replace: true });
            // Drop it from the list at once, so the screen never opens the tree that is gone.
            client.setQueryData<TreeSummary[]>(treesQuery.queryKey, list => list?.filter(t => t.id !== gone));
            void client.invalidateQueries({ queryKey: treesQuery.queryKey });
            void client.invalidateQueries({ queryKey: ["storage"] });
          }} />}
      </section>
      {chosen && <SavedTree key={chosen.id} id={chosen.id} isPrivate={chosen.private} node={node} onNode={id => choose({ tree: chosen.id, node: id })} />}
    </div>
  </Page>;
}
