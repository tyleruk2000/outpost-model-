import { useState } from "react";
import { Link } from "react-router";
import { BarList } from "../../components/BarList";
import { Explained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { SignedBars } from "../../components/SignedBars";
import { TableScroll } from "../../components/TableScroll";
import { duration, figure, percent, sigmoid, treePath, visible, type FitResult, type Held, type HeldRow } from "./api";
import { question, TreeDrawing, TreeOutline } from "./TreeDiagram";
import { formatCount } from "../../components/format";
import { shortId } from "../../components/recordNames";

const yesNo = (target: number) => target ? "yes" : "no";
const loss = (yes: number, target: number) => -Math.log(target ? yes : 1 - yes);

function Confusion({ held, caption }: { held: Held; caption: string }) {
  return <TableScroll label={caption}><table className="data-table classic-confusion">
    <caption>{caption}</caption>
    <thead><tr><th scope="col">Model said</th><th scope="col" className="data-table__num">Next token did start a word</th><th scope="col" className="data-table__num">Did not</th></tr></thead>
    <tbody>
      <tr><th scope="row">Yes (chance above 50%)</th><td className="data-table__num">{held.true_yes}</td><td className="data-table__num">{held.false_yes}</td></tr>
      <tr><th scope="row">No</th><td className="data-table__num">{held.false_no}</td><td className="data-table__num">{held.true_no}</td></tr>
    </tbody>
  </table></TableScroll>;
}

function RowPicker({ rows, value, onChange }: { rows: HeldRow[]; value: number; onChange: (index: number) => void }) {
  return <Explained id="classic.results.row">{control => <label className="classic-row-picker">Held-back row
    <select {...control} value={value} onChange={e => onChange(Number(e.target.value))}>
      {rows.map((row, i) => <option key={row.position} value={i}>Position {row.position}: “{visible(row.previous_piece)}” then “{visible(row.next_piece)}” · {yesNo(row.target)}</option>)}
    </select></label>}</Explained>;
}

function TableSection({ data }: { data: FitResult }) {
  const t = data.table;
  return <section className="classic-section" aria-labelledby="classic-table-heading">
    <h2 id="classic-table-heading">1. The table every model learns from</h2>
    <p>A <GlossaryTerm term="Feature">feature</GlossaryTerm> is a column of numbers describing each example; the <GlossaryTerm term="Target">target</GlossaryTerm> is the answer to learn. Here every row is one position in your training text. Its five features describe only the tokens <em>before</em> that position, and its target says whether the next token starts a word (1) or not (0). Learning answers from rows like these is <GlossaryTerm term="Supervised learning">supervised learning</GlossaryTerm>.</p>
    <dl className="classic-facts">
      <div><dt>Training rows</dt><dd>{formatCount(t.train_rows)}</dd></div>
      <div><dt>Rows whose answer is yes</dt><dd>{formatCount(t.train_yes)} ({percent(t.train_yes / t.train_rows)})</dd></div>
      <div><dt>Held-back rows</dt><dd>{t.held_rows}</dd></div>
      <div><dt>Vocabulary entries that start a word</dt><dd>{data.word_start_ids} of {data.vocab_size}</dd></div>
    </dl>
    <p>Source: {data.dataset_name ?? data.dataset_id}, {data.tokeniser_type} tokeniser, the IDs of count model <Link to={`/ngram/${data.model_id}`}>{shortId(data.model_id, "countModel")}</Link>, rechecked against their fingerprints just now. {t.train_capped ? `The training split has ${formatCount(t.train_tokens)} tokens; the table uses its first ${formatCount(t.max_train_rows)} positions so a fit stays quick on one CPU thread.` : `Every position of the ${formatCount(t.train_tokens)}-token training split is a row.`} The held-back rows are positions 1 to {t.held_rows} of the validation split: the same positions Score N-gram uses.</p>
    <TableScroll label="The first 20 training rows"><table className="data-table classic-preview">
      <caption>The first {t.preview.length} training rows, with the text they came from (␣ is a space, ↵ a new line)</caption>
      <thead><tr><th scope="col">Position</th><th scope="col">Token before that</th><th scope="col">Previous token</th>
        {data.features.map(f => <th scope="col" key={f.name} className="data-table__num">{f.label}</th>)}
        <th scope="col">Next token</th><th scope="col" className="data-table__num">Starts a word</th></tr></thead>
      <tbody>{t.preview.map(row => <tr key={row.position}>
        <td className="data-table__num">{row.position}</td><td><code>{visible(row.piece_before_that)}</code></td><td><code>{visible(row.previous_piece)}</code></td>
        {row.features.map((v, i) => <td key={i} className="data-table__num">{v}</td>)}
        <td><code>{visible(row.next_piece)}</code></td><td className="data-table__num">{row.target}</td></tr>)}</tbody>
    </table></TableScroll>
    <p>A token starts a word when its text begins with a space, tab or new line. A token ID is a name, not an amount (ID 40 is not “more” than ID 3), so the columns describe tokens with numbers that do mean something. “Tokens since the last word start” stops at 20.</p>
    <ExplainPanel topic="classic_table" />
  </section>;
}

function LogisticSection({ data, row }: { data: FitResult; row: HeldRow }) {
  const l = data.logistic;
  const index = data.held_rows.indexOf(row);
  const parts = data.features.map((f, i) => {
    const standard = (row.features[i]! - l.mean[i]!) / l.scale[i]!;
    return { label: f.label, value: row.features[i]!, mean: l.mean[i]!, scale: l.scale[i]!, standard, weight: l.weights[i]!, contribution: standard * l.weights[i]! };
  });
  const score = l.bias + parts.reduce((sum, p) => sum + p.contribution, 0);
  const chance = sigmoid(score);
  return <section className="classic-section" aria-labelledby="classic-logistic-heading">
    <h2 id="classic-logistic-heading">2. Logistic regression: one weight per column</h2>
    <p><GlossaryTerm term="Logistic regression">Logistic regression</GlossaryTerm> multiplies each column by a weight, adds the products and a bias to get a score, and squashes the score into a chance with the <GlossaryTerm term="Sigmoid">sigmoid</GlossaryTerm>, 1 ÷ (1 + e<sup>−score</sup>). Training started every weight at 0 (every chance 50%) and took {l.losses.length - 1} steps of gradient descent, each moving every weight a little in the direction that lowers the <GlossaryTerm term="Log loss">log loss</GlossaryTerm> on all {formatCount(data.table.train_rows)} training rows. The lab’s GPT is also trained by moving its weights against the gradient of a log loss, but with the <GlossaryTerm term="AdamW">AdamW</GlossaryTerm> optimiser, on batches of windows rather than every row at once, and with far more weights than five.</p>
    <div className="classic-pair">
      <LineChart series={[{ name: "Training log loss", points: l.losses.map((y, x) => ({ x, y })) }]} xLabel="Gradient descent step" yLabel="Log loss (nats per row)" height={220} formatY={v => figure(v, 3)} />
      <div>
        <SignedBars label="Learned weights (per standard deviation of each column)" items={data.features.map((f, i) => ({ key: f.name, label: f.label, value: l.weights[i]! }))}
          negativeName="pushes towards no" positiveName="pushes towards yes" format={v => figure(v, 3)} />
        <p>Bias {figure(l.bias, 4)}. Each column was first <GlossaryTerm term="Standardisation">standardised</GlossaryTerm> (its training mean subtracted, divided by its spread), so a weight is what one typical step in that column adds to the score. A weight of 0 means the column never varied in training, or did not help.</p>
      </div>
    </div>
    <details className="classic-worked" open>
      <summary>Worked example: held-back position {row.position}, “{visible(row.previous_piece)}” then “{visible(row.next_piece)}”</summary>
      <TableScroll label="Logistic regression worked example"><table className="data-table">
        <thead><tr><th scope="col">Column</th><th scope="col" className="data-table__num">Value</th><th scope="col" className="data-table__num">Training mean</th><th scope="col" className="data-table__num">Spread</th><th scope="col" className="data-table__num">Standardised</th><th scope="col" className="data-table__num">Weight</th><th scope="col" className="data-table__num">Weight × standardised</th></tr></thead>
        <tbody>{parts.map(p => <tr key={p.label}><th scope="row">{p.label}</th><td className="data-table__num">{p.value}</td><td className="data-table__num">{figure(p.mean)}</td><td className="data-table__num">{figure(p.scale)}</td><td className="data-table__num">{figure(p.standard)}</td><td className="data-table__num">{figure(p.weight)}</td><td className="data-table__num">{figure(p.contribution)}</td></tr>)}</tbody>
      </table></TableScroll>
      <p>Score = bias {figure(l.bias)}{parts.map(p => (p.contribution < 0 ? " − " : " + ") + figure(Math.abs(p.contribution))).join("")} = <strong>{figure(score)}</strong>. Chance of a word start = 1 ÷ (1 + e<sup>−({figure(score)})</sup>) = <strong>{percent(chance)}</strong>. The answer was {yesNo(row.target)}, so this row’s log loss is −ln({figure(row.target ? chance : 1 - chance)}) = {figure(loss(chance, row.target))} nats.{Math.abs(score - l.held_scores[index]!) > 1e-9 ? " (The server’s score differs: report this.)" : " The server computed the same score."}</p>
    </details>
    <p>On the {data.table.held_rows} held-back rows: log loss {figure(l.held.log_loss)} nats per row, {percent(l.held.accuracy)} right. Training log loss {figure(l.train_log_loss)}.</p>
    <Confusion held={l.held} caption="Logistic regression on the held-back rows" />
    <ExplainPanel topic="classic_logistic" />
  </section>;
}

function TreeSection({ data, row, depth, setDepth }: { data: FitResult; row: HeldRow; depth: number; setDepth: (d: number) => void }) {
  const fitted = data.trees.find(t => t.depth === depth) ?? data.trees[0]!;
  const nodes = fitted.nodes;
  const path = treePath(nodes, row.features);
  const leaf = nodes[path.at(-1)!]!;
  const [selected, setSelected] = useState(0);
  const chosen = nodes[selected] ?? nodes[0]!;
  return <section className="classic-section" aria-labelledby="classic-tree-heading">
    <h2 id="classic-tree-heading">3. A decision tree: questions, one after another</h2>
    <p>A <GlossaryTerm term="Decision tree">decision tree</GlossaryTerm> asks a yes-or-no question about one column, sends each row left (yes) or right (no), and asks again on each side. At every box it tried every column and every cut between two values seen in training, and kept the cut that lowered the training log loss most. A <GlossaryTerm term="Leaf (decision tree)">leaf</GlossaryTerm> answers with the share of its training rows that were yes, after adding one imagined yes and one imagined no: (yes rows + 1) ÷ (rows + 2).</p>
    <Explained id="classic.tree.depth">{control => <label className="classic-round">Tree depth<select {...control} value={depth} onChange={e => setDepth(Number(e.target.value))}>
      {data.trees.map(t => <option key={t.depth} value={t.depth}>{t.depth}</option>)}
    </select></label>}</Explained>
    <TreeDrawing nodes={nodes} path={path} selected={selected} kind="share" label={`Decision tree of depth ${depth}`} />
    <p className="classic-caption">Each box: its question (or, for a leaf, its answer), how many training rows reached it, and the share whose next token started a word, also drawn as the bar. “= 0 (no)?” asks whether a yes-or-no column is no. The outlined path is held-back position {row.position}. {nodes.length} boxes; held-back log loss {figure(fitted.held.log_loss)}, {percent(fitted.held.accuracy)} right; training log loss {figure(fitted.train_log_loss)}.</p>
    <div className="classic-pair">
      <div>
        <h3>Walk the tree</h3>
        <p className="classic-caption">Use the arrow keys: up and down move box by box, left goes to the parent, right to the yes side.</p>
        <TreeOutline nodes={nodes} selected={selected} onSelect={setSelected} path={path} kind="share" label={`Decision tree of depth ${depth}, as an outline`} />
      </div>
      <div className="classic-detail" aria-live="polite">
        <h3>Selected box</h3>
        <p>{chosen.feature !== null ? <>Asks “{question(chosen)}”. Splitting here lowered the training log loss of its {formatCount(chosen.rows)} rows by {figure(chosen.gain)} nats in total.</> : <>A leaf: {formatCount(chosen.positives)} of its {formatCount(chosen.rows)} training rows were yes, so it answers ({chosen.positives} + 1) ÷ ({chosen.rows} + 2) = {percent(chosen.value)}.</>}</p>
        <h3>Worked example: position {row.position}</h3>
        <ol>{path.slice(0, -1).map(i => { const n = nodes[i]!; const yes = row.features[n.feature!]! <= n.threshold!;
          return <li key={i}>{question(n)} This row’s value is {row.features[n.feature!]}: {yes ? "yes, go left" : "no, go right"}.</li>; })}
          <li>Leaf: ({leaf.positives} + 1) ÷ ({leaf.rows} + 2) = {percent(leaf.value)} chance of a word start. The answer was {yesNo(row.target)}: log loss {figure(loss(leaf.value, row.target))} nats.</li></ol>
      </div>
    </div>
    <ExplainPanel topic="classic_tree" />
  </section>;
}

function BoostingSection({ data, row, limitsRate }: { data: FitResult; row: HeldRow; limitsRate: number }) {
  const b = data.boosting;
  const [round, setRound] = useState(1);
  const shown = Math.min(Math.max(1, round), b.rounds);
  const scoreAfter = (r: number) => b.trees.slice(0, r).reduce((s, nodes) => s + b.learning_rate * nodes[treePath(nodes, row.features).at(-1)!]!.value, b.base_score);
  const nodes = b.trees[shown - 1]!;
  const path = treePath(nodes, row.features);
  const leaf = nodes[path.at(-1)!]!;
  const before = scoreAfter(shown - 1), after = scoreAfter(shown);
  const best = b.held_losses.indexOf(Math.min(...b.held_losses));
  return <section className="classic-section" aria-labelledby="classic-boosting-heading">
    <h2 id="classic-boosting-heading">4. Gradient boosting: many small trees, each fixing what is still wrong</h2>
    <p><GlossaryTerm term="Gradient boosting">Gradient boosting</GlossaryTerm> builds each row’s score from many small trees. Every row starts at the same score: the log-odds of the training share of yes, ln({figure(data.baseline.share)} ÷ {figure(1 - data.baseline.share)}) = {figure(b.base_score)}. Each round turns scores into chances, works out how far each row’s chance is from its answer (answer − chance), grows a tree of depth {b.depth} that groups rows with similar misses, and adds {b.learning_rate} × the tree’s leaf number to every row’s score. A leaf’s number is Σ(answer − chance) ÷ Σ chance × (1 − chance) over its rows.</p>
    <LineChart series={[
      { name: "Training rows", points: b.train_losses.map((y, x) => ({ x, y })) },
      { name: "Held-back rows", points: b.held_losses.map((y, x) => ({ x, y })), colour: 2 },
    ]} xLabel="Trees added" yLabel="Log loss (nats per row)" height={220} formatY={v => figure(v, 3)} selectedX={shown} />
    <p className="classic-caption">Round 0 is the starting score alone. The held-back loss was lowest after {best} {best === 1 ? "tree" : "trees"} ({figure(b.held_losses[best]!)}). Training loss can keep falling while held-back loss stops or rises: the later trees fit details of the training text that do not carry over.</p>
    <Explained id="classic.boosting.round">{control => <label className="classic-round">Round shown<input {...control} type="number" min={1} max={b.rounds} step={1} value={round} onChange={e => setRound(Number(e.target.value))} /></label>}</Explained>
    <TreeDrawing nodes={nodes} path={path} kind="value" label={`Boosting tree ${shown}`} />
    <p>Tree {shown} moved held-back position {row.position}: its score was {figure(before)} before this tree; it landed in a leaf with number {figure(leaf.value)}, so the score became {figure(before)} + {b.learning_rate} × {figure(leaf.value)} = <strong>{figure(after)}</strong>, a chance of {percent(sigmoid(after))} (was {percent(sigmoid(before))}). The answer was {yesNo(row.target)}.</p>
    <p>After all {b.rounds} trees: held-back log loss {figure(b.held.log_loss)} nats per row, {percent(b.held.accuracy)} right. Each tree’s answer is shrunk to {limitsRate} of its size before it is added (the learning rate), the default of scikit-learn’s gradient boosting.</p>
    <Confusion held={b.held} caption="Gradient boosting on the held-back rows" />
    <ExplainPanel topic="classic_boosting" />
  </section>;
}

function CompareSection({ data, row, depth }: { data: FitResult; row: HeldRow; depth: number }) {
  const index = data.held_rows.indexOf(row);
  const tree = data.trees.find(t => t.depth === depth) ?? data.trees[0]!;
  const treeYes = tree.nodes[treePath(tree.nodes, row.features).at(-1)!]!.value;
  const entries: { name: string; short: string; held: Held; seconds: number | null; stored: number; yes: number; note: string }[] = [
    { name: "Training share only", short: "Share only", held: data.baseline, seconds: null, stored: 1, yes: data.baseline.share, note: "the floor: every row gets the training share" },
    { name: "Logistic regression", short: "Logistic", held: data.logistic.held, seconds: data.logistic.fit_seconds, stored: data.logistic.stored_numbers, yes: sigmoid(data.logistic.held_scores[index]!), note: "five columns" },
    { name: `Decision tree, depth ${tree.depth}`, short: `Tree, depth ${tree.depth}`, held: tree.held, seconds: tree.fit_seconds, stored: tree.stored_numbers, yes: treeYes, note: "five columns" },
    { name: `Gradient boosting, ${data.boosting.rounds} trees`, short: "Boosting", held: data.boosting.held, seconds: data.boosting.fit_seconds, stored: data.boosting.stored_numbers, yes: sigmoid(data.boosting.held_scores[index]!), note: "five columns" },
    { name: `N-gram (${data.compare.ngram.order === 2 ? "bigram" : "trigram"})`, short: data.compare.ngram.order === 2 ? "Bigram" : "Trigram", held: data.compare.ngram.held, seconds: data.compare.ngram.fit_seconds, stored: data.compare.ngram.stored_numbers, yes: data.compare.ngram.held_yes[index]!, note: `the last ${data.compare.ngram.history} token${data.compare.ngram.history > 1 ? "s" : ""}, every token by ID` },
  ];
  const gpt = data.compare.gpt;
  if (gpt) entries.push({ name: `GPT, step ${gpt.step}`, short: `GPT ${gpt.step}`, held: gpt.held, seconds: null, stored: gpt.stored_numbers, yes: gpt.held_yes[index]!, note: `up to ${gpt.history} tokens, every token by ID` });
  return <section className="classic-section" aria-labelledby="classic-compare-heading">
    <h2 id="classic-compare-heading">5. Every model on the same {data.table.held_rows} held-back rows</h2>
    <p>Each model gives each held-back position a chance that the next token starts a word. The count model and the GPT predict a whole next token; their chance of a word start is the sum of the chances they give every vocabulary entry that starts a word. All are scored with the same log loss on the same answers, so these numbers can be compared with each other. They cannot be compared with the GPT’s training loss, which is over every possible next token, not two answers.</p>
    <BarList label="Held-back log loss by model (lower is better)" items={entries.map(e => ({ key: e.name, label: e.short, value: e.held.log_loss }))} format={v => figure(v, 4) + " nats"} />
    <TableScroll label="Comparison of every model"><table className="data-table">
      <caption>Comparison of every model</caption>
      <thead><tr><th scope="col">Model</th><th scope="col">Sees</th><th scope="col" className="data-table__num">Log loss (nats per row)</th><th scope="col" className="data-table__num">Right</th><th scope="col" className="data-table__num">Fit time</th><th scope="col" className="data-table__num">Stored numbers</th><th scope="col" className="data-table__num">Chance for position {row.position}</th></tr></thead>
      <tbody>{entries.map(e => <tr key={e.name}><th scope="row">{e.name}</th><td>{e.note}</td>
        <td className="data-table__num">{figure(e.held.log_loss)}</td><td className="data-table__num">{percent(e.held.accuracy)}</td>
        <td className="data-table__num">{e.seconds === null ? (e.name.startsWith("GPT") ? <Link to={`/runs/${gpt!.run_id}`}>see its run</Link> : "none") : duration(e.seconds)}</td>
        <td className="data-table__num">{formatCount(e.stored)}</td><td className="data-table__num">{percent(e.yes)}</td></tr>)}</tbody>
    </table></TableScroll>
    <p>Fit times were measured on this computer by this fit; boosting’s includes measuring the held-back loss after every round, and the count model’s is its recorded counting time. Stored numbers are what each model keeps to make a prediction: weights, means and spreads; a tree’s questions and leaf answers; the count model’s row totals and counts; the GPT’s parameters. The answer for position {row.position} was {yesNo(row.target)}. {data.table.held_rows} rows is a small test: one row more or less right moves accuracy by {percent(1 / data.table.held_rows)}.</p>
    {!gpt && <p>No GPT was compared this time. Choose one trained on the same token IDs above and fit again.</p>}
    <ExplainPanel topic="classic_compare" />
  </section>;
}

/** Everything one fit measured, with one held-back row followed through every model. */
export function Results({ data, learningRate }: { data: FitResult; learningRate: number }) {
  const [rowIndex, setRowIndex] = useState(() => Math.max(0, data.held_rows.findIndex(r => r.target === 1)));
  const [depth, setDepth] = useState(3);
  const row = data.held_rows[rowIndex] ?? data.held_rows[0]!;
  return <div className="classic-results">
    <TableSection data={data} />
    <div className="classic-row-bar">
      <RowPicker rows={data.held_rows} value={rowIndex} onChange={setRowIndex} />
    </div>
    <LogisticSection data={data} row={row} />
    <TreeSection data={data} row={row} depth={depth} setDepth={setDepth} />
    <BoostingSection data={data} row={row} limitsRate={learningRate} />
    <CompareSection data={data} row={row} depth={depth} />
  </div>;
}

