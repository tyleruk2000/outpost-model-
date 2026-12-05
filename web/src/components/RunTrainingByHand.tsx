import { useId, useState } from "react";
import { Link } from "react-router";
import { guideHref } from "../features/guides/guideSlugs";
import { Explained } from "./ControlHelp";
import { LearningFlow, type FlowStep } from "./LearningFlow";
import { SourceListing } from "./SourceCode";
import "./RunTrainingByHand.css";

const stageNotes = {
  data: "The server saves training and validation text. It uses the training portion to adjust the model and the held-back portion to check its predictions.",
  tokens: "The lesson fits temporary byte-pair rules on a small editable example. It then fits a saved Character tokeniser on the prepared dataset, so training can look up the same ID for each character.",
  training: "The server updates Tiny GPT weights using pieces from the saved tokeniser, then records checkpoints so you can inspect the model at saved steps.",
  comparison: "The lesson reads two saved steps from one run with the same input so you can check what changed. To compare two separately trained runs with one setting changed, use the paired exercise in the training requests guide.",
  export: "The lesson saves the results in a JSON record for inspection. Use a dataset ZIP to keep a copy of the text and its sources, or a model export to use saved weights elsewhere.",
};

const steps = [
  { visual: "layers", label: "Terminal 1: server", detail: "The lab server extracts the text and trains the model, saving the results in the practice folder.", why: "" },
  { visual: "text", label: "Terminal 2: lesson client", detail: "The Python script asks the running server to do the work through its ordinary API.", why: "" },
  { visual: "inspect", label: "Browser: inspect saved results", detail: "Open the practice lab and match the printed IDs to its saved records.", why: "" },
] satisfies readonly FlowStep[];

// Match the guide's first three shell blocks. The test compares display and clipboard bytes.
const install = `(cd server && uv sync --locked)
pnpm --dir web install --frozen-lockfile
pnpm --dir web build`;
const start = `if practice="$(mktemp -d "\${TMPDIR:-/tmp}/modellab-practice.XXXXXX")" && [ -n "$practice" ] &&
   practice="$(CDPATH= cd -P -- "$practice" > /dev/null && pwd -P)" && [ -n "$practice" ]; then
  printf 'Practice folder: %s\\n' "$practice" &&
    MODELLAB_DATA="$practice" PORT=18321 MODELLAB_THREADS=1 MODELLAB_NETWORK=0 MODELLAB_BIND=127.0.0.1 uv run --project server --offline --no-sync python -m modellab
else
  printf '%s\\n' 'Could not prepare a practice folder. The lab has not started.' >&2
  false
fi`;
const run = `printf 'Paste the practice folder from Terminal 1, then press Return: '
IFS= read -r practice
python3 examples/lab_lifecycle.py --port 18321 --data-dir "$practice" --evidence "$practice/lesson.json"`;

const guide = "docs/run-a-training-lesson.md";

function CommandBlock({ heading, terminal, command, copyLabel }: {
  heading: string;
  terminal: "Terminal 1" | "Terminal 2";
  command: string;
  copyLabel: string;
}) {
  const title = useId();
  const [message, setMessage] = useState("");

  async function copy() {
    try {
      await navigator.clipboard.writeText(command);
      setMessage("Copied");
    } catch {
      setMessage("Clipboard unavailable. Select the commands and copy them manually.");
    }
  }

  return <section className="run-by-hand__command" aria-labelledby={title}>
    <div className="run-by-hand__command-header">
      <div>
        <strong id={title}>{heading}</strong>
        <p>{terminal} · Model lab checkout</p>
      </div>
      <Explained action="components.run_by_hand.copy">
        {control => <button className="button button--small" type="button" {...control} onClick={() => void copy()}>{copyLabel}</button>}
      </Explained>
    </div>
    <SourceListing source={command} language="sh" label={`${heading} shell commands`} />
    <p className="run-by-hand__copy-status" role="status">{message}</p>
  </section>;
}

export function RunTrainingByHand({ stage }: { stage: keyof typeof stageNotes }) {
  const [open, setOpen] = useState(false);
  return <details className="source-disclosure run-by-hand" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Practise this workflow in Terminal</summary>
    {open && <div className="run-by-hand__body">
      <p>These commands start a separate practice lab on the lab computer. They create their own dataset, tokeniser and model from the built-in sample.</p>
      <p>{stageNotes[stage]}</p>
      <LearningFlow label="Where the work happens" steps={steps} />
      <p>In both Terminal windows, start in your Model lab checkout, the folder containing <code>server</code>, <code>web</code> and <code>examples</code>.</p>
      <details className="source-disclosure run-by-hand__setup">
        <summary>First-time setup in Terminal 1</summary>
        <p>The install commands can download the required packages. The build prepares the app for the browser.</p>
        <CommandBlock heading="Install and build" terminal="Terminal 1" command={install} copyLabel="Copy setup commands" />
      </details>
      <CommandBlock heading="Start the practice lab" terminal="Terminal 1" command={start} copyLabel="Copy server commands" />
      <p>Once the practice lab starts, leave Terminal 1 running. In Terminal 2, paste the exact path printed by Terminal 1 when the script asks for it, then press Return. Each window has its own shell variables.</p>
      <CommandBlock heading="Run the lesson script" terminal="Terminal 2" command={run} copyLabel="Copy lesson commands" />
      <p>The script prints the dataset, tokeniser and run IDs and saves <code>lesson.json</code> in the practice folder. On the same computer, open <code>http://127.0.0.1:18321</code> in your browser to inspect those results.</p>
      <ul className="run-by-hand__links">
        <li><Link to={guideHref(guide)}>Read the complete Terminal guide</Link></li>
        <li><Link to={guideHref(guide, "3-read-the-evidence-and-find-it-in-the-browser")}>Find the saved results in the browser</Link></li>
        <li><Link to={guideHref(guide, "4-failure-repetition-and-stopping")}>Handle a failure or repeat the lesson</Link></li>
        <li><Link to="/guides/source/examples/lab_lifecycle.py">Read examples/lab_lifecycle.py</Link></li>
        {stage === "export" && <li><Link to={guideHref("docs/export-a-dataset-by-hand.md")}>Export the practice dataset from Terminal</Link></li>}
      </ul>
      {(stage === "training" || stage === "comparison") && <p>
        <Link to={guideHref("docs/manual-training-requests.md")}>Send training requests yourself</Link> to estimate a run, start one with your chosen settings or start a pair. These extra runs start when you execute the guide’s commands.
      </p>}
    </div>}
  </details>;
}
