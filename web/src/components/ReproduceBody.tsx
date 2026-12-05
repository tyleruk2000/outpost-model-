/**
 * The inside of "Reproduce this in Python" (`ReproduceThis`): the program for the
 * panel's state, how to run it, a copy button and what it prints. Loaded on first use.
 */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";
import type { Snippet, SnippetName, SnippetRequest } from "../api/types";
import { SourceListing, sourceLineCount } from "./SourceCode";
import { ExplainPanel } from "./ExplainPanel";
import { Explained } from "./ControlHelp";
import { LearningFlow } from "./LearningFlow";
import { Empty, ErrorState, Loading } from "./StateViews";
import "./CodeExcerpt.css";

/** Keep requests for different panel inputs separate. */
function snippetQuery(name: SnippetName, request: SnippetRequest) {
  return {
    queryKey: ["snippets", name, request] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.post<Snippet>(`/api/snippets/${encodeURIComponent(name)}`, request, { signal }),
  };
}

type Copied = "idle" | "copied" | "failed";

export default function ReproduceBody({ name, request, emptyReason }: { name: SnippetName; request: SnippetRequest | null; emptyReason?: string }) {
  const query = useQuery({ ...snippetQuery(name, request ?? { run_id: "" }), enabled: request !== null });

  if (request === null) return <Empty title="Nothing to reproduce yet" hint={emptyReason} />;
  if (query.isPending) return <Loading label="Writing the snippet" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;

  return <Program key={query.data.code} name={name} snippet={query.data} />;
}

function Program({ name, snippet }: { name: SnippetName; snippet: Snippet }) {
  const [copied, setCopied] = useState<Copied>("idle");
  const filename = `${name}.py`;
  const prepare = 'modellab_practice="$(mktemp -d "${TMPDIR:-/tmp}/modellab-reproduce.XXXXXX")" &&\n'
    + `  printf '%s\\n' "$modellab_practice/${filename}"`;
  const run = `uv run --offline --no-sync python "$modellab_practice/${filename}"`;
  const count = sourceLineCount(snippet.code);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(snippet.code);
      setCopied("copied");
    } catch {
      setCopied("failed");
    }
  };
  return (
    <div className="reproduce__content">
      <h3 className="reproduce__title">Run this yourself</h3>
      <LearningFlow label="From setup to output" steps={[
        { label: "Terminal setup", detail: "Prepare Python and make a practice folder.", why: "", visual: "record" },
        { label: "Plain-text editor", detail: "Save the complete Python program.", why: "", visual: "text" },
        { label: "Terminal run", detail: "Run the file and read its output.", why: "", visual: "record" },
      ]} />
      <div className="reproduce__instructions">
        <h4>In Terminal</h4>
        <p>
          Use a Terminal on the machine that holds the selected run’s data. Start at the root of the matching Model lab checkout and enter <code>cd ./server</code>.
        </p>
        <p>
          If you know the absolute path to the checkout, enter <code>IFS= read -r modellab_checkout</code> and press Enter. Type or paste that path on the next line without surrounding quotes and press Enter. Then enter <code>cd "$modellab_checkout/server"</code>.
        </p>
        <p>
          The first time you use this checkout, run <code>uv sync --locked</code> from its <code>server</code> folder. This setup can download Python 3.13 or later and the lab’s packages, including PyTorch.
        </p>
        <p>Enter these lines to make a temporary practice folder and print the path for the Python file. Keep this Terminal open.</p>
        <pre className="reproduce__terminal" aria-label="Terminal commands to make a practice folder"><code>{prepare}</code></pre>
      </div>
      <div className="reproduce__instructions">
        <h4>In your editor</h4>
        <p>Copy the complete Python program below, paste it into a plain-text editor, and save it as <code>{filename}</code> at the exact path printed in Terminal.</p>
      </div>
      <section className="code-excerpt" aria-label="The program">
        <header className="code-excerpt__header reproduce__header">
          <span className="code-excerpt__file">{filename}</span>
          <span className="code-excerpt__line-ref">{count} {count === 1 ? "line" : "lines"}</span>
          <Explained action="components.reproduce.copy">
            {control => <button type="button" className="button button--small reproduce__copy" {...control} onClick={() => void copy()}>
              Copy Python
            </button>}
          </Explained>
          <span className="reproduce__copied" role="status" aria-live="polite">
            {copied === "copied" ? "Copied" : copied === "failed" ? "Select the code and copy it manually. The browser could not copy it." : ""}
          </span>
        </header>
        <SourceListing source={snippet.code} language="python" />
      </section>
      <div className="reproduce__instructions">
        <h4>Back in the same Terminal</h4>
        <p>Stay in the <code>server</code> folder and run the saved file in a new Python process.</p>
        <pre className="reproduce__terminal" aria-label="Terminal command to run the Python file"><code>{run}</code></pre>
        <p><strong>What it prints.</strong> {snippet.expects} Compare the Terminal output with the current selection in the lab.</p>
        {name === "one_step" && <p>One step updates a copy of the model in memory for practice.</p>}
      </div>
      <div className="reproduce__instructions">
        <h4>Files and recovery</h4>
        <p>
          This file imports the installed lab package and opens the absolute data folder named in the program. It does not need the lab server to be running. Calculations that load a model need its run, a compatible saved step and a matching tokeniser. Those files may only be accessible on the machine running the lab.
        </p>
        {(name === "loss_curve" || name === "one_step") && <p>
          {name === "loss_curve" ? "Loss needs the saved training and validation split files." : "One step needs the saved training split file."}{" "}
          The program can reuse matching token IDs from the encoded cache or rebuild the token files in the run’s configured token storage location.
        </p>}
        <p>
          A snapshot saves model weights. A full checkpoint also saves the optimiser state needed to resume a training update. If a saved step is missing or inaccessible, re-open the run in the lab, select an available compatible step and copy its program.
        </p>
        {name === "one_step"
          ? <p>For an archived run, restore the run in the lab before using One step, even if the archive is connected.</p>
          : <p>Reconnect the archive in the lab to read archived steps with supported inspection programs.</p>}
        <p>If Python cannot import the lab or one of its dependencies, complete <code>uv sync --locked</code> in the <code>server</code> folder and try again. When you finish, you can move the temporary practice folder to the Trash.</p>
      </div>
      <ExplainPanel topic="reproduce" />
    </div>
  );
}
