/**
 * What to do when the lab refuses to generate through Ollama: the exact steps, at the
 * point of refusal, so the Agents lab, the Thinking lesson and the knowledge-base lab are
 * never a dead end.
 *
 * Why the lab insists: Ollama can also run "cloud" models on Ollama's own servers. The
 * lab only ever talks to the Ollama on this computer's loopback address, but it cannot
 * see from there whether that Ollama passes a prompt on. So every Ollama generation
 * (`server/modellab/agents/ollama_tools.py local_only`, `knowledge/ollama.py generate`,
 * `outpost_chat/replay.py`) is refused unless the person who starts the lab says, by
 * starting it with `MODELLAB_OLLAMA_LOCAL_ONLY=1`, that Ollama's cloud features are off.
 * The browser cannot set it. Ollama's steps are from its FAQ,
 * https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features (read 6 December 2026).
 */
import { useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { Link } from "react-router";
import { systemQuery } from "../api/queries";
import { guideHref } from "../content/guideSlugs";
import "./OllamaLocalOnly.css";

export const LOCAL_ONLY_GUIDE = guideHref("docs/knowledge-base-lab.md", "use-an-already-installed-local-ollama-model");

/** The one line a disabled run button shows beside it; the steps are in the notice. */
export const LOCAL_ONLY_BLOCKED =
  "Runs need Ollama’s cloud features off and the lab restarted with MODELLAB_OLLAMA_LOCAL_ONLY=1: the steps are under Connect.";

/** The start command for this lab, keeping a port other than the default. */
export function startCommand(port: string): string {
  const keepPort = port !== "" && port !== "8321" && port !== "5173";
  return `MODELLAB_OLLAMA_LOCAL_ONLY=1 ${keepPort ? `PORT=${port} ` : ""}scripts/start.sh`;
}

/**
 * `title` is the whole heading, its verb agreeing with its subject ("Runs need", "Pinning a
 * model needs"); `check` is the last step, naming only the buttons that screen has (lab-hkd).
 * The defaults are the Agents lab's, whose tabs have Connect to local Ollama and a run button.
 */
export function OllamaLocalOnly({
  title = "Runs need one setting first",
  check = "Reload this page and press Connect to local Ollama again: this box is gone and, once you choose a model, the run button can be pressed.",
}: { title?: string; check?: string }) {
  const system = useQuery(systemQuery);
  const port = typeof window === "undefined" ? "" : window.location.port;
  const container = system.data?.container === true;
  const titleId = useId();
  return (
    <section className="note local-only" aria-labelledby={titleId}>
      <h3 id={titleId} className="local-only__title">{title}</h3>
      <p>
        Ollama can also run models on Ollama’s own servers (its cloud features). The lab only talks to the Ollama on
        this computer, but it cannot see whether that Ollama passes a prompt on. So it sends nothing to generate until
        you, the person who starts the lab, say the cloud features are off, by starting the lab
        with <code>MODELLAB_OLLAMA_LOCAL_ONLY=1</code>. A page cannot set this. Reading the model list does not
        generate anything, so it works now.
      </p>
      {container ? (
        <p>
          This lab runs in a container, whose <code>compose.yaml</code> does not set this or reach an Ollama. The steps
          below are for a lab started on the computer with <code>scripts/start.sh</code>.
        </p>
      ) : null}
      <ol className="local-only__steps">
        <li>
          <strong>Turn Ollama’s cloud features off.</strong> Quit the Ollama app, then in a Terminal
          run <code>OLLAMA_NO_CLOUD=1 ollama serve</code> and leave it open. Or, to keep using the app,
          put <code>{"{ \"disable_ollama_cloud\": true }"}</code> in <code>~/.ollama/server.json</code> and restart the
          app. Ollama’s log then says <code>Ollama cloud disabled: true</code>.
        </li>
        <li>
          <strong>Restart the lab with the setting.</strong> In the Terminal where the lab runs, press Ctrl-C, then, in
          the lab’s folder, run <code>{startCommand(port)}</code>. Add any other setting you started it with before, such
          as <code>MODELLAB_DATA</code>.
        </li>
        <li>
          <strong>Check it worked.</strong> {check}
        </li>
      </ol>
      <p>
        <Link to={LOCAL_ONLY_GUIDE}>The full set-up, with the reasons</Link> ·{" "}
        <a href="https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features" target="_blank" rel="noreferrer">
          Ollama’s own instructions
        </a>{" "}(opens Ollama’s website)
      </p>
    </section>
  );
}
