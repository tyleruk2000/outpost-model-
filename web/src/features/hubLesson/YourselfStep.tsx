/**
 * Step 4, Run it yourself (`/hub-model/yourself`): the same picture and phrases run from
 * Terminal, without the lab. The commands are `examples/hub_models/reproduce.json`'s, which
 * the examples suite runs as written and the measurement record says printed the lab's own
 * table; the page fills only their two placeholders, `{model}` and `{image}`, with this
 * computer's folders from the status (`paths`). Those paths are shown to the person here and
 * go in no address, event or log.
 *
 * The script (`clipseg_segment.py`) and the lab's model process call the same function,
 * `segment`, so they cannot drift. Opening the step reads only `GET /api/hub-lesson`.
 */
import { type ReactNode, useId, useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LearningFlow } from "../../components/LearningFlow";
import reproduce from "../../../../examples/hub_models/reproduce.json";
import expectedTable from "./fixtures/expected-table.txt?raw";
import { stepPath } from "./HubSteps";
import { MEASURED, MEASUREMENT_FILE, REPRODUCED } from "./measured";
import { CLIPSEG, type HubLessonStatus } from "./types";

/** Characters a double-quoted shell word does not keep as they are (`!` is history in an interactive shell). */
const UNQUOTABLE = /["$`\\!\n]/;

const toStep = (id: "card" | "run", text: string) => <Link to={stepPath(id)} state={{ focusStep: true }}>{text}</Link>;

type Copied = "idle" | "copied" | "failed";

/** One command: what it is, the exact text, a Copy button that says what happened, and what each part means. */
function Command({ number, heading, command, note, children }: {
  number: number;
  heading: string;
  /** The text to show and copy; null when it cannot be written safely for this computer. */
  command: string;
  note?: ReactNode;
  children: ReactNode;
}) {
  const title = useId();
  const word = useId();
  const [copied, setCopied] = useState<Copied>("idle");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied("copied");
    } catch {
      setCopied("failed");
    }
  };
  return <section className="hub-command" aria-labelledby={title}>
    <div className="hub-command__header">
      <h4 id={title}>Command {number}: {heading}</h4>
      <Explained action="hubLesson.yourself.copy">
        {(control) => <button type="button" className="button button--small" {...control} aria-labelledby={`${word} ${title}`}
          onClick={() => void copy()}><span id={word}>Copy</span></button>}
      </Explained>
    </div>
    <pre className="hub-command__text"><code>{command}</code></pre>
    <p className="hub-command__copied" role="status">
      {copied === "copied" ? "Copied" : copied === "failed" ? "The browser could not copy it. Select the command and copy it by hand." : ""}
    </p>
    {note}
    {children}
  </section>;
}

/** What works on this computer, said first where it differs from the owner's Mac. */
function Platform({ status }: { status: HubLessonStatus }) {
  const id = useId();
  if (status.downloads_off) {
    return <div className="hub-off" role="note" aria-labelledby={id}>
      <p><strong id={id}>On this computer</strong></p>
      <p>
        These commands cannot run inside the lab’s Docker container: it has no <code>uv</code>, and its downloads are off, so it
        has no CLIPSeg files. They run on a Mac with Apple silicon, or a Linux computer on x86_64 or aarch64, that has uv and a copy
        of the lab’s folder: start the lab there, download CLIPSeg in step 1, and this step fills in that computer’s folders. Here the
        commands keep the file’s placeholders, <code>{"{model}"}</code> and <code>{"{image}"}</code>. Steps 1, 2 and 5 work in the
        container.
      </p>
    </div>;
  }
  if (!status.sandbox) {
    return <div className="hub-off" role="note" aria-labelledby={id}>
      <p><strong id={id}>On this computer</strong></p>
      <p>
        Step 3 cannot run CLIPSeg here: this computer has no <code>sandbox-exec</code>, which keeps the lab’s model process offline.
        These commands can, without the lab: the lesson’s environment is locked for Linux on x86_64 and aarch64 as well as for Macs
        with Apple silicon. They were measured only on the owner’s Mac.
      </p>
    </div>;
  }
  return null;
}

/** The folders the commands need, and whether step 1 has put the files there yet. */
function Needs({ status, fill }: { status: HubLessonStatus; fill: boolean }) {
  const id = useId();
  const files = status.models[CLIPSEG]?.files.length ?? 8;
  return <section className="hub-panel" aria-labelledby={id}>
    <h3 id={id}>What the commands need</h3>
    <ul className="hub-needs">
      <li>
        <GlossaryTerm term="uv" />, the program the lab itself uses to install Python and its packages. The lab’s{" "}
        <code>README.md</code> says how to install it; if this lab was started with <code>scripts/start.sh</code>, it is installed.
      </li>
      <li>
        {fill ? <>The lab’s folder: <code className="hub-address">{status.paths.lab_folder}</code>.</> : "A copy of the lab’s folder."}
      </li>
      <li>
        CLIPSeg’s {files} files{fill && <>, in <code className="hub-address">{status.paths.model_folder}</code></>}.{" "}
        {status.model_files === "ready" ? "They are downloaded and checked."
          : <>CLIPSeg is not downloaded yet: {toStep("card", "step 1, Read the card")} downloads them{fill ? " into this folder" : ""}.</>}
      </li>
      <li>
        A picture: the example picture{fill && <>, <code className="hub-address">{status.paths.example_picture}</code></>}.{" "}
        {status.picture === "ready" ? "It is fetched and checked."
          : <>The example picture is not fetched yet: {toStep("card", "step 1")} fetches it. Any PNG or JPEG of your own works too.</>}
      </li>
    </ul>
  </section>;
}

export function YourselfStep({ status }: { status: HubLessonStatus }) {
  const outputId = useId();
  const nextId = useId();
  // In the container the folders are the container's own, of no use outside it.
  const fill = !status.downloads_off;
  const paths = { model: status.paths.model_folder, image: status.paths.example_picture };
  const unquotable = (path: string) => fill && UNQUOTABLE.test(path);
  const fillCommand = (command: string) => {
    let text = command;
    for (const [name, path] of Object.entries(paths)) {
      if (fill && !UNQUOTABLE.test(path)) text = text.replace(`{${name}}`, path);
    }
    return text;
  };
  const [cdTool, sync, run] = reproduce.commands.map(fillCommand) as [string, string, string];
  const bad = Object.entries(paths).filter(([, path]) => unquotable(path)).map(([name]) => name);
  const labFolder = fill && !UNQUOTABLE.test(status.paths.lab_folder) ? status.paths.lab_folder : null;

  return <div className="hub-yourself">
    <p className="hub-prose">
      Run CLIPSeg on the same picture and phrases from <GlossaryTerm term="Terminal" />, without the lab. The script,{" "}
      <code>examples/hub_models/clipseg_segment.py</code>, calls the same function as the lab’s model process, <code>segment</code>,
      and prints the numbers step 3’s table shows.
    </p>
    <Platform status={status} />
    <LearningFlow label="From Terminal to the table" steps={[
      { label: "Install once", detail: "uv makes the lesson’s locked environment; the only command that connects out.", why: "" },
      { label: "Run the script", detail: "On the folder of CLIPSeg’s files, a picture and the phrases, offline.", why: "" },
      { label: "Compare", detail: "Its table beside step 3’s, number for number.", why: "" },
    ]} />
    <Needs status={status} fill={fill} />
    <section className="hub-panel" aria-label="The commands">
      <h3>The commands</h3>
      <p>
        Terminal is the program for typing commands: on a Mac it is in Applications, then Utilities; on Linux, any terminal
        window. Paste one command, press Return, and wait for the prompt to come back before the next. Each has a Copy button.
      </p>
      <Command number={1} heading="Go to the lab’s folder"
        command={labFolder ? `cd "${labFolder}"` : "cd <the lab’s folder>"}>
        <p>
          <code>cd</code> (change directory) moves Terminal into a folder. The commands from the lesson’s file start from the lab’s
          folder, the one holding <code>server</code>, <code>web</code> and <code>examples</code>. The double quotes keep a path with
          spaces in one piece.
        </p>
      </Command>
      <Command number={2} heading="Go to the lesson’s folder" command={cdTool}>
        <p>The folder holding the lesson’s script, its <code>pyproject.toml</code> and its <code>uv.lock</code>.</p>
      </Command>
      <Command number={3} heading="Install the locked packages, once" command={sync}>
        <ul className="hub-parts">
          <li><code>uv sync</code> makes this folder’s environment, <code>.venv</code>, hold exactly the packages its{" "}
            <code>uv.lock</code> names: torch 2.15.0, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, numpy 2.5.5 and pillow
            13.0.0, each with its checksum.</li>
          <li><code>--locked</code> stops with an error, rather than changing <code>uv.lock</code>, if it does not match{" "}
            <code>pyproject.toml</code>.</li>
          <li><code>--python 3.13</code> uses Python 3.13; uv can download it if this computer does not have it.</li>
        </ul>
        <p>
          This is the only command that connects out. The first time, uv downloads the packages from the Python Package Index,
          pypi.org, and on Linux PyTorch from the PyTorch index, download.pytorch.org; PyTorch is the largest. Afterwards it uses uv’s
          own cache. Run again, it checks the environment and changes nothing. It works on Macs with Apple silicon and on Linux on
          x86_64 or aarch64, the computers the lock was made for.
        </p>
      </Command>
      <Command number={4} heading="Run CLIPSeg on the picture and phrases" command={run}
        note={bad.length > 0 ? <p className="hub-refusal" role="note">
          The {bad.map((name) => name === "model" ? "model folder’s path" : "picture’s path").join(" and the ")} has a character the
          command’s double quotes do not protect, so it is left as its placeholder: type the path yourself, inside single quotes.
        </p> : null}>
        <ul className="hub-parts">
          <li><code>uv run --locked --offline</code> runs what follows inside the environment command 3 made. <code>--offline</code>{" "}
            means uv makes no network request; the script loads only from the folders you give it
            (<code>local_files_only=True</code>), so this command connects to nothing.</li>
          <li><code>python clipseg_segment.py</code> runs the lesson’s script, in this folder.</li>
          <li><code>--model "…"</code> is the folder holding CLIPSeg’s files, the one step 1 downloaded.</li>
          <li><code>--image "…"</code> is the picture, here the example picture step 1 fetched.</li>
          <li><code>--phrase "a cat"</code>, once for each phrase: the library example’s three. Give 1 to 4.</li>
          <li><code>--threshold 0.5</code> is the score a square needs to count as in a phrase’s{" "}
            <GlossaryTerm term="Segmentation mask">mask</GlossaryTerm>, as step 3’s threshold starts.</li>
        </ul>
      </Command>
    </section>
    <section className="hub-panel" aria-labelledby={outputId}>
      <h3 id={outputId}>What it prints</h3>
      <p>
        A line naming the picture’s size, the grid and the threshold, then one row a phrase: the highest score, its square (row,
        column of the 352 × 352 grid) and the pixel it covers, the mean score, the squares at or above the threshold and their share,
        the box around them in the picture’s pixels, and the lowest and highest logit. For the example picture:
      </p>
      <pre className="hub-command__text hub-command__text--output"><code>{expectedTable}</code></pre>
      {REPRODUCED && <p>
        {MEASURED}, these commands printed the same table as the lab’s run, value for value
        (<code>{MEASUREMENT_FILE}</code>). The table above is the script’s own <code>table</code> function on that run’s scores.
      </p>}
      <p>
        To compare, open {toStep("run", "step 3, Run it here")} with the same picture and phrases and the threshold at 0.50: each row of
        its table has these numbers. The script rounds scores to 4 places, the share to 2 and the logits to 3.
      </p>
    </section>
    <section className="hub-panel" aria-labelledby={nextId}>
      <h3 id={nextId}>What to try next</h3>
      <ul className="hub-needs">
        <li>Your own picture: in command 4, put its path after <code>--image</code>, inside quotes. On a Mac, dragging the file onto
          the Terminal window types its path. Change the phrases after <code>--phrase</code> to what is in it.</li>
        <li>Another threshold: <code>--threshold 0.3</code>, then step 3’s threshold at 0.30, to see the counts and boxes change
          together.</li>
        <li>Load straight from the Hub at the pinned revision, as the library’s example does without one:{" "}
          <code className="hub-address">CLIPSegForImageSegmentation.from_pretrained("{CLIPSEG}", revision="{status.models[CLIPSEG]?.revision ?? ""}")</code>.
          That line connects to huggingface.co the first time and keeps the files in the library’s cache; the revision fixes the
          files to the ones the lab checked.</li>
      </ul>
    </section>
  </div>;
}
