/**
 * Step 2, Read the code (`/hub-model/code`). The owner's words, 29 November 2026, on
 * SAM 3's page: "I have no idea how to use that... bunch of python examples". So the step
 * first maps SAM 3's card to the one block worth reading, then explains the library's
 * example a line at a time: CLIPSeg's, which the lab runs, and SAM 3's beside it, marked
 * as not run. After CLIPSeg's example it says where the example stops, and the three
 * things the lab's run changes from it.
 *
 * Everything here is authored text over pinned excerpts and the lesson's status; opening
 * the step reads nothing but `GET /api/hub-lesson`.
 */
import { useId, useState } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { CLIPSEG_EXAMPLE, LAB_CHANGES } from "../../content/hubLesson/clipsegExample";
import { STEP_NAMES, type PinnedExample } from "../../content/hubLesson/displayLines";
import { SAM3_EXAMPLE } from "../../content/hubLesson/sam3Example";
import { CardMap } from "./CardMap";
import { modelSize } from "./format";
import { CodeText, LineExplainer, type MeasuredTensor, Prose } from "./LineExplainer";
import { classesNote } from "./measured";
import { SAM3, type HubLessonStatus } from "../../api/types/hubLesson";

/** The transformers version every lab environment pins (examples/hub_models/pyproject.toml). */
const LAB_TRANSFORMERS = "4.57.6";

const sourceUrl = (example: PinnedExample) =>
  `https://github.com/huggingface/transformers/blob/${example.tag}/${example.path}#L${example.firstLine}-L${example.lastLine}`;

const lineRange = ([first, last]: readonly [number, number]) => first === last ? `Line ${first}` : `Lines ${first} to ${last}`;

function Purpose() {
  return <p className="hub-prose">
    This step explains, a line at a time, the kind of example code a model’s page on
    the <GlossaryTerm term="Hugging Face Hub" /> shows, so you can read the next one yourself. First, a map of SAM 3’s
    card, to find the one block worth reading. Then CLIPSeg’s example, the model the lab runs, with SAM 3’s beside it.
    Both do the same four things: load a <GlossaryTerm term="Hugging Face processor">processor</GlossaryTerm> and the
    model, prepare the inputs, call the model and turn the output into something useful. CLIPSeg’s example stops before
    the last; the lab adds it.
  </p>;
}

function ExampleSource({ example }: { example: PinnedExample }) {
  const file = example.path;
  const lines = `lines ${example.firstLine} to ${example.lastLine}`;
  return <>
    <p className="hub-quiet">
      Shown as Python: {example.notRun ? "the" : "the docstring’s"} indentation and its <code>&gt;&gt;&gt;</code> and <code>...</code> prompts
      (the marks Python shows before each line typed into it) are left out, and a line with no prompt is what the example prints.
      The numbers are the lines of the library’s own file.
    </p>
    {example.notRun
      ? <p className="hub-quiet">From transformers {example.tag}, <a href={sourceUrl(example)} rel="noreferrer">{file}, {lines}</a>: the same text as
        the “Text-Only Prompts” block on SAM 3’s card, compared on 21 December 2026.</p>
      : <p className="hub-quiet">From transformers {example.tag}, <a href={sourceUrl(example)} rel="noreferrer">{file}, {lines}</a>: the example in
        the docstring of <code>CLIPSegForImageSegmentation.forward</code>. CLIPSeg’s card has no code of its own; it points to
        the library’s documentation, where this is. The lab runs this example with the three changes listed after it, not exactly as written.</p>}
  </>;
}

/** The fourth step, which CLIPSeg's example leaves out, and the lab's own line for it. */
function AfterTheExample() {
  const id = useId();
  return <section className="hub-after" aria-labelledby={id}>
    <h4 id={id}>{STEP_NAMES.use}, not in this example</h4>
    <p><Prose
      text="The library’s example stops at the logits: it never says which squares hold the phrase. The lab’s next line is the lab’s own, not the library’s:"
      terms={[["logits", "Logit"]]}
    /></p>
    <pre className="hub-after__code"><code>scores = torch.sigmoid(logits)</code></pre>
    <p><Prose
      text="A sigmoid turns each logit into a score between 0 and 1, and the squares whose score is at least a threshold you choose are the phrase’s mask. This is in `examples/hub_models/clipseg_segment.py`, the code the lab’s run and the Reproduce script share. SAM 3’s processor takes a step of the same kind for its masks, inside `post_process_instance_segmentation`: switch to SAM 3’s example to see it."
      terms={[["sigmoid", "Sigmoid"], ["threshold", "Mask threshold"], ["mask", "Segmentation mask"]]}
    /></p>
  </section>;
}

function LabChanges() {
  const id = useId();
  return <section className="hub-changes" aria-labelledby={id}>
    <h4 id={id}>What the lab’s run changes from the example</h4>
    <ol>
      {LAB_CHANGES.map((change) => <li key={change.title}>
        <strong>{lineRange(change.lines)}: {change.title}.</strong> <CodeText text={change.text} />
      </li>)}
    </ol>
    <p><Prose
      text={"Everything else is the example’s own call: the same processor call with `padding=True`, and the model called the same way inside `torch.inference_mode()`. Around those calls the lab’s code adds checks and timings: it checks the phrases and the picture before loading anything, counts each phrase’s tokens before loading the weights and refuses one over 77, runs the model on the CPU, written out as `model.to(\"cpu\").eval()`, and times each stage."}
      terms={[["tokens", "Token"], ["weights", "Parameter"], ["CPU", "CPU"]]}
    /></p>
    <p><CodeText text={classesNote()} /></p>
  </section>;
}

function NotRun({ status }: { status: HubLessonStatus }) {
  const id = useId();
  const sam3 = status.models[SAM3];
  return <div className="hub-not-run" role="note" aria-labelledby={id}>
    <p className="hub-not-run__title" id={id}>Not run in the lab</p>
    <ul>
      {sam3?.gated && <li>It is a <GlossaryTerm term="Gated model">gated model</GlossaryTerm>: Meta approves each person’s access
        by hand, and the lab handles no <GlossaryTerm term="Hub token" />.</li>}
      <li>It needs transformers {sam3?.minimum_transformers ?? "5.0.0"} or later; the lab’s environments use {LAB_TRANSFORMERS}.</li>
      {sam3 && <li>Its <GlossaryTerm term="Parameter">weights</GlossaryTerm> are {modelSize(sam3.total_bytes)}, and the lab has not
        measured how long it takes or how much memory it needs on a Mac.</li>}
    </ul>
    <p>Every line is explained from the library’s source, but shapes are not shown because the lab has not run it.</p>
  </div>;
}

function Installing() {
  const id = useId();
  return <section className="hub-panel" aria-labelledby={id}>
    <h3 id={id}>Installing the libraries</h3>
    <p>
      A model’s example assumes the libraries are installed. transformers’ own installation guide starts
      with <code>uv pip install transformers</code>, which installs the newest version, not necessarily the one an example was
      written for. That command does not install PyTorch or Pillow, which both examples use: transformers {LAB_TRANSFORMERS} does
      not list them as packages it needs, and the guide installs PyTorch with a command of its own. The lab installs nothing here:
      its model process uses a locked environment, <code>examples/hub_models/</code>, with Python 3.13, <code>torch</code> 2.15.0,{" "}
      <code>transformers</code> {LAB_TRANSFORMERS}, <code>tokenizers</code> 0.22.2, <code>safetensors</code> 0.8.0, <code>numpy</code> 2.5.5
      and <code>pillow</code> 13.0.0, each version fixed in its <code>uv.lock</code>.
    </p>
  </section>;
}

export function CodeStep({ status, measured, measuredAt }: {
  status: HubLessonStatus;
  /** A run's tensors (`measuredFromStages`), when the page has one to show. */
  measured?: Record<string, MeasuredTensor>;
  measuredAt?: string;
}) {
  const id = useId();
  const [which, setWhich] = useState<"clipseg" | "sam3">("clipseg");
  const example = which === "clipseg" ? CLIPSEG_EXAMPLE : SAM3_EXAMPLE;
  return <div className="hub-code-step">
    <Purpose />
    <CardMap card={status.sam3_card} />
    <section className="hub-panel" aria-labelledby={id}>
      <h3 id={id}>The example, line by line</h3>
      <div className="hub-switch" role="group" aria-label="Which example to read">
        <button type="button" className="button" aria-pressed={which === "clipseg"} data-no-explain="view" onClick={() => setWhich("clipseg")}>
          CLIPSeg: run in the lab
        </button>
        <button type="button" className="button" aria-pressed={which === "sam3"} data-no-explain="view" onClick={() => setWhich("sam3")}>
          SAM 3: not run in the lab
        </button>
      </div>
      <ExampleSource example={example} />
      {example.notRun && <NotRun status={status} />}
      <LineExplainer key={which} example={example} measured={example.notRun ? undefined : measured} measuredAt={measuredAt} />
      {!example.notRun && <><AfterTheExample /><LabChanges /></>}
    </section>
    <Installing />
  </div>;
}
