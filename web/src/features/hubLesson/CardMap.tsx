/**
 * A map of SAM 3's model card (Use a model from the Hub, step 2): its section headings as
 * the lab recorded them from the public model page on a date (`sam3_card` in the
 * manifest), grouped by what each section needs (Meta's own package or transformers;
 * a phrase, or clicks and boxes; pictures or video), with the one block this page
 * explains marked and a line on why each other block can wait. The card's own text and
 * code are not copied: only its headings, as recorded facts.
 */
import { useId } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import type { CardHeading } from "./types";
import { recordedDate } from "./format";

/** The one block this page explains. */
export const CHOSEN = "Text-Only Prompts";

interface SectionNote {
  library: string;
  /** What a person gives the model, where the headings under the section say it. */
  gives?: string;
  media: "Pictures" | "Video" | "Pictures and video";
}

/** What each recorded level-3 section needs, read from its heading and, for the first, the transformers docs. */
const SECTIONS: Record<string, SectionNote> = {
  "Basic Usage": { library: "Meta’s own sam3 package", media: "Pictures and video" },
  "SAM3 - Promptable Concept Segmentation (PCS) for Images": { library: "transformers", gives: "a phrase, or example boxes", media: "Pictures" },
  "SAM3 Video - Promptable Concept Segmentation (PCS) for Videos": { library: "transformers", gives: "a phrase, or example boxes", media: "Video" },
  "SAM3 Tracker - Promptable Visual Segmentation (PVS) for Images": { library: "transformers", gives: "clicks or boxes", media: "Pictures" },
  "SAM3 Tracker Video - Promptable Visual Segmentation (PVS) for Videos": { library: "transformers", gives: "clicks or boxes", media: "Video" },
};

const CHOSEN_WHY = "The one this page explains: one picture and one phrase, the same input as CLIPSeg’s example.";

/** Why a block can wait, by its heading; a heading not listed is said to have no note. */
const WAIT: Record<string, string> = {
  "Basic Usage": "Can wait: the other library, Meta’s own sam3 package, not transformers.",
  "Single Bounding Box Prompt": "Can wait: another prompt, a box drawn on the picture.",
  "Multiple Box Prompts (Positive and Negative)": "Can wait: another prompt, boxes around what to find and what to leave out.",
  "Combined Prompts (Text + Negative Box)": "Can wait: another prompt, a phrase with a box to leave out.",
  "Batched Inference with Text Prompts": "Can wait: several pictures at once, each with a phrase.",
  "Batched Mixed Prompts": "Can wait: several pictures at once, with different prompts.",
  "Semantic Segmentation Output": "Can wait: by its heading, another form of the same output.",
  "Pre-loaded Video Inference": "Can wait: video, a whole clip read first.",
  "Streaming Video Inference": "Can wait: video, read a frame at a time.",
  "Automatic Mask Generation with Pipeline": "Can wait: masks made automatically, through a pipeline.",
  "Basic Image Segmentation": "Can wait: a click or a box instead of a phrase.",
  "Single Point Click": "Can wait: one click on the object.",
  "Multiple Points for Refinement": "Can wait: more clicks to refine a mask.",
  "Bounding Box Input": "Can wait: a box around the object.",
  "Multiple Objects Segmentation": "Can wait: several objects at once.",
  "Batch Inference": "Can wait: several pictures at once.",
  "Basic Video Tracking": "Can wait: video, following an object.",
  "Multi-Object Video Tracking": "Can wait: video, following several objects.",
};

const NO_NOTE = "The lab recorded this heading but has no note on it.";

interface Node {
  heading: CardHeading;
  children: Node[];
}

/** The headings as a tree: each heading holds the deeper ones after it. */
function tree(headings: readonly CardHeading[]): Node[] {
  const roots: Node[] = [];
  const open: Node[] = [];
  for (const heading of headings) {
    const node: Node = { heading, children: [] };
    while (open.length && open.at(-1)!.heading.level >= heading.level) open.pop();
    (open.at(-1)?.children ?? roots).push(node);
    open.push(node);
  }
  return roots;
}

function Block({ node }: { node: Node }) {
  const id = useId();
  const { text, level } = node.heading;
  const section = level <= 3 ? SECTIONS[text] : undefined;
  const chosen = text === CHOSEN;
  const note = chosen ? CHOSEN_WHY : WAIT[text];
  const className = ["card-map__block", `card-map__block--level-${Math.min(level, 5)}`, chosen ? "card-map__block--chosen" : ""].filter(Boolean).join(" ");
  return (
    <li className={className} aria-labelledby={`${id}-name`} data-heading={text}>
      <span className="card-map__name" id={`${id}-name`}>{text}</span>
      {chosen && <span className="card-map__mark">Read this one</span>}
      {section && <span className="card-map__facts">
        <span>Library: {section.library}</span>
        {section.gives && <span>You give it: {section.gives}</span>}
        <span>{section.media}</span>
      </span>}
      {note ? <span className="card-map__note">{note}</span>
        : node.children.length === 0 && !section && <span className="card-map__note">{NO_NOTE}</span>}
      {node.children.length > 0 && <ul className="card-map__list">
        {node.children.map((child, index) => <Block key={`${child.heading.text}-${index}`} node={child} />)}
      </ul>}
    </li>
  );
}

/** A level-2 heading divides the card (here, the transformers half from Meta's own package). */
function Divider({ node }: { node: Node }) {
  const id = useId();
  return (
    <li className="card-map__divider" aria-labelledby={`${id}-name`} data-heading={node.heading.text}>
      <span className="card-map__divider-name" id={`${id}-name`}>{node.heading.text}</span>
      {node.children.length > 0 && <ul className="card-map__list">
        {node.children.map((child, index) => <Block key={`${child.heading.text}-${index}`} node={child} />)}
      </ul>}
    </li>
  );
}

export function CardMap({ card }: { card: { recorded_on: string; source_page: string; headings: CardHeading[] } }) {
  const id = useId();
  const page = card.source_page.replace(/^https?:\/\//, "");
  return (
    <section className="hub-panel card-map" aria-labelledby={`${id}-title`}>
      <h3 id={`${id}-title`}>SAM 3’s card: which block to read</h3>
      <p>SAM 3’s card holds about twenty blocks of example code, and most people stop there. You need one block: the transformers “Text-Only Prompts” example for a picture and a phrase. The others are variations: other prompts, several pictures at once (a <GlossaryTerm term="Batch">batch</GlossaryTerm>), video, or the other library. Each note below says only what its heading names.</p>
      <p className="hub-quiet">The card’s section headings, recorded from <a href={card.source_page} rel="noreferrer">{page}</a> on {recordedDate(card.recorded_on)}. This is a record of the page on that date, not the live page; the card’s own text and code are not copied here.</p>
      <ul className="card-map__list card-map__list--top" aria-label="The card’s headings, in its order">
        {tree(card.headings).map((node, index) => node.heading.level <= 2
          ? <Divider key={`${node.heading.text}-${index}`} node={node} />
          : <Block key={`${node.heading.text}-${index}`} node={node} />)}
      </ul>
    </section>
  );
}
