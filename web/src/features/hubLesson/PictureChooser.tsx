/**
 * Step 3's picture: the example the lab fetched on step 1, or the person's own PNG or
 * JPEG. An own picture is checked here before anything is sent (its first bytes, its
 * size in bytes, then its size in pixels once the browser has decoded it) against the
 * same limits the server refuses at (`fixtures/runLimits.json`, kept equal to
 * `runs.py` by `server/tests/test_hub_lesson_web_statistics.py`). Its preview is drawn on
 * a canvas from `createImageBitmap(file, {imageOrientation: "from-image"})`, so it is
 * turned by its EXIF orientation as the model process turns it, and the page makes no
 * `blob:` address (the lab's content policy allows images only from itself and `data:`).
 */
import { type ChangeEvent, type ReactNode, useEffect, useId, useRef } from "react";
import { Link } from "react-router";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { stepPath } from "./HubSteps";
import limits from "./fixtures/runLimits.json";
import type { PinnedPicture } from "../../api/types/hubLesson";

const count = (value: number) => value.toLocaleString("en-GB");

export type PictureChoice = "example" | "own";

/** A picture the person chose, checked and decoded, or why it was refused. */
export type OwnPicture =
  | { state: "reading"; name: string }
  | { state: "ready"; name: string; file: File; type: "image/png" | "image/jpeg"; bitmap: ImageBitmap }
  | { state: "refused"; name: string; reason: string };

const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const JPEG = [0xff, 0xd8, 0xff];

/** PNG or JPEG by the file's first bytes, as the server's `picture_header` reads them; null otherwise. */
async function kindOf(file: File): Promise<"image/png" | "image/jpeg" | null> {
  const head = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  if (PNG.every((byte, index) => head[index] === byte)) return "image/png";
  if (JPEG.every((byte, index) => head[index] === byte)) return "image/jpeg";
  return null;
}

/** Check and decode a chosen file. Nothing is sent. */
export async function readPicture(file: File): Promise<OwnPicture> {
  const name = file.name;
  if (file.size > limits.max_picture_bytes) {
    return { state: "refused", name, reason: `This picture is larger than 10 MiB (${count(file.size)} bytes).` };
  }
  const type = await kindOf(file);
  if (type === null) return { state: "refused", name, reason: "This file is not a PNG or JPEG picture." };
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    return { state: "refused", name, reason: "The browser could not read this picture; it may be damaged." };
  }
  const { width, height } = bitmap;
  if (width > limits.max_side || height > limits.max_side || width * height > limits.max_pixels) {
    bitmap.close();
    return { state: "refused", name, reason: `This picture is ${count(width)} × ${count(height)} pixels; the lab takes at most ${count(limits.max_side)} pixels a side and ${count(limits.max_pixels)} pixels in all.` };
  }
  return { state: "ready", name, file, type, bitmap };
}

/** The longest side a preview is drawn at, in canvas pixels: enough for the screen, small in memory. */
const PREVIEW_SIDE = 1024;

/** A decoded picture drawn on a canvas, scaled to fit. */
export function PictureCanvas({ bitmap, label, className }: { bitmap: ImageBitmap; label: string; className?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const scale = Math.min(1, PREVIEW_SIDE / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  useEffect(() => {
    canvas.current?.getContext("2d")?.drawImage(bitmap, 0, 0, width, height);
  }, [bitmap, width, height]);
  return <canvas ref={canvas} className={className} width={width} height={height} role="img" aria-label={label} />;
}

/** The example picture's attribution, shown wherever the lesson draws it (CC BY-SA 2.0). */
export function Attribution({ picture }: { picture: PinnedPicture }) {
  return <p className="hub-quiet">
    “{picture.title}” by {picture.author}, <a href={picture.source_page}>on Flickr</a>,
    licensed <a href={picture.licence_url}>{picture.licence}</a>.
  </p>;
}

function Privacy() {
  const id = useId();
  return <div className="hub-privacy" role="note" aria-labelledby={id}>
    <p className="hub-privacy__title" id={id}>Where your picture goes</p>
    <p>
      Your picture stays on this computer. Run sends it to the lab’s own server on this computer, which keeps it in this
      run’s job folder for the model’s process; that process runs in a <GlossaryTerm term="Sandbox (sandbox-exec)">sandbox</GlossaryTerm> and
      cannot reach the network. The lab keeps the file as you chose it, with its <GlossaryTerm term="EXIF">EXIF</GlossaryTerm> data,
      including any location, while it is stored. Clear this run, the next run or Delete lab data removes it, and so does
      the lab, when it starts, once it is 24 hours old.
    </p>
  </div>;
}

export function PictureChooser({ choice, onChoice, own, onFile, examplePicture, exampleReady }: {
  choice: PictureChoice;
  onChoice: (choice: PictureChoice) => void;
  own: OwnPicture | null;
  onFile: (file: File | null) => void;
  examplePicture: PinnedPicture;
  exampleReady: boolean;
}) {
  const legend = useId();
  const { help } = useExplained("hubLesson.run.picture");
  const pick = (event: ChangeEvent<HTMLInputElement>) => onFile(event.target.files?.[0] ?? null);
  let shown: ReactNode = null;
  if (choice === "example") {
    shown = <div className="hub-chosen">
      {exampleReady
        ? <p>The library example’s picture, as the lab fetched and checked it on step 1. It is drawn here with the result.</p>
        : <p className="hub-state">The example picture is not fetched yet. <Link to={stepPath("card")} state={{ focusStep: true }}>Fetch it on step 1</Link>, or choose your own picture.</p>}
      <Attribution picture={examplePicture} />
    </div>;
  } else {
    shown = <div className="hub-chosen">
      <Explained action="hubLesson.run.choose_file">
        {(file) => <label className="field">
          <span className="field__label">Choose a picture</span>
          <input {...file} type="file" accept="image/png,image/jpeg" onChange={pick} />
        </label>}
      </Explained>
      <p className="hub-quiet">A PNG or JPEG of at most 10 MiB and {count(limits.max_side)} pixels a side.</p>
      {own?.state === "reading" && <p role="status">Reading {own.name}…</p>}
      {own?.state === "refused" && <p className="hub-refusal" role="alert">{own.reason}</p>}
      {own?.state === "ready" && <figure className="hub-preview">
        <PictureCanvas bitmap={own.bitmap} className="hub-preview__canvas"
          label={`Your picture, ${own.bitmap.width} × ${own.bitmap.height} pixels as the browser turned it, not sent yet`} />
        <figcaption className="hub-quiet">{own.name}: {count(own.bitmap.width)} × {count(own.bitmap.height)} pixels, turned the right way up by its EXIF orientation if it has one, as the model process will turn it.</figcaption>
      </figure>}
    </div>;
  }
  return <div className="hub-chooser">
    <fieldset className="hub-choice" aria-labelledby={legend}>
      <legend id={legend}>Picture</legend>
      <div className="hub-choice__options">
        <label className="hub-choice__option">
          <input data-explain="hubLesson.run.picture" aria-describedby={help.describedId} type="radio" name={`${legend}-picture`}
            value="example" checked={choice === "example"} onChange={() => onChoice("example")} />
          The example picture
        </label>
        <label className="hub-choice__option">
          <input data-explain="hubLesson.run.picture" aria-describedby={help.describedId} type="radio" name={`${legend}-picture`}
            value="own" checked={choice === "own"} onChange={() => onChoice("own")} />
          Your own picture
        </label>
      </div>
    </fieldset>
    <ControlHelp {...help} />
    {shown}
    <Privacy />
  </div>;
}
