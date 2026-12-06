/**
 * Authored text for a new dataset: shown on request, and copied to the clipboard by a
 * button, so it can be pasted into Datasets' "Paste text" source. Nothing is sent.
 */
import { useState } from "react";
import { Explained } from "../../../components/ControlHelp";

export function PasteText({ title, text }: { title: string; text: string }) {
  const [copied, setCopied] = useState<"yes" | "no" | null>(null);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied("yes");
    } catch {
      setCopied("no");
    }
  };
  return <figure className="course-widget">
    <figcaption>“{title}”: {text.length.toLocaleString("en-GB")} characters, written for this lesson.</figcaption>
    <div className="course-exercise__actions">
      <Explained action="courses.paste.copy">
        {control => <button {...control} type="button" className="button" onClick={() => void copy()}>Copy the text</button>}
      </Explained>
      <span className="course-widget__note" role="status">{copied === "yes" ? "Copied." : copied === "no" ? "This browser did not allow copying: open the text below, select it and copy it yourself." : ""}</span>
    </div>
    <details>
      <summary>Show the text</summary>
      <pre className="course-paste">{text}</pre>
    </details>
  </figure>;
}
