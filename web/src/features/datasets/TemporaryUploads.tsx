import { LearningFlow } from "../../components/LearningFlow";

/** Describes the existing startup policy; opening this view never cleans uploads. */
export function TemporaryUploads({ diagram = false }: { diagram?: boolean }) {
  return <div className="section__note">
    {diagram && <LearningFlow label="From your file to a saved dataset" steps={[
      { label: "Your original", detail: "The file stays on your device.", why: "Keep it so you can import again.", visual: "text" },
      { label: "Temporary upload", detail: "A copy waits on the lab computer.", why: "The dataset builder needs a local source to read.", visual: "save" },
      { label: "Saved dataset", detail: "Make dataset prepares and saves its text.", why: "Tokenisers and training can reuse the prepared records.", visual: "split" },
    ]} />}
    <p><strong>Uploads are temporary.</strong> When the lab starts, it removes completed uploads with
      more than 24 hours since their last use, and clears unfinished transfers.
      Using an upload as a source or opening its ZIP preview refreshes that time.
      Viewing Storage or saved dataset records does not.
      A finished dataset keeps its own saved copies. Keep your original files for re-importing an unfinished draft.</p>
  </div>;
}
