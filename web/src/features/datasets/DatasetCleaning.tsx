import { useState } from "react";
import { Link } from "react-router";
import type { DatasetCleaningStep } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { SourceField } from "./SourceFields";

const labels = {
  nfc: "Compose Unicode characters (NFC)",
  control_characters: "Remove control characters",
  invisible_characters: "Remove byte-order marks and selected zero-width characters",
  whitespace: "Collapse white space, including indentation and tabs",
  exact_duplicates: "Drop exact duplicate passages",
  min_length: "Drop short passages",
  near_duplicates: "Drop near-duplicate passages",
  language: "Filter passages by writing system",
} satisfies Record<DatasetCleaningStep["name"], string>;

export function cleaningFrom(form: FormData): DatasetCleaningStep[] {
  return form.getAll("step").map(value => {
    const name = value as DatasetCleaningStep["name"];
    if (name === "min_length") return { name, min_chars: Number(form.get("min_chars")) };
    if (name === "near_duplicates") return { name, threshold: Number(form.get("threshold")) };
    if (name === "language") return { name, script: form.get("script") as "latin" | "cyrillic" | "greek", min_share: Number(form.get("min_share")) };
    return { name };
  });
}

export function DatasetCleaning() {
  const [selected, setSelected] = useState<string[]>([]);
  return <details><summary>Cleaning steps</summary>
    <fieldset className="field"><legend className="visually-hidden">Cleaning steps</legend>
      <div className="context-help-row" style={{ gridTemplateColumns: "minmax(0, max-content) auto" }}>
        <p className="field__help">Cleaning changes what the model can practise on. Choose steps in the order shown. With none selected, the lab keeps the extracted text as read.</p>
        <ContextHelp term="cleaning steps">
          <p>A blank line separates the two passages below. Collapse white space makes the spacing between their words match. Drop exact duplicate passages then keeps the first copy.</p>
          <pre aria-label="Text before and after cleaning">{"Before\ncheck the valve\n\ncheck  the valve\n\nAfter both steps\ncheck the valve"}</pre>
          <p>Leave white space alone when indentation matters, as in code. Keep repeats when their frequency matters. Leave the writing-system filter off when you want examples that mix scripts.</p>
          <Link to="/guides/data-pipeline#2-cleaning">Read the cleaning guide</Link>
        </ContextHelp>
      </div>
      {Object.entries(labels).map(([name, label]) => <div className="field" key={name}>
        <label className="choice"><input type="checkbox" name="step" value={name} checked={selected.includes(name)}
          onChange={event => setSelected(event.target.checked ? [...selected, name] : selected.filter(item => item !== name))} />{label}</label>
        {selected.includes(name) && name === "min_length" &&
          <SourceField label="Minimum characters per passage" name="min_chars" type="number" min={1} max={10000} required defaultValue={20} />}
        {selected.includes(name) && name === "near_duplicates" &&
          <SourceField label="Minimum estimated share of five-word groups in common" name="threshold" type="number"
            min={0.5} max={1} step="any" required defaultValue={0.8} />}
        {selected.includes(name) && name === "language" && <>
          <label className="field"><span className="field__label">Writing system</span>
            <select name="script" className="field__input"><option value="latin">Latin</option><option value="cyrillic">Cyrillic</option>
              <option value="greek">Greek</option></select></label>
          <SourceField label="Minimum share of letters in this writing system" name="min_share" type="number" min={0} max={1}
            step="any" required defaultValue={0.5} />
          <p className="field__help">This rough filter checks letters. Languages that use the same alphabet can both pass.</p>
        </>}
      </div>)}
    </fieldset>
  </details>;
}
