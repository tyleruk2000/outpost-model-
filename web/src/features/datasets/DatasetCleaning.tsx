import { type ChangeEvent, useState } from "react";
import { Link } from "react-router";
import type { DatasetCleaningStep } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { Explained } from "../../components/ControlHelp";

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
type StepName = keyof typeof labels;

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
  /** One step's checkbox: it sends the step's name, in the order shown, when ticked. */
  const step = (name: StepName) => ({
    name: "step", value: name, checked: selected.includes(name),
    onChange: (event: ChangeEvent<HTMLInputElement>) =>
      setSelected(event.target.checked ? [...selected, name] : selected.filter(item => item !== name)),
  });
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
      <div className="field">
        <Explained id="datasets.cleaning.nfc">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("nfc")} />{labels.nfc}</label>}
        </Explained>
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.control_characters">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("control_characters")} />{labels.control_characters}</label>}
        </Explained>
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.invisible_characters">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("invisible_characters")} />{labels.invisible_characters}</label>}
        </Explained>
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.whitespace">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("whitespace")} />{labels.whitespace}</label>}
        </Explained>
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.exact_duplicates">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("exact_duplicates")} />{labels.exact_duplicates}</label>}
        </Explained>
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.min_length">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("min_length")} />{labels.min_length}</label>}
        </Explained>
        {selected.includes("min_length") && <Explained id="datasets.cleaning.min_chars">
          {control => <label className="field"><span className="field__label">Minimum characters per passage</span>
            <input {...control} className="field__input" name="min_chars" type="number" min={1} max={10000} required defaultValue={20} /></label>}
        </Explained>}
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.near_duplicates">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("near_duplicates")} />{labels.near_duplicates}</label>}
        </Explained>
        {selected.includes("near_duplicates") && <Explained id="datasets.cleaning.threshold">
          {control => <label className="field"><span className="field__label">Minimum estimated share of five-word groups in common</span>
            <input {...control} className="field__input" name="threshold" type="number" min={0.5} max={1} step="any" required defaultValue={0.8} /></label>}
        </Explained>}
      </div>
      <div className="field">
        <Explained id="datasets.cleaning.language">
          {control => <label className="choice"><input {...control} type="checkbox" {...step("language")} />{labels.language}</label>}
        </Explained>
        {selected.includes("language") && <>
          <Explained id="datasets.cleaning.script">
            {control => <label className="field"><span className="field__label">Writing system</span>
              <select {...control} name="script" className="field__input"><option value="latin">Latin</option><option value="cyrillic">Cyrillic</option>
                <option value="greek">Greek</option></select></label>}
          </Explained>
          <Explained id="datasets.cleaning.min_share">
            {control => <label className="field"><span className="field__label">Minimum share of letters in this writing system</span>
              <input {...control} className="field__input" name="min_share" type="number" min={0} max={1} step="any" required defaultValue={0.5} /></label>}
          </Explained>
          <p className="field__help">This rough filter checks letters. Languages that use the same alphabet can both pass.</p>
        </>}
      </div>
    </fieldset>
  </details>;
}
