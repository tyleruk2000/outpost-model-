import { Explained } from "../../components/ControlHelp";
import type { DatasetSource } from "../../api/types";

export interface OutpostPassage {
  endpoint: string; passage_id: number; receipt_id: string; heading: string; text: string;
}

export type AddSource = (source: DatasetSource, label: string, passage?: OutpostPassage) => void;
export interface SourcePickerProps { showUploads?: number; startWithSample?: boolean; onImportPending?: (pending: boolean) => void; onAdd: AddSource; addedPassages: OutpostPassage[] }

/** The CSV column or JSON-lines field, the same setting in every file source form. */
export function ColumnField() {
  return <Explained id="datasets.source.text_column">
    {control => <label className="field"><span className="field__label">CSV column or JSON-lines field (optional)</span>
      <input {...control} className="field__input" name="column" maxLength={200} placeholder="text" /></label>}
  </Explained>;
}

export function columnFrom(form: FormData) {
  const column = String(form.get("column") ?? "").trim();
  return column ? { text_column: column } : {};
}
