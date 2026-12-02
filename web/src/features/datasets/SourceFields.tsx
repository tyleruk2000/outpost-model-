import type { InputHTMLAttributes } from "react";
import type { DatasetSource } from "../../api/types";

export interface OutpostPassage {
  endpoint: string; passage_id: number; receipt_id: string; heading: string; text: string;
}

export type AddSource = (source: DatasetSource, label: string, passage?: OutpostPassage) => void;
export interface SourcePickerProps { showUploads?: number; startWithSample?: boolean; onImportPending?: (pending: boolean) => void; onAdd: AddSource; addedPassages: OutpostPassage[] }

export function SourceField({ label, ...props }: InputHTMLAttributes<HTMLInputElement> & { label: string }) {
  return <label className="field"><span className="field__label">{label}</span><input className="field__input" {...props} /></label>;
}

export function ColumnField() {
  return <SourceField label="CSV column or JSON-lines field (optional)" name="column" maxLength={200} placeholder="text" />;
}

export function columnFrom(form: FormData) {
  const column = String(form.get("column") ?? "").trim();
  return column ? { text_column: column } : {};
}
