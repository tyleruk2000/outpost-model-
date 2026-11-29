import type { InputHTMLAttributes } from "react";
import type { DatasetSource } from "../../api/types";

export type AddSource = (source: DatasetSource, label: string) => void;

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
