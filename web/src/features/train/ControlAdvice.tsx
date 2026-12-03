import type { ControlGuidance } from "./settingGuidance";

export function ControlAdvice({ guidance, helpId }: { guidance: ControlGuidance; helpId?: string }) {
  return <div className="setting__about">
    <p className="field__help" id={helpId}>{guidance.what}</p>
    <dl className="setting__limits">
      {guidance.choices.map(([label, effect]) => (
        <div key={label}><dt>{label}</dt><dd>{effect}</dd></div>
      ))}
    </dl>
    {guidance.technical && <details className="setting__technical">
      <summary>Technical detail</summary>
      <p>{guidance.technical}</p>
    </details>}
  </div>;
}
