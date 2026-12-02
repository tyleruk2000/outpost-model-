import { useLayoutEffect, type ReactNode } from "react";
import type { RunInfo } from "../../api/types";
import { PrivateModelConsent, privateModelConsentScope, runPrivacyWarning } from "../../components/PrivateModelConsent";
import { confirmImportedChatModel, revokeChatHandoff, type ChatHandoff } from "./chatHandoff";

export function matchesRecordedChatConsent(receipt: ChatHandoff, run: RunInfo, warning = runPrivacyWarning(run)) {
  if (receipt.imported && !warning && !receipt.consent.confirmed) return true;
  return receipt.consent.scope === privateModelConsentScope(run.id, warning) && Boolean(warning) === receipt.consent.confirmed;
}

/** A consent choice carried in tab memory belongs only to this receipt and its original warning. */
export function RecordedChatConsent({ receipt, run, children }: {
  receipt: ChatHandoff;
  run?: RunInfo;
  children: ReactNode;
}) {
  const warning = run && runPrivacyWarning(run);
  const mismatch = run !== undefined && (!receipt.imported || receipt.consent.confirmed) &&
    !matchesRecordedChatConsent(receipt, run, warning);
  useLayoutEffect(() => {
    if (mismatch) revokeChatHandoff(receipt);
  }, [mismatch, receipt]);
  if (mismatch) return null;
  return <>
    {receipt.imported && warning && !receipt.consent.confirmed && <PrivateModelConsent checked={false}
      warning={warning} onChange={checked => {
        if (run && checked) confirmImportedChatModel(receipt, privateModelConsentScope(run.id, warning));
      }} />}
    {receipt.consent.confirmed && <PrivateModelConsent checked onChange={() => revokeChatHandoff(receipt)} warning={warning ?? {
      code: "private_training_data", dataset_id: "", dataset_name: "",
      message: "This reply came from a private model you allowed earlier in this tab. Clear the checkbox to remove the retained reply.",
    }} />}
    {children}
  </>;
}
