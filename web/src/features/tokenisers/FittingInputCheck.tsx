import { Explained } from "../../components/ControlHelp";
import { useMutation } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import type { TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { checkFittingInput, type FittingCheck } from "../../api/tokeniserQueries";

const unavailable: Record<string, string> = {
  tokeniser_unavailable: "The saved tokeniser could not be read within the check’s limits.",
  rules_changed: "The saved vocabulary has changed since this check started. Reload the saved tokens.",
  record_unreadable: "The saved fitting record could not be read safely.",
  policy_unavailable: "This version of the lab cannot reproduce the recorded fitting boundaries.",
  dataset_changed_during_check: "The dataset changed during the check. Try again.",
  dataset_missing: "The linked dataset is missing.",
  dataset_offline: "The linked dataset location is offline.",
  reader_busy: "The lab is reading other datasets. Try again in a moment.",
  reader_failed: "The lab could not finish reading the saved training text within the time limit.",
  read_limit: "The saved training text exceeds the check’s reading limits.",
  source_unavailable: "The current training text could not be read safely.",
};
const legacy = "This tokeniser predates saved fitting records. When the linked dataset is available, you can read its current training split.";

function Reading({ result }: { result: FittingCheck }) {
  if (result.status === "legacy") return <p role="status">{legacy}</p>;
  const { scope } = result;
  return <div role="status">
    <p>{result.status === "verified" ? "The checked current training text matches the recorded fitting input."
      : result.status === "changed" ? "The checked current fitting input differs from the recorded fitting input."
        : `The fitting input could not be verified. ${unavailable[result.reason] ?? unavailable.source_unavailable}`}</p>
    {scope && <p className="section__note">Input scope when fitted: {scope.coverage === "full_split" ? "full training split" : `first ${formatCount(scope.code_points)} code points of the training split`}
      {" · "}{scope.coverage === "full_split" && `${formatCount(scope.code_points)} code points · `}
      {formatCount(scope.utf8_bytes)} UTF-8 bytes.
      {scope.last_complete_piece_end !== undefined && ` The last complete token considered ended after ${formatCount(scope.last_complete_piece_end)} code points.`}
      {scope.used_lookahead && " The fitter checked one extra code point at the limit."}</p>}
    {result.status === "verified" && <p className="section__note">{result.origins.status === "verified"
      ? `The recorded mapping matches ${formatCount(result.origins.document_count)} ${result.origins.document_count === 1 ? "document" : "documents"} from ${formatCount(result.origins.source_count)} ${result.origins.source_count === 1 ? "source" : "sources"}.`
      : result.origins.status === "changed" ? "The current document mapping differs from the recorded mapping."
        : "The saved text does not have document identities the lab can check."}</p>}
  </div>;
}

export function FittingInputCheck({ tokeniser, revision, datasetPrivate }: {
  tokeniser: TokeniserInfo; revision: string | undefined; datasetPrivate: boolean;
}) {
  const heading = useId();
  const [confirm, setConfirm] = useState(false);
  const [askedForConsent, setAskedForConsent] = useState(false);
  const request = useRef<AbortController | null>(null);
  const check = useMutation({
    mutationFn: (input: { revision: string; confirmed: boolean; signal: AbortSignal }) =>
      checkFittingInput(tokeniser.id, input.revision, input.confirmed, input.signal),
    retry: false,
  });
  useEffect(() => () => request.current?.abort(), []);

  const privateRefused = check.error instanceof ApiError && check.error.code === "private_fitting_input";
  const privateCheck = Boolean(tokeniser.fitting_input_private || datasetPrivate || privateRefused || askedForConsent);
  const verify = () => {
    if (!revision) return;
    const controller = new AbortController();
    request.current = controller;
    check.mutate({ revision, confirmed: confirm, signal: controller.signal });
  };

  return <section className="piece-origin__input" aria-labelledby={heading}>
    <h3 id={heading}>Saved fitting input</h3>
    {tokeniser.has_fitting_input ? <>
      <p className="section__note">Check the current training text against the input recorded when this vocabulary was fitted.</p>
      {privateCheck && <Explained id="tokenisers.detail.confirm_private">
        {control => <label className="choice"><input {...control} type="checkbox" checked={confirm} disabled={!revision} onChange={event => {
          setAskedForConsent(true);
          request.current?.abort();
          check.reset();
          setConfirm(event.target.checked);
        }} />Confirm checking the private training text locally</label>}
      </Explained>}
      <Explained action="tokenisers.detail.verify">
        {control => <button {...control} type="button" className="button button--small" disabled={!revision || check.isPending || privateCheck && !confirm}
          onClick={verify}>Verify fitting text</button>}
      </Explained>
      {check.isPending && <Loading label="Checking the recorded fitting input" />}
      {check.isError && <ErrorState error={check.error} />}
      {check.data && <Reading result={check.data} />}
    </> : <p className="section__note">{legacy}</p>}
  </section>;
}
