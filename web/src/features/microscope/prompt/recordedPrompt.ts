import { ApiError } from "../../../api/client";
import { observePrompt, type ObservePrompt } from "./promptApi";

function unverifiedInput() {
  return new ApiError({ status: 409, code: "prompt_identity_mismatch",
    message: "The exact recorded input could not be verified.",
    hint: "The reply’s original choice stays above." });
}

/** Check that the protected reader returned the immutable input to the original choice. */
export const readRecordedPrompt: ObservePrompt = async (pair, request, signal) => {
  const input = request.input;
  if (input.kind !== "ids" || !input.supplied_window || request.position !== null || request.window_policy !== "require_fit") {
    throw unverifiedInput();
  }
  const result = await observePrompt(pair, request, signal);
  signal.throwIfAborted();
  const returned = result.input;
  const { first, total } = input.supplied_window;
  if (returned?.kind !== "ids" || !Array.isArray(returned.ids) || returned.ids.length !== input.ids.length ||
      !returned.ids.every((id, index) => id === input.ids[index]) || returned.first !== first || returned.total !== total ||
      returned.position !== input.ids.length - 1 || returned.absolute_position !== total - 1 || returned.inspector_crop !== 0 ||
      result.primary.source.tokeniser?.sha256 !== input.tokeniser_sha256 ||
      (result.comparison && result.comparison.source.tokeniser?.sha256 !== input.tokeniser_sha256)) {
    throw unverifiedInput();
  }
  return result;
};
