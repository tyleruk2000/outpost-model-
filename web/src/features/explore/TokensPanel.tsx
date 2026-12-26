/** Tokens: the prompt as the model reads it, a list of ids, and what was cut or not recognised. */

import { useQuery } from "@tanstack/react-query";
import { formatCount } from "../../components/format";
import { exactText } from "../../components/TokenStrip";
import { PythonForGpt, ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { tokeniserQuery } from "../../api/tokeniserQueries";
import { Panel, type StageProps } from "./Panel";

export function TokensPanel({ inputs, result, position, tokeniserId }: StageProps & { tokeniserId: string | null }) {
  const tokeniser = useQuery({ ...tokeniserQuery(tokeniserId ?? ""), enabled: tokeniserId !== null });
  const { tokens, arch, truncated, unknown } = result;
  const chosen = tokens[position];
  const unknownId = unknown.length > 0 ? tokens[unknown[0] as number]?.id : undefined;
  const type = tokeniser.data?.type;
  const topic = type === "bpe" ? "tokens_bpe_encode" : type === "word" ? "tokens_word" : "tokens_char";

  return (
    <Panel
      section="tokens"
      title="Tokens"
      lede="The prompt cut into tokens. The model never sees the text, only this list of ids, one per token."
      topics={[topic]}
    >
      <dl className="facts">
        <div>
          <dt>Tokens read, of the most it can read</dt>
          <dd className="num">
            {formatCount(tokens.length)} of {formatCount(arch.block_size)}
          </dd>
        </div>
        <div>
          <dt>Vocabulary</dt>
          <dd className="num">{formatCount(arch.vocab_size)} tokens</dd>
        </div>
        {chosen ? (
          <div>
            <dt>Chosen</dt>
            <dd>
              token <span className="num">{position}</span>, id <span className="num">{chosen.id}</span>, <code>{exactText(chosen.text)}</code>
            </dd>
          </div>
        ) : null}
      </dl>
      {truncated ? (
        <p className="note">
          This prompt is longer than the model's context of {formatCount(arch.block_size)} tokens, so only its last {formatCount(arch.block_size)} are read, as
          they would be when generating. The start is dropped and the panels below never see it.
        </p>
      ) : null}
      {unknown.length > 0 ? (
        <p className="note">
          {unknown.length === 1 ? "1 token is the unknown token" : `${formatCount(unknown.length)} tokens are the unknown token`}
          {unknownId !== undefined ? ` (id ${unknownId})` : ""}. The associated {type === "char" ? "characters are" : "tokens are"} missing from the saved vocabulary. The model reads them all as the same
          token, so it cannot tell them apart.
        </p>
      ) : null}
      <div className="explore-ids">
        <h3 className="explore-panel__subtitle">What the model is given</h3>
        <p className="explore-ids__list">
          [
          {tokens.map((token, index) => (
            <span key={index} className={index === position ? "explore-ids__id explore-ids__id--chosen" : "explore-ids__id"}>
              {token.id}
              {index < tokens.length - 1 ? ", " : ""}
            </span>
          ))}
          ]
        </p>
      </div>
      {result.arch.kind === "gpt" ? <ReproduceThis name="tokens" request={snippetPrompt(inputs, result.tokens, { position })} /> : <PythonForGpt />}
    </Panel>
  );
}
