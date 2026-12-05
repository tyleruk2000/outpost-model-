import type { ReactNode } from "react";
import type { Trace } from "./types";

export const tensorMeaning = {
  token_embedding: ["Token lookup", "Read each input ID’s row from the shared token table."],
  position_embedding: ["Position lookup", "Read a row for each position, so the same token can carry different position information."],
  block_input: ["Embed and add", "Add the token and position vectors feature by feature. The sum enters the block."],
  attention_input: ["Attention layer norm", "Centre and scale each position’s vector, then apply the saved scale and bias."],
  queries_keys_values: ["Queries, keys and values", "One projection writes three equal groups of columns. Queries compare with keys, and values carry the features to mix."],
  scaled_scores: ["Scaled attention scores", "A query–key dot product divided by the square root of the head width, before the causal mask."],
  excluded: ["Causal mask", "A true entry marks a future key excluded from the softmax."],
  attention: ["Attention weights", "Softmax shares one unit of attention across the visible keys in each query row, up to rounding."],
  weighted_values: ["Weighted values", "Multiply the visible value vectors by their attention weights and add them for each query."],
  attention_output: ["Attention projection", "Mix the weighted features before adding the attention result to the stream."],
  stream_after_attention: ["First residual add", "Add the attention output to the stream that entered the block."],
  mlp_input: ["MLP layer norm", "Centre and scale each updated vector before transforming positions individually."],
  mlp_pre_activation: ["MLP expansion", "Project each position into a wider vector before applying GELU."],
  mlp_activation: ["GELU activation", "Apply GELU to every expanded feature, giving the model a non-linear transformation."],
  mlp_output: ["MLP projection", "Project the transformed vector back to the stream’s width."],
  block_output: ["Second residual add", "Add the MLP output to the stream after attention."],
  final_normalised_stream: ["Final layer norm", "Centre and scale the final stream before scoring the vocabulary."],
  logits: ["Logits before", "Take the dot product of the normalised vector with each row of the shared token table."],
  probabilities: ["Probabilities before", "Apply softmax to the scores across the full vocabulary at each position."],
  after_logits: ["Logits after", "Score the same input again with the saved, updated weights."],
  after_probabilities: ["Probabilities after", "Apply softmax to the new scores across the full vocabulary at each position."],
} as const;

type NetworkNode = {
  label: string;
  parameter?: string;
  array?: keyof typeof tensorMeaning;
  view?: "attention" | "predictions";
  tone?: "input" | "output";
  preferWeights?: boolean;
};

export const network = {
  token: { label: "Token embedding", parameter: "tok_emb.weight", array: "token_embedding", tone: "input", preferWeights: true },
  position: { label: "Position embedding", parameter: "pos_emb.weight", array: "position_embedding", tone: "input", preferWeights: true },
  inputs: { label: "Add embeddings", array: "block_input" },
  attentionNorm: { label: "Layer norm", parameter: "blocks.0.ln_1.weight", array: "attention_input" },
  queries: { label: "Q / K / V", parameter: "blocks.0.attn.qkv.weight", array: "queries_keys_values" },
  attention: { label: "Causal attention", array: "attention", view: "attention" },
  mix: { label: "Weighted values", array: "weighted_values" },
  attentionProjection: { label: "Attention projection", parameter: "blocks.0.attn.proj.weight", array: "attention_output" },
  firstAdd: { label: "Residual add", array: "stream_after_attention" },
  mlpNorm: { label: "Layer norm", parameter: "blocks.0.ln_2.weight", array: "mlp_input" },
  expand: { label: "Expand", parameter: "blocks.0.mlp.fc.weight", array: "mlp_pre_activation" },
  gelu: { label: "GELU", array: "mlp_activation" },
  mlpProjection: { label: "Project back", parameter: "blocks.0.mlp.proj.weight", array: "mlp_output" },
  secondAdd: { label: "Residual add", array: "block_output" },
  finalNorm: { label: "Final layer norm", parameter: "ln_f.weight", array: "final_normalised_stream" },
  output: { label: "Tied output projection", parameter: "tok_emb.weight", array: "logits", tone: "output", preferWeights: true },
  predict: { label: "Softmax", array: "probabilities", view: "predictions", tone: "output" },
} satisfies Record<string, NetworkNode>;

export type NodeId = keyof typeof network;

export function tokenText(vocabulary: string[], id: number) {
  return vocabulary[id] === " " ? "␠" : JSON.stringify(vocabulary[id]) ?? String(id);
}

function Connector({ direction = "right" }: {direction?: "right" | "left" | "down"}) {
  return <span className={`tiny-network__arrow tiny-network__arrow--${direction}`} aria-hidden="true" />;
}

function Rail({ children, reverse = false }: { children: ReactNode; reverse?: boolean }) {
  return <div className={reverse ? "tiny-network__rail tiny-network__rail--reverse" : "tiny-network__rail"}>{children}</div>;
}

function Branch({ children, label }: { children: ReactNode; label: string }) {
  return <section className="tiny-network__branch" aria-label={label}>
    <h5>{label}</h5>
    <div className="tiny-network__circuit">
      <div className="tiny-network__bypass"><span>Skip connection</span></div>
      <div>{children}</div>
    </div>
  </section>;
}

export function TinyNetwork({ trace, selected, onSelect }: { trace: Trace; selected: NodeId | null; onSelect: (id: NodeId) => void }) {
  const match = (id: NodeId) => {
    const node: NetworkNode = network[id];
    const parameter = node.parameter ? trace.parameters[node.parameter] : undefined;
    const array = node.array ? trace.forward?.[node.array] : undefined;
    const shape = (node.preferWeights ? parameter?.shape : array?.shape.slice(-2)) ?? parameter?.shape;
    const tied = id === "token" || id === "output";
    return <button type="button" data-no-explain="selection" className={`tiny-network__node tiny-network__node--${node.tone ?? "operation"}${tied ? " tiny-network__node--tied" : ""}`}
      aria-pressed={id === selected} onClick={() => onSelect(id)}>
      <span>{node.label}</span>
      {shape && <small>{shape.join(" × ")}</small>}
    </button>;
  };
  const [vocabulary, width] = trace.parameters["tok_emb.weight"]?.shape ?? [];
  const [context] = trace.parameters["pos_emb.weight"]?.shape ?? [];
  return <section className="tiny-network" aria-label="Network diagram">
    <header className="tiny-card-heading"><h4>Network</h4><span>1 block · 1 head</span></header>
    <div className="tiny-network__entry">
      {match("token")}<span aria-hidden="true">+</span>{match("position")}
    </div>
    <div className="tiny-network__stem"><Connector direction="down" />{match("inputs")}<Connector direction="down" /></div>
    <div className="tiny-network__block">
      <Branch label="Self-attention">
        <Rail>{match("attentionNorm")}<Connector />{match("queries")}<Connector />{match("attention")}</Rail>
        <div className="tiny-network__turn"><Connector direction="down" /></div>
        <Rail reverse>{match("mix")}<Connector direction="left" />{match("attentionProjection")}<Connector direction="left" />{match("firstAdd")}</Rail>
      </Branch>
      <div className="tiny-network__return"><Connector direction="down" /></div>
      <Branch label="Feed-forward network">
        <Rail>{match("mlpNorm")}<Connector />{match("expand")}<Connector />{match("gelu")}</Rail>
        <div className="tiny-network__turn"><Connector direction="down" /></div>
        <Rail reverse>{match("mlpProjection")}<Connector direction="left" /><div className="tiny-network__end">{match("secondAdd")}</div></Rail>
      </Branch>
    </div>
    <div className="tiny-network__exit"><Connector direction="down" /></div>
    <Rail>{match("finalNorm")}<Connector />{match("output")}<Connector />{match("predict")}</Rail>
    <p className="tiny-network__caption">{width !== undefined && <>Width {width} · </>}{context !== undefined && <>Context {context} · </>}
      {vocabulary !== undefined && <>Vocabulary {vocabulary} · </>}Input and output share the token table.</p>
  </section>;
}
