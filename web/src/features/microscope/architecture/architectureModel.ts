import type { SavedArchitecture } from "../modelState";
import type { TensorCatalogue, TensorInfo } from "../tensors/tensorApi";
import { partNumber } from "../../../components/partNumbers";

type Total = { parameters: number; bytes: number };
type State = "active" | "off" | "pass-through" | "unused";
type Rows = readonly [first: number, last: number];

export interface ArchitectureTensor {
  nativeName: string;
  tensor: TensorInfo;
  shared: boolean;
}

export interface ArchitectureNode {
  id: string;
  title: string;
  what: string;
  why: string;
  input: string;
  output: string;
  changes: string;
  state: State;
  tensors: readonly ArchitectureTensor[];
  children: readonly ArchitectureNode[];
  total: Total;
  explore?: "tokens" | "embeddings" | "attention" | "layers" | "odds";
  join?: "add" | "replace";
  headRows?: readonly Rows[];
}

export interface ArchitectureModel {
  nodes: readonly ArchitectureNode[];
  shape: SavedArchitecture;
  total: Total;
}

/** Find an operation and the ancestors which must be open to read it. */
export function architecturePath(nodes: readonly ArchitectureNode[], id: string): ArchitectureNode[] {
  for (const node of nodes) {
    if (node.id === id) return [node];
    const nested = architecturePath(node.children, id);
    if (nested.length) return [node, ...nested];
  }
  return [];
}

type NodeDescription = Omit<ArchitectureNode, "state" | "tensors" | "children" | "total"> &
  Partial<Pick<ArchitectureNode, "state" | "tensors" | "children">>;

function describeNode({
  state = "active", tensors = [], children = [], ...description
}: NodeDescription): ArchitectureNode {
  const total = { parameters: 0, bytes: 0 };
  for (const { tensor, shared } of tensors) {
    if (shared) continue;
    total.parameters += tensor.elements;
    total.bytes += tensor.payload_bytes;
  }
  for (const child of children) {
    total.parameters += child.total.parameters;
    total.bytes += child.total.bytes;
  }
  return { ...description, state, tensors, children, total };
}

const trained = "Training can adjust the saved numbers. Inference holds them fixed.";
const fixed = "The operation is fixed for this build. Its results depend on the input.";
const disabled = "This operation stays switched off for this run.";

function requireCatalogue(condition: unknown): asserts condition {
  if (!condition) throw new Error("The parameter catalogue does not match the saved GPT build.");
}

/** The inventory was verified against GPT's native schema. Match it to GPT.forward's connections. */
export function buildArchitecture({ manifest, tensors }: TensorCatalogue): ArchitectureModel {
  const shape = manifest.architecture;
  const { vocab_size: vocab, n_embd: width, n_head: heads, head_size: headWidth, block_size: context } = shape;
  const named = new Map<string, TensorInfo>();
  const assigned = new Set<string>();
  for (const entry of tensors) {
    for (const name of [entry.name, ...entry.aliases]) {
      requireCatalogue(!named.has(name));
      named.set(name, entry);
    }
  }

  function parameter(nativeName: string, dimensions: number[], reference = false): ArchitectureTensor {
    const tensor = named.get(nativeName);
    requireCatalogue(tensor && tensor.shape.length === dimensions.length &&
      tensor.shape.every((size, axis) => size === dimensions[axis]));
    if (!reference) {
      requireCatalogue(tensor.name === nativeName && !assigned.has(tensor.name));
      assigned.add(tensor.name);
    }
    return { nativeName, tensor, shared: reference };
  }

  function linear(prefix: string, input: number, output: number) {
    return [parameter(`${prefix}.weight`, [output, input]), parameter(`${prefix}.bias`, [output])];
  }

  const stream = `B × T × ${width} hidden values`;
  const oneHead = `B × T × ${headWidth}`;
  const dropoutText = shape.dropout > 0
    ? `During training, dropout uses the saved rate ${shape.dropout}. At inference, dropout passes the values through.`
    : "Dropout has rate zero. It passes the values through during training and at inference.";

  function norm(id: string, title: string, prefix: string, use: "forward" | "skipped"): ArchitectureNode {
    const state = use === "skipped" ? "unused" : shape.use_layer_norm ? "active" : "pass-through";
    return describeNode({
      id, title, state, input: use === "skipped" ? "No input in this build" : stream,
      output: use === "skipped" ? "No output in this build" : stream,
      what: use === "skipped" ? "The model stores this normalisation because normalisation is enabled. The feed-forward branch is off, so this operation is skipped."
        : shape.use_layer_norm ? "Adjusts each token’s row using that row’s mean and variance, followed by a learned scale and shift."
          : "Passes the incoming rows through unchanged.",
      why: "Normalisation keeps the values at a workable scale before the next calculation.",
      changes: use === "skipped" ? "The saved scale and shift are unused by the forward pass."
        : shape.use_layer_norm ? trained : fixed,
      tensors: shape.use_layer_norm ? [parameter(`${prefix}.weight`, [width]), parameter(`${prefix}.bias`, [width])] : [],
    });
  }

  function join(id: string, branch: string): ArchitectureNode {
    return describeNode({
      id, join: shape.use_residual ? "add" : "replace",
      title: shape.use_residual ? "Add the incoming rows" : "Replace the incoming rows",
      what: shape.use_residual ? `Adds the ${branch} output to its incoming rows.` : `The ${branch} output becomes the new hidden rows.`,
      why: shape.use_residual ? "The shortcut carries the incoming information through while the operation learns a change."
        : "The next operation receives the transformed rows directly.",
      input: shape.use_residual ? `Two sets of ${stream}` : stream,
      output: stream, changes: fixed,
    });
  }

  function outputDropout(id: string, branch: string, title: string): ArchitectureNode {
    const merge = shape.use_residual ? "adding" : "replacing";
    return describeNode({
      id, title, state: shape.dropout > 0 ? "active" : "pass-through",
      input: stream, output: stream, changes: fixed,
      what: `Applies dropout to the ${branch} projection output before ${merge} the incoming rows. ${dropoutText}`,
      why: "Dropping some values during training can reduce reliance on particular features.",
    });
  }

  const blocks = Array.from({ length: shape.n_layer }, (_, i) => {
    const id = `block-${i}`;
    const prefix = `blocks.${i}`;
    const qkv = linear(`${prefix}.attn.qkv`, width, 3 * width);
    const allHeads = `B × ${heads} × T × ${headWidth}`;
    const headInputs = `Three arrays, each ${allHeads}`;
    const attentionHeads = Array.from({ length: heads }, (_, head) => {
      const first = head * headWidth;
      const headRows = [first, width + first, 2 * width + first]
        .map((row): Rows => [row, row + headWidth - 1]);
      return describeNode({
        id: `${id}-head-${head}`, title: `Head ${partNumber(head)}`,
        what: "Uses its own slices of the joint projection to compare queries with keys and mix the corresponding values.",
        why: "Different heads can learn to combine information in different ways.",
        input: `Query, key and value rows, each ${oneHead}`,
        output: `${oneHead} mixed values and B × T × T attention weights for a full input`,
        changes: "The joint projection learns the numbers used by the heads. The head itself uses slices of those stored arrays.",
        tensors: qkv.map(entry => ({ ...entry, shared: true })), headRows,
      });
    });
    const attention = describeNode({
      id: `${id}-attention`, title: "Attention", input: stream, output: stream, changes: trained, explore: "attention",
      what: "Each position combines information from the positions its heads can see. A final projection mixes the heads.",
      why: "A token can use the other pieces around it to inform its next prediction.",
      children: [
        describeNode({
          id: `${id}-qkv`, title: "Query, key and value projection", input: stream, output: headInputs, changes: trained,
          what: `One linear map makes queries, keys and values. Each is split across ${heads} heads of width ${headWidth}.`,
          why: "Queries and keys determine which positions contribute. Value rows supply the information to combine.",
          tensors: qkv,
        }),
        describeNode({
          id: `${id}-mask`, title: "Causal mask", state: shape.use_causal_mask ? "active" : "off",
          input: shape.use_causal_mask ? `B × ${heads} × T × T scores` : "No mask input",
          output: shape.use_causal_mask ? `B × ${heads} × T × T masked scores` : "Scores go directly to softmax",
          changes: shape.use_causal_mask ? fixed : disabled,
          what: shape.use_causal_mask ? "Blocks each position from attending to future positions."
            : "All positions in the supplied input can attend to each other, including later positions.",
          why: "When enabled, the model uses only information available up to each position to predict the following piece.",
        }),
        describeNode({
          id: `${id}-heads`, title: "Attention heads", input: headInputs, output: `One array, ${allHeads}`,
          what: `${heads} heads each compare queries with keys, turn scores into weights with softmax, and apply dropout to those weights before mixing the value rows. ${dropoutText}`,
          why: "Working on separate slices lets the heads learn several ways of gathering information.",
          changes: fixed, children: attentionHeads,
        }),
        describeNode({
          id: `${id}-attn-out`, title: "Attention output projection",
          input: `${stream} after joining the heads side by side`, output: stream, changes: trained,
          what: "Mixes the separate heads back into one row for each position.", why: "The next operation expects a row at the model’s width.",
          tensors: linear(`${prefix}.attn.proj`, width, width),
        }),
      ],
    });

    const feedForwardStart = shape.use_layer_norm || shape.use_mlp
      ? [norm(`${id}-mlp-norm`, "Feed-forward normalisation", `${prefix}.ln_2`, shape.use_mlp ? "forward" : "skipped")]
      : [];
    if (shape.use_mlp) {
      const expand = linear(`${prefix}.mlp.fc`, width, 4 * width);
      const inner = expand[0]!.tensor.shape[0]!;
      const widened = `B × T × ${inner} intermediate values`;
      feedForwardStart.push(
        describeNode({
          id: `${id}-mlp-up`, title: "Feed-forward expansion", input: stream, output: widened, changes: trained,
          what: "Uses a linear map to widen each row independently.",
          why: "A wider row gives this operation room to learn more combinations of features.",
          tensors: expand,
        }),
        describeNode({
          id: `${id}-gelu`, title: "GELU", input: widened, output: widened, changes: fixed,
          what: "Applies a curved function to each value, reducing many negative values towards zero.",
          why: "The curve lets the two linear maps together represent relationships that a single linear map cannot.",
        }),
        describeNode({
          id: `${id}-mlp-down`, title: "Feed-forward output projection", input: widened, output: stream, changes: trained,
          what: "Returns each expanded row to the model’s width.", why: "This lets the output continue through the model at its original width.",
          tensors: linear(`${prefix}.mlp.proj`, inner, width),
        }),
        outputDropout(`${id}-mlp-dropout`, "feed-forward", "Feed-forward output dropout"),
        join(`${id}-mlp-join`, "feed-forward"),
      );
    }

    const feedForward = describeNode({
      id: `${id}-feed-forward`, title: "Feed-forward layer", state: shape.use_mlp ? "active" : "off",
      what: shape.use_mlp ? "Transforms each position's row independently after attention." : "The attention result proceeds without a feed-forward operation.",
      why: "When enabled, this branch learns new combinations within each position’s row after attention has mixed information across positions.",
      input: shape.use_mlp ? stream : "No feed-forward input", output: shape.use_mlp ? stream : "No feed-forward output",
      changes: shape.use_mlp ? trained : disabled, children: feedForwardStart,
    });

    return describeNode({
      id, title: `Layer ${partNumber(i)}`, input: stream, output: stream, changes: trained, explore: "layers",
      what: shape.use_mlp ? "Applies attention followed by a feed-forward layer." : "Applies attention with the feed-forward layer switched off.",
      why: "Each block can build on the rows computed by the previous stage.",
      children: [
        norm(`${id}-attention-norm`, "Attention normalisation", `${prefix}.ln_1`, "forward"),
        attention,
        outputDropout(`${id}-attention-dropout`, "attention", "Attention output dropout"),
        join(`${id}-attention-join`, "attention"),
        feedForward,
      ],
    });
  });

  const embedding = describeNode({
    id: "embedding", title: "Embeddings", input: "B × T token IDs", output: stream,
    what: shape.use_position ? "Looks up token and position rows, then adds them." : "Uses the token lookup rows as the starting hidden values.",
    why: "These rows give the following layers numerical features they can combine.",
    changes: `${trained} ${dropoutText}`, explore: "embeddings",
    children: [
      describeNode({
        id: "token", title: "Token lookup", input: "B × T token IDs", output: stream, changes: trained,
        what: "Uses each token ID to pick a row of learned numbers.",
        why: "The lookup gives identical token IDs the same starting token features.",
        tensors: [parameter("tok_emb.weight", [vocab, width])],
      }),
      describeNode({
        id: "position", title: "Position lookup", state: shape.use_position ? "active" : "off",
        input: shape.use_position ? "T position IDs" : "No position input",
        output: shape.use_position ? `T × ${width} position values` : "No position rows",
        what: shape.use_position ? "Looks up a row for each position and adds it to the token row in every sequence."
          : "The token rows go to the first layer without a position lookup.",
        why: "When enabled, repeated tokens can carry different starting information at different positions.",
        changes: shape.use_position ? trained : disabled,
        tensors: shape.use_position ? [parameter("pos_emb.weight", [context, width])] : [],
      }),
    ],
  });
  const head = parameter("head.weight", [vocab, width], shape.tie_weights);
  requireCatalogue(!shape.tie_weights || head.tensor.name === "tok_emb.weight");
  const nodes = [
    describeNode({
      id: "input", title: "Token IDs", input: "Text, passed through the fitted tokeniser", output: "B × T token IDs", explore: "tokens",
      what: `Each input piece has an ID from 0 to ${vocab - 1}.`, why: "The ID points to the matching row of the token table.",
      changes: "This run keeps its fitted tokeniser and the mapping from pieces to IDs fixed.",
    }),
    embedding,
    ...blocks,
    norm("final-norm", "Final normalisation", "ln_f", "forward"),
    describeNode({
      id: "output", title: "Vocabulary scores", input: stream, output: `B × T × ${vocab} raw scores`, explore: "odds",
      what: "Makes one raw next-token score for each vocabulary entry at each position. The output projection has no bias.",
      why: "The scores rank candidate next pieces. A later softmax can turn them into chances.",
      changes: shape.tie_weights ? "Training adjusts one table shared by token lookup and the output projection. Inference holds these numbers fixed." : trained,
      tensors: [head],
    }),
  ];
  const total = nodes.reduce((sum, node) => ({
    parameters: sum.parameters + node.total.parameters, bytes: sum.bytes + node.total.bytes,
  }), { parameters: 0, bytes: 0 });
  requireCatalogue(assigned.size === tensors.length &&
    total.parameters === shape.parameter_count && total.bytes === shape.parameter_bytes);
  return { nodes, shape, total };
}
