/** Official pages read when each entry was added. The printed guide is checked against these entries. */
export type ResourceTopic = "training" | "forward-pass" | "comparison" | "timeline" | "hardware";

export type ResourceLink = { title: string; href: string } & (
  | { checked: string; what: string; look: string; when: string }
  | { checked: null }
);

type Resource = ResourceLink & { group: string; topics: ResourceTopic[] };

export const resources: Resource[] = [
  {
    title: "TensorFlow Playground",
    href: "https://playground.tensorflow.org/",
    group: "Building and training networks",
    topics: ["training"],
    checked: "2026-11-29",
    what: "A small neural network learns from points on a plane.",
    look: "Change the learning rate and press play. Watch the boundary between the predicted classes move and compare the training and test losses.",
    when: "Start here to see what one setting does to a network you can draw.",
  },
  {
    title: "Transformer Explainer",
    href: "https://poloclub.github.io/transformer-explainer/",
    group: "Following a prompt",
    topics: ["forward-pass"],
    checked: "2026-11-29",
    what: "An interactive diagram follows a prompt through GPT-2 small.",
    look: "Trace its tokens into the attention heads, then follow the result to the next-token probabilities.",
    when: "Use it to see the same forward pass in a larger, pretrained model.",
  },
  {
    title: "TensorBloom",
    href: "https://tensorbloom.org/",
    group: "Building and training networks",
    topics: ["training", "timeline"],
    checked: "2026-11-29",
    what: "A graphical editor for PyTorch networks.",
    look: "Open the nanoGPT template in the browser and change a layer to see its tensor shapes update.",
    when: "Use the desktop app when you want to train your edited network and watch the gradient at each layer.",
  },
  {
    title: "Weights & Biases",
    href: "https://docs.wandb.ai/models/track/",
    group: "Comparing runs",
    topics: ["comparison"],
    checked: "2026-11-29",
    what: "An experiment tracker with a shared project dashboard.",
    look: "Follow the example that saves a learning rate in the run settings and logs loss at each epoch.",
    when: "Use it when a team needs to compare settings and curves across runs.",
  },
  {
    title: "TensorBoard",
    href: "https://www.tensorflow.org/tensorboard",
    group: "Comparing runs",
    topics: ["comparison", "timeline"],
    checked: "2026-11-29",
    what: "A viewer for training logs.",
    look: "Look at the loss curves and the histograms that show how the distribution of weights changes over time.",
    when: "Use it when you want to inspect these changes in a model you train outside the lab.",
  },
  {
    title: "trackio",
    href: "https://huggingface.co/docs/trackio/quickstart",
    group: "Comparing runs",
    topics: ["comparison"],
    checked: "2026-11-29",
    what: "A Python library for recording experiments.",
    look: "The quickstart logs settings and simulated metrics for three runs, then shows how to open the dashboard.",
    when: "Use it when you want to track runs from your own training script and keep the records on your machine.",
  },
  {
    title: "LLaMA-Factory",
    href: "https://github.com/hiyouga/LlamaFactory#fine-tuning-with-llama-board-gui-powered-by-gradio",
    group: "Fine-tuning",
    topics: ["training"],
    checked: "2026-11-29",
    what: "A toolkit for fine-tuning, where you train an existing model further on your own examples.",
    look: "The LLaMA Board section shows the command that opens its web interface.",
    when: "Use it when you want to adapt a pretrained model through a form.",
  },
  {
    title: "Weights & Biases system metrics",
    href: "https://docs.wandb.ai/models/ref/python/experiments/system-metrics",
    group: "Measuring hardware",
    topics: ["hardware"],
    checked: "2026-11-29",
    what: "The guide to the hardware figures W&B records.",
    look: "Open the System section of a tracked run to see CPU use, GPU memory and disk activity together.",
    when: "Use this reference when you need the meaning and units of a reading.",
  },
  {
    title: "TensorBoard Profiler",
    href: "https://www.tensorflow.org/guide/profiler",
    group: "Measuring hardware",
    topics: ["hardware"],
    checked: "2026-11-29",
    what: "A guide to profiling TensorFlow programs.",
    look: "Find the step-time breakdown to see how much time goes into reading input and how much into computation.",
    when: "Use it when you need to identify which part of a training step is holding up the rest.",
  },
];
