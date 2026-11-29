# Resources

These tools and explainers cover questions you can try in other models and training programmes. Each date records when we read the linked page.

## Building and training networks

A small neural network learns from points on a plane. Change the learning rate and press play. Watch the boundary between the predicted classes move and compare the training and test losses. Start here to see what one setting does to a network you can draw. Checked 2026-11-29. [TensorFlow Playground](https://playground.tensorflow.org/)

A graphical editor for PyTorch networks. Open the nanoGPT template in the browser and change a layer to see its tensor shapes update. Use the desktop app when you want to train your edited network and watch the gradient at each layer. Checked 2026-11-29. [TensorBloom](https://tensorbloom.org/)

## Following a prompt

An interactive diagram follows a prompt through GPT-2 small. Trace its tokens into the attention heads, then follow the result to the next-token probabilities. Use it to see the same forward pass in a larger, pretrained model. Checked 2026-11-29. [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)

## Comparing runs

An experiment tracker with a shared project dashboard. Follow the example that saves a learning rate in the run settings and logs loss at each epoch. Use it when a team needs to compare settings and curves across runs. Checked 2026-11-29. [Weights & Biases](https://docs.wandb.ai/models/track/)

A viewer for training logs. Look at the loss curves and the histograms that show how the distribution of weights changes over time. Use it when you want to inspect these changes in a model you train outside the lab. Checked 2026-11-29. [TensorBoard](https://www.tensorflow.org/tensorboard)

A Python library for recording experiments. The quickstart logs settings and simulated metrics for three runs, then shows how to open the dashboard. Use it when you want to track runs from your own training script and keep the records on your machine. Checked 2026-11-29. [trackio](https://huggingface.co/docs/trackio/quickstart)

## Fine-tuning

A toolkit for fine-tuning, where you train an existing model further on your own examples. The LLaMA Board section shows the command that opens its web interface. Use it when you want to adapt a pretrained model through a form. Checked 2026-11-29. [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory#fine-tuning-with-llama-board-gui-powered-by-gradio)

## Measuring hardware

The guide to the hardware figures W&B records. Open the System section of a tracked run to see CPU use, GPU memory and disk activity together. Use this reference when you need the meaning and units of a reading. Checked 2026-11-29. [Weights & Biases system metrics](https://docs.wandb.ai/models/ref/python/experiments/system-metrics)

A guide to profiling TensorFlow programs. Find the step-time breakdown to see how much time goes into reading input and how much into computation. Use it when you need to identify which part of a training step is holding up the rest. Checked 2026-11-29. [TensorBoard Profiler](https://www.tensorflow.org/guide/profiler)
