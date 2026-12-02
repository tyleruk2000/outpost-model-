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

## Visual learning library

Dentro’s collection of visual explanations of tokens, networks and text generation. Choose one topic you find difficult, then follow one token through the linked example. Start with tokens before attention. Use this collection to find another explanation, then return to Follow one example with your own saved model. Checked 2026-12-02. [Dentro AI visualisations](https://dentro.de/ai/visualizations/)

An animated loop connects input tokens, model processing, candidate scores and the next piece of text. Pause after a token is chosen. Find it at the end of the next input, then compare the available temperature settings. Start here if generating a reply still feels like one operation. Return to Chat to examine a reply from your own model. Checked 2026-12-02. [Dentro next-token prediction](https://dentro.de/ai/visualizations/next-word-prediction/graphic.html)

A spatial walkthrough of the numerical blocks used when a language model processes text. Start at the embedding stage. Locate the input IDs, the table they select from and the resulting vectors before moving on to attention. Use it after trying tokenisation to connect table shapes to the larger network. Return to Tiny to inspect your saved weights and connections. Checked 2026-12-02. [Brendan Bycroft’s LLM visualisation](https://bbycroft.net/llm)

| Reference | What the displayed evidence belongs to | Continue with your own model |
| --- | --- | --- |
| Dentro collection | A directory of independent resources; not every linked tool has been reviewed | [Learning path](learning-path.md) and [Follow one example](http://127.0.0.1:8321/learn/follow) |
| Dentro next-token graphic | Recorded sequences and scores from its own example. Motion illustrates the computation. The four candidate bars are renormalised over those displayed candidates, not the complete vocabulary. | [Chat → Explain this reply](http://127.0.0.1:8321/chat); [how generation works](chat-and-generation.md) |
| Transformer Explainer | A live pretrained GPT-2 small model running in that site’s browser page, not the selected lab checkpoint | [Follow one example](http://127.0.0.1:8321/learn/follow), then [Microscope](http://127.0.0.1:8321/microscope) |
| Bycroft’s visualisation | The checked nano-gpt walkthrough uses a worked letter-sorting example with its own weights. Other modes are not covered by this check. | [Tiny → Learn / Explore](http://127.0.0.1:8321/tiny-laboratory), then [inspect real saved values](inspect-model-numbers.md) |

The links open external sites only when you choose them. No local prompts,
datasets or checkpoint selections are put in their addresses. The lab does not
embed their code or download their models. Keep using the bundled lessons offline
when an external resource is unavailable. Changing views in an external example
does not change or train your Model lab model.
