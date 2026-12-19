# Learning AI by making and inspecting a small model

Open the [Learning path](http://127.0.0.1:8321/learn) for diagrams and hands-on experiments. You can also read this guide before running the lab.

## Start here

**What is AI?** Artificial intelligence is a broad name for systems that perform tasks such as recognising images, predicting values or generating language. Machine learning is one approach: a program learns useful patterns from examples rather than having every rule written by a person. A model is the resulting calculation together with its learned numbers.

**What this lab teaches.** You will make a small language model: a model that predicts the next piece of text. You can follow the examples it practises on, watch its prediction errors change, then inspect the calculations behind a reply. The model is intentionally small enough to examine. Expect fragments and nonsense, not a knowledgeable assistant.

**What you will be able to explain.** Follow text becoming tokens, tokens becoming embeddings, and one neuron's weights becoming an output. Watch attention mix information between positions. Measure prediction error with loss, then follow backpropagation to a weight update. Identify the processor and memory a run uses. Finally, watch inference turn saved weights and a prompt into a continuation.

**The journey.** Datasets collects text. Tokenisers turns it into numbered pieces. Train starts an experiment that adjusts a model. Runs records the experiment and saves versions of the model. Explore opens a saved version. Chat uses one to produce text. You can revisit any step.

**Try this first.** Press **Take the guided course** on the start screen and follow its first lesson to Datasets (or, in Datasets, press **Try the built-in sample**), then **Make dataset**. Open the new row and read where the text came from. You have prepared examples; you have not trained a model yet.

**Short courses on the same ideas.** [Courses](http://127.0.0.1:8321/courses) teaches much of this path one small step at a time, with an exercise on most steps: "How a language model writes", "How a model learns" and "From model to assistant", each ending in a build on your own lab. Each lesson of the Learning path links to the course lessons on its ideas. "How a model learns" reads your newest finished run trained from scratch (not a fine-tune). Most steps work on your own lab; 46 of the 128 are still reading with a quiz, about half of them in "From model to assistant".

**Check your understanding.** Does importing a book teach a model the contents? No: importing prepares data. Training is a later process. Searching a book for passages is another operation again.

## Follow your first saved model

Start with the [short training lesson](run-a-training-lesson.md). It keeps a real
initial model and later saves, so you can inspect both sides of learning.
“No model yet” and “a model before training” are different states.

```mermaid
flowchart TD
  accTitle: Text and model weights start as separate things
  accDescr: A dataset supplies text. A fitted tokeniser turns it into IDs. A newly initialised model already has numerical parameters, before any updates. Training uses predictions and next-token targets to change those parameters, and checkpoints preserve particular states.
  D["Dataset: prepared text"] --> T["Fitted tokeniser: pieces and IDs"]
  T --> X["Input IDs and next-token targets"]
  M["Initial model: numerical parameters, no updates yet"] --> P["Predict from input IDs"]
  X --> P
  P --> L["Check against targets, then update weights"]
  L --> S["Later saved model: changed numerical parameters"]
```

| First question | Try this view | Why it helps |
| --- | --- | --- |
| Where did these IDs come from? | Tokeniser explorer, then [count the saved pieces](count-saved-tokens.md). | Connect the splitting rules with the actual sequence used by a run. |
| Where did the correct answers come from? | [Training data and targets](inspect-training-inputs.md). | Each target is the next piece of the source sequence. |
| What exists before learning? | Model microscope at a real saved step 0; open Saved tensors. | The model already has numerical parameters and can perform calculations. |
| What changes in one update? | [Training debugger](inspect-training-update.md). | Follow actual predictions, loss, gradients and changed numbers. Replay reads the same capture. |
| What changed over more training? | [Embedding maps](inspect-embedding-movement.md), with initial and later saves. | Inspect the same token's numerical row through real saved states. |

Many initial parameters are random; some start at fixed defaults. The training
text is not already stored inside those numbers as a collection of documents.
Learning adjusts the numbers using prediction errors. A fitted tokeniser may
already have read text while the model itself has received no weight updates.

## Data, training and validation

**A dataset is a collection of examples.** In this lab they are text. A source is where the text came from: a local file, a bundled sample or a remote collection you chose. The lab reads the source, extracts text, applies selected cleaning steps, separates practice and checking text, and saves the result. The dataset’s recorded sources and Pipeline view show the evidence available for that build.

**Training means practice.** The model sees part of the training text and guesses the next piece. The actual next piece supplies the answer to check against. This gives many practice questions without a person writing a separate answer for each one.

**Validation means checking without learning from that check.** The validation text is held back from the weight updates. The lab periodically measures prediction error on it. Normally the final tenth of each document is held back, but imported data can preserve a different split: read the recorded rule rather than assuming every dataset is 90/10.

**Why separate them?** A model could get very good at the exact passages it practises on without doing as well on other passages. The two measurements help you notice that. Repeated content can still appear in both parts, so the split is not proof of completely unfamiliar material. In real projects, prevent related examples leaking across splits and keep a separate final test set for the last evaluation.

**Try it.** Open your dataset. Read the preview and the two character totals. A character is a letter, punctuation mark, space or other text character; it is a measure of text length, not intelligence. Check skipped files too: the prepared dataset might not contain everything you selected.

**One format for every source.** Whatever the source, a page, a table, your notes or a Hugging Face dataset, the lab saves each passage as a row with the same six columns. In [Datasets → One format for every source](http://127.0.0.1:8321/datasets/one-format), see one saved row from each of your sources side by side. Read [One training format](concepts/one-training-format.md).

**Build it yourself.** Write a reader for one format first. Keep the source name beside the extracted text, define and record the split rule, save the prepared examples and inspect them before training. Add formats and cleaning only when you can verify their output. The lab’s dataset reader and split code are shown in the page’s explanations.

**Check your understanding.** Which measurement changes the weights: training or validation? Training. Validation reports a check; choosing settings after looking at validation results can still influence the wider experiment.

## Text and tokenisation

**A token is a piece of text represented by a number.** A tokeniser is the program that chooses the pieces and translates between text and token IDs. A vocabulary is its list of known pieces. An ID is a label, not a score or meaning.

**One character per token.** A character tokeniser learns a number for each distinct character in its training text. A repeated character gets the same number wherever it appears. Spaces and punctuation count. Unseen characters share the unknown ID.

**Byte-pair encoding, or BPE.** This lab starts with the bytes used to store text and repeatedly joins frequent neighbouring pieces. Common text can become longer tokens. A word is not guaranteed to be one token. A non-English character can span several byte tokens. Decode the sequence together to recover the text.

**Start with the guided experiment.** Open [the interactive tokeniser lesson](http://127.0.0.1:8321/learn?lesson=text-and-tokenisation) and choose **Run lesson** to follow the real counts and joins on a few words. Predict how `hello` and `heloo` will be split, then choose each resulting piece to see why. Change the new text first; change the practice text next. The first uses existing rules. Choosing **Fit edited practice text** fits again and can produce different rules. Nothing is saved by this lesson.

**Follow one piece back to the source.** Choose a bar in **Count pairs** to highlight the exact matching letters. Move the fitting slider to see the real joins and the two charts change. In **Vocabulary**, choose a final piece and follow its branching diagram back to the bytes. The same ID can occur many times: it labels a piece, not a position in a document.

**Try it on a saved dataset.** Open [Tokenisers](http://127.0.0.1:8321/tokenisers) and make a Byte-pair tokeniser on the built-in sample with the default vocabulary size. In Try it, enter the text inside these quotes, including its first space: `" the kettle, café!"`. Read the ID and text of each box. Compare against a Character tokeniser on the same dataset. In Merge replay, move from the original bytes to the final pieces. The [token guide](concepts/tokens.md) records the actual pieces from this experiment, including the two bytes for é.

**Build it yourself.** A character tokeniser needs a text-to-ID lookup and the reverse lookup. Save the mapping with the model. For an existing model, use its matching tokeniser: swapping mappings would give learned numbers the wrong labels. The lab’s `server/modellab/tokenisers/char.py` implements the character version.

**Check your understanding.** Does 100 tokens mean 100 words? No. In a character model it is roughly 100 characters; in other tokenisers a token may be part of a word, a whole word or something else.

### A model you can count by hand

After making a tokeniser, open [N-gram lab](http://127.0.0.1:8321/ngram) and fit a bigram on your dataset. Enter one known token, inspect a possible next token and read the count and denominator. Now predict what the chance would be for a candidate with zero observations. Fit a trigram on the same inputs to see what one extra token of history changes. The [counting lesson](concepts/ngram-baseline.md) has worked fractions and a way to compare your saved model with a GPT step on identical held-back targets.

Then open [Classic models](http://127.0.0.1:8321/classic) and choose that count model. Logistic regression, a decision tree and gradient boosting learn one yes-or-no question from a table built from the same token IDs: will the next piece start a new word? Before reading the comparison, predict which will do best, then check it against the count model on the same 128 held-back positions. The [classic models guide](concepts/classic-models.md) works each model by hand.

## Embeddings

**An embedding is a list of numbers used to represent something.** Here, each token ID selects one row of a learned table. That row is a vector: an ordered list of numbers the rest of the model can calculate with. Its width is the number of entries in the list.

**What the numbers mean.** Tokens used in similar contexts can learn similar rows because training adjusts those rows to improve prediction. Individual coordinates have no fixed human labels such as animal or important. Two nearby points on a flattened map are a clue to investigate.

**Why this step exists.** Token IDs alone only distinguish pieces. Learned vectors give the model adjustable representations it can combine. Position information can also tell it where pieces appear, because word order matters.

**Try it.** In [Explore → Embeddings](http://127.0.0.1:8321/explore?panel=embeddings), type a word twice and choose the same token ID at two positions. Compare the token row, position row and sum. When the model uses position embeddings, the same token row can enter the first block with a different sum. Read [Embeddings](concepts/embeddings.md) for the lookup and shapes.

**Build it yourself.** Create a table with one row per vocabulary item and one column per chosen width. Select rows by token ID and include the table in training. Whole-document search needs representations for passages or documents and a way to compare them with a query. This token table alone is not a document search system.

**Check your understanding.** Is an embedding the token’s ID? No. The ID chooses a row; the embedding is the row of learned numbers.

## Neurons and neural networks

**A neuron is a small calculation.** It multiplies inputs by adjustable weights, adds them together and adds a bias, another adjustable number. A nonlinear function then changes that result. Nonlinear means it cannot be described by one straight line for every input.

**Follow one real neuron.** In the [checkpoint experiment](http://127.0.0.1:8321/learn?lesson=neurons-and-neural-networks), type a short prompt and press Calculate. Read one row of the full table: an input times its weight gives its contribution. Positive products raise the sum, negative ones lower it. The saved bias shifts the sum. GELU bends that result with a smooth curve, keeping much of a large positive value and shrinking a large negative one towards zero.

**A network combines many such calculations.** A layer groups calculations together. Later layers take earlier results as inputs. The weights are parameters: numbers that training can adjust. More parameters allow more adjustable behaviour but also need storage, computation and suitable examples.

**Try it.** Change the last word in the prompt and calculate again with the same step, layer and neuron. Compare the input, the weight and their product. The saved weight stays fixed while the input can change. All neurons in this layer read the same inputs with different weight rows. The next layer mixes their outputs back to the model's width. In the usual GPT block the result is added to the running list of numbers for this token. Read [Neurons](concepts/neurons.md) and inspect the [Neurons panel](http://127.0.0.1:8321/explore?panel=neurons) for its activity across passages.

**Build it yourself.** Start with arrays, multiplication, addition and a nonlinear function. Connect several outputs to the next layer. The next lessons explain how to measure errors and update these weights. A framework such as PyTorch supplies array operations and derivatives; your model code chooses how to combine them.

**Check your understanding.** Is a neuron a miniature person deciding what a sentence means? No. It is a calculation. Patterns in its activity can be studied, but a suggestive example does not establish one permanent human meaning.

## Attention and the transformer

**Attention lets one position combine information from other positions.** For the next-token task, a position normally uses itself and earlier positions. A causal mask blocks later positions during training so the model cannot read the answer it is supposed to predict.

**How it works.** The model makes three learned transformations of each token’s numbers: a query, a key and a value. Comparing a query with keys gives scores. Turning those scores into weights lets it take a weighted mixture of the values. Each head is one such learned mixing calculation; several heads can mix information differently.

**A transformer block combines attention and a feed-forward calculation.** The feed-forward part transforms each position’s numbers. Residual connections add a block’s contribution back to the running representation rather than replacing it. Normalisation controls the scale of values used in these calculations. Several blocks repeat this process.

**Try it.** In [Explore → Attention](http://127.0.0.1:8321/explore?panel=attention), select a position, layer and head. Read the row for that position, then change the head and compare the weights. A larger weight gives a value more influence in that head's mixture. A model with the usual causal mask blocks later positions. Experimental runs can switch it off. Read [Attention](concepts/attention.md) for the arithmetic.

**Build it yourself.** Follow the query, key and value shapes in `server/modellab/model/gpt.py`. Check which dimension represents positions and which represents features before multiplying arrays. The lab’s runnable NumPy examples let you practise these operations without training a complete model.

**Check your understanding.** Does the attention picture explain every reason for a reply? No. It shows one calculation; other heads, layers and later transformations also contribute.

## Loss and evaluation

**Loss is a numerical penalty for a prediction.** For this model, the true next token is known from the example. The loss is larger when the model gives that token a smaller probability. The lab averages this penalty over the positions it evaluates. Lower loss is better prediction on those measured examples.

**Read one loss.** In [Explore → Surprise](http://127.0.0.1:8321/explore?panel=surprise), choose a passage and select a token after its first one. Read the probability the checkpoint assigned to the token that actually followed. The penalty is `-ln(p)`, where `p` is that probability and `ln` is the natural logarithm. Compare a likely and an unlikely token. Which received the larger penalty? Read [Loss and gradients](concepts/loss-and-gradients.md).

**Read the chart.** The horizontal axis is training step: how many updates have happened. The vertical axis is loss. Training loss checks practice material; validation loss checks the held-back part. A falling training line alongside a rising validation line can suggest overfitting: fitting the practice examples without improving the held-back check. One noisy measurement cannot establish the cause.

**Compare with a guess.** Under a GPT run's loss chart, **What this loss measures** gives ln V: the loss of giving each of the `V` tokens in the vocabulary the same chance. A model starting from small random weights spreads its first chances almost evenly, so its first loss is expected to be close to ln V. **Turn the loss back into a chance** undoes the log on the run's latest validation loss, so you can read it as a probability.

**Try it.** Open a run and compare early and late chart points with Samples from similar steps. Do patterns in the text change as the error changes? Keep your observation separate from your explanation: ‘more spaces appeared’ is observable; ‘the model understands grammar’ requires much stronger evidence.

**Build it yourself.** Save evaluation settings and data identity with each measurement. Compare like with like. Different tokenisers change the prediction task and the units behind token-level loss, so their raw losses are not automatically comparable. A useful assistant also needs checks for factual accuracy, source use, task success and failure behaviour.

**Check your understanding.** Does low loss mean a statement is true? No. It measures next-token prediction on specified text, not truth in general.

## Backpropagation and training

**Training changes weights to reduce error.** A forward pass makes predictions. A loss calculation measures error. Backpropagation works backwards through the calculation to find gradients: how a small change to each weight would affect the loss locally. An optimiser uses those gradients to choose updates.

**Follow one update.** A positive gradient means that increasing the weight slightly on its own would locally raise this batch's loss. The optimiser moves weights using the gradients. AdamW, the lab's optimiser, also uses running summaries of gradients and a separate weight decay term. Read the actual old and new weight before attributing a change to the current gradient alone.

**A batch is a group of examples used for one update.** A step is that update. The learning rate sets the update scale. Too large a rate can make learning unstable; too small can make progress slow. A checkpoint saves weights and information needed to continue training later.

**See the schedule first.** On [Train](http://127.0.0.1:8321/train), **Learning-rate schedule, calculated from these settings** draws the rate every step will use before you press Start. Change **Warm-up steps** or **Training steps** and watch it redraw.

**Try it.** In [Runs](http://127.0.0.1:8321/runs), open a GPT with a full local checkpoint. In Checkpoints choose One step and follow a batch through its predictions, loss and gradients. Select a weight and compare its before and after values. Step again to use another batch. The experiment works on a private copy. Read [One training step](concepts/one-training-step.md) for what can differ from the original run.

**Build it yourself.** The loop is: load a batch, compute predictions, compute loss, calculate gradients, update weights, clear old gradients and repeat. Periodically evaluate without weight updates and save a checkpoint. Read `server/modellab/training/loop.py` alongside a run’s measurements.

**Check your understanding.** Is chatting another training step? Not in this lab. Chat uses the saved weights; training changes them.

## Follow one prediction and its training history

After you have saved a small model, open [Follow a prediction](follow-a-prediction.md).
Enter a short input, read its actual IDs, then compare its chances before and
after training. Attention and activation diagrams follow the calculation inside
those same saved weights. The guide's terminal programme prints actual arrays;
its offline programme rebuilds the chances from the raw scores.

Then read [Training measurements](read-training-measurements.md). Match a saved
step to the readings around it and distinguish batch practice from held-back
checks. The optional CPU measurement lets you compare actual optimiser movement
with the prediction changes, without confusing a large update with improvement.

## Follow the same model through its saved history

Use [actual saved-state playback](replay-saved-models.md) to move the microscope
through existing files. Why save states? Each file preserves the numbers at
that moment so you can compare what changed. A gap between files means those
intermediate weights were not retained; playback cannot recover them. Follow
the same retained input across saves and keep the comparison separate. The
guide's Terminal exercise reads actual initial, intermediate and final values.

## CPUs, GPUs and memory

**A CPU and a GPU are processors.** A CPU handles many kinds of work. A GPU can perform many similar numerical operations in parallel. Neural networks contain large array calculations, which can suit a GPU. Sending data and starting work also takes time, so tiny models can run faster on a CPU.

**Memory holds the working data.** Training needs weights, intermediate calculation results, gradients and optimiser state. Larger batches, longer sequences and larger models can increase memory use. Disk storage holds datasets and saved checkpoints; disk space and working memory are different limits.

**On this lab’s supported devices.** CPU means the computer’s general processor. MPS is the PyTorch path for supported Apple GPUs. CUDA is the path for supported NVIDIA GPUs. Available devices are detected by this installation. A displayed capability is not proof that every model configuration has been tested on it.

**Try it.** Read the device choice on [Train](http://127.0.0.1:8321/train) before starting. Open the run's hardware section in [Runs](http://127.0.0.1:8321/runs) to find the device actually used, the available memory readings and the measured tokens per second. A missing meter means there is no reading. The speed measures work done per second.

**From one device to several.** Bandwidth is the amount of data a link can move each second. A processor can wait for memory even when there is arithmetic left to do. Larger systems may split the examples between cards and exchange gradients, or split the model and send intermediate results between devices. The lab trains on one device per run. Read [GPU infrastructure](concepts/gpu-infrastructure.md) for the difference between local readings and multi-machine designs.

**Check your understanding.** Does a GPU make a model more accurate automatically? No. It can change how fast calculations run; model quality still depends on the data, model, training and evaluation.

## Inference and generation

**Inference means running a model to calculate an output without updating its weights.** Even an initial, untrained model can do this; its predictions have not yet been improved through training. For text generation, it reads a prompt and calculates next-token scores, called logits. Softmax converts scores into probabilities that add to one. A sampling rule chooses a token; that token is appended and the process repeats.

**Temperature changes how concentrated the probabilities are.** Lower positive values usually emphasise the highest-scoring choices; higher ones spread probability more widely. At temperature zero this lab takes a highest-scoring token. Top-k restricts selection to the k highest-scoring candidates. These settings do not add knowledge or train the model.

**Context is what the model can read for this prediction.** It has a finite window of token positions. That input limit is different from the reply budget, which limits how many new tokens a request may generate. A budget prevents an endless local computation when a model never produces a stop condition. The stop message tells you which limit or other condition ended this reply.

**Try it.** In [Explore → Step through](http://127.0.0.1:8321/explore?panel=step), add one token and read the candidates and their probabilities. Choose a different candidate to branch the continuation and inspect the next set of chances. In [Chat](http://127.0.0.1:8321/chat), read the reason the reply stopped. Read [Sampling](concepts/sampling.md) and [Chat and generation](chat-and-generation.md) for the generation loop.

**Text before the answer.** Some chat models write a thinking section before their answer, and it is generated like any other output. In [Knowledge-base lab → Thinking on and off](http://127.0.0.1:8321/knowledge/thinking), ask an installed local Ollama model the same question with that section on and off, and compare the output tokens, the time to the first answer word and whether the answer was right. Read [Thinking models](concepts/thinking-models.md).

**Build it yourself.** Load matching weights and tokeniser, encode the prompt, run the model, sample a token and decode the growing sequence. Check cancellation, errors and stop conditions. A key-value cache can reuse certain earlier attention calculations during generation; it is not a permanent memory of facts.

**Check your understanding.** Does ‘stopped at the limit’ mean the model finished its sentence? No. It means a configured stopping rule was reached. A model can stop for other reasons too; inspect the reported reason.

## Fine-tuning a saved model

**Fine-tuning is more training that starts from weights a model already has.** Training a new model in this lab starts from small random weights. Fine-tuning copies a saved model's weights and keeps training them on new examples, with the same loss, gradients and optimiser steps as before. The starting point and the examples change; the calculation does not.

**In this lab the original stays as it was.** [Train → Fine-tune a saved model](http://127.0.0.1:8321/train/fine-tune) copies the saved step you choose into a new run, whose step 0 holds exactly those weights. The new run keeps the original tokeniser, so each token ID still names the same piece; characters its vocabulary lacks become its unknown ID. It starts a fresh AdamW optimiser and step counter and trains on the CPU. The original run and its saved steps do not change.

**Prose and replies are different goals.** This recipe practises predicting the next piece of your new prose. It does not teach a question-and-answer format. [Train → Fine-tune a chat model](http://127.0.0.1:8321/train/chat-tuning) is a separate lesson in which only the answer positions are scored and small LoRA adapter matrices are trained while the original weights stay fixed. It needs the Qwen3-0.6B training files, downloaded only when you ask.

**Your own chat examples.** [Train → Fine-tune → Own chat examples for Qwen](http://127.0.0.1:8321/train/fine-tune?origin=qwen) checks question-and-answer rows you write, shows each as the exact chat-template text with the prompt and the answer marked, and, where the owner has turned preparation on, the token IDs and the −100 labels that keep the prompt out of the loss, a short training, a comparison with the base on the held-back rows and the export to Ollama. Read [Your own chat examples for Qwen](own-qwen-examples.md).

**Try it.** In [Runs](http://127.0.0.1:8321/runs), open a saved GPT and choose **Fine-tune from step N** beside a checkpoint. Use **Preview new text** and read the unknown-piece count before you start. Afterwards, compare step 0 with a later step on the same held-back targets. Read [Fine-tune a saved lab model](fine-tune-your-model.md) and [Follow a chat model through a small update](chat-model-fine-tuning.md).

**Then grow its model tree.** On [Model tree](http://127.0.0.1:8321/model-tree), a finished fine-tune becomes the root of four more models made from the same base: an adapter (LoRA) trained on the same batches, that adapter merged into the base, an average of two fine-tunes, and 8-bit and 4-bit copies. Each is saved as a file and measured on the same held-back text, so you can see what each kind costs to store and what it does to the loss. Read [the model tree](concepts/model-tree.md) and [which tool runs which model](which-tool-runs-which-model.md).

**Check your understanding.** Does fine-tuning on your notes mean the model can now answer questions about them? No. This recipe measures next-token loss on held-back prose, and in one recorded CPU acceptance run four updates raised it slightly, from 2.0832 to 2.0862 nats per target. A lower loss alone does not show correct answers or instruction following.

## Build a real document assistant

Follow [Real-world AI systems](real-world/README.md) to build a small local
manual finder, then compare search, cited answers and tool lookups.

**Start with a task and a test.** For example: answer questions about a small collection of manuals and show the relevant passage. Write a few questions with expected supporting passages, plus questions the manuals cannot answer. This makes it possible to judge whether a change helps.

**The application flow.** A screen collects the question. Server code searches for relevant passages and constructs the model input from instructions, those passages and the question. A model server generates an answer. The application shows the answer and source links, handles failures and lets the user stop it. Retrieved text is input, not trusted instructions.

**Where Ollama fits.** Ollama can run an already-trained model and expose an API for another program to call. The model and tokeniser come together. You can build the application around that service without training a model from scratch. The tiny scratch model in this lab is for understanding the mechanics, not a substitute for a capable assistant.

**Where MCP fits.** Model Context Protocol is a way for an application to discover tools and call them with structured arguments. Outpost’s MCP tools read the areas it makes available, such as library passages. An application can offer those tool descriptions to a capable model, execute its requested tool calls, return the results and ask it to continue. Bound tool calls, handle errors and respect the source’s permissions.

**Training, retrieval and fine-tuning solve different problems.** Retrieval adds selected information to the current input without changing weights. Training from scratch learns new weights from an initial state. Fine-tuning updates an existing model with additional examples. Try improving source quality, retrieval and instructions before assuming a training job is necessary.

**Learn the notes or look them up?** In [Knowledge-base lab → Learn or look up](http://127.0.0.1:8321/knowledge/learn-or-look-up), the same seven questions about a team's notes are asked of a small model trained on the notes and of the same base model given the best-matching note in its input. Then one note changes, and you can see which one notices and what keeping each up to date costs. Read [Learn or look up](concepts/learn-or-look-up.md).

**Build it in small stages.** First send one question to an existing local model and display its reply. Then add a fixed passage. Then replace that fixed passage with search results. Add source links and tests for missing evidence. Only then add tool selection, conversation history and comparisons between models. Measure accuracy, response time, memory use and failures throughout.

**A model in a loop with tools.** An agent is ordinary code that calls a model again and again and runs the tools the model asks for. In the [Agents lab](http://127.0.0.1:8321/agents), run a fixed workflow, a tool-use loop, ReAct and plan-then-execute on the same task with an installed local model, read each run step by step, and open the context of any call to see that every request carries the whole conversation again. The second tab splits a task between a planner, parallel workers and a judge, and grades the judge against known answers. Read [Agents](concepts/agents.md).

**Workflows: code paths around a model.** Not every system built with a model is an agent. In a workflow the code fixes the steps and calls the model for one job at a time. In the [Agents lab's Workflows tab](http://127.0.0.1:8321/agents/workflows), run one call with the facts, prompt chaining with gates, routing, parallel sections and votes, an evaluator and optimiser, and a workflow that stops for your approval before it writes a file. Each is drawn as its steps with your run flowing through it, and one table compares them with the agents on the same task. Read [Agentic workflows](concepts/agentic-workflows.md), then [Designing an agentic workload](concepts/designing-an-agentic-workload.md). The **Durable steps** workflow saves a journal after every call: interrupt it, resume it, and see which steps were replayed and that its write happened once. [What runs this in real work](concepts/what-runs-this-in-real-work.md) maps each of these to the kinds of tool used at scale, and [Airflow and the lab's pipeline](airflow-pipeline.md) shows the training pipeline as a scheduled batch Dag.

**An agent that uses a browser.** In the [Agents lab's Browser agent tab](http://127.0.0.1:8321/agents/browser), give a goal on a small authored shop and watch the loop: the page as the model reads it, the one action it chooses, the host's verdict, and the outcome checked on the shop's own state rather than taken from the model's word. One page carries an instruction written to AI assistants, and placing an order stops for your approval. Read [Browser agents](concepts/browser-agents.md).

**What is available here today.** The lab can train, inspect and serve its own small text model. The [Outpost recorder](http://127.0.0.1:8321/recorder) runs a disposable copy of Outpost with a local Ollama model and records the exact requests Outpost sends to that model; the lab's own Chat does not call Outpost or its MCP tools, and enabling MCP on Outpost does not change that. The Map's [Engineering patterns](http://127.0.0.1:8321/map?view=patterns) tab lists the common patterns these systems are built from (held-back evaluation, retrieval, caching, batching, guardrails and others), marks each as running here, explained only or not in the lab yet, and links to the screen where each one runs. Read [engineering patterns](engineering-patterns.md).

**Check your understanding.** Does calling an MCP tool change the model’s weights? No. The returned information can be supplied as context for a response; that is not training.

## Other kinds of models and what comes next

**A model is not necessarily a chatbot.** A classifier predicts a category, such as the topic of a message. A regression model predicts a number, such as a future measurement. An embedding model produces a representation useful for comparison. Generative models produce outputs such as text, images or sound. Their inputs, objectives and evaluations differ.

**Some shared ideas.** Examples, numerical representations, adjustable parameters, objectives, optimisation, evaluation and inference recur across many models. A linear model can use only a small weighted calculation. A neural network combines many learned calculations. Not every AI system is a neural network, and not every model predicts the next text token.

**Image and audio models.** They need representations for pixels or sound rather than only text pieces. Some generate step by step, while diffusion models learn to reverse a noising process. Multimodal models combine different input or output types. Those mechanisms are not implemented or demonstrated by this text lab.

**A practical next experiment.** Follow [Standard tools outside the lab](standard-tools.md) to train and reload a small model on local files. Compare next-token predictions on held-back documents. The guide also shows how to adapt an existing checkpoint with its matching tokeniser. Later you can test a classifier with labelled examples, or try passage embeddings for search.

**The next level of understanding.** Work through vectors and matrices, probability, derivatives, numerical optimisation, dataset design and software testing. Reproduce a small result, explain its failure cases and measure a change. The code excerpts, NumPy examples and exercises in this repository are places to practise; the learning path is a foundation rather than a claim to cover all of AI.

**Check your understanding.** Which parts of the lab’s method transfer to a classifier? Preparing examples, defining an objective, training, evaluating and using the result. Generating one text token after another is specific to this model’s task.
