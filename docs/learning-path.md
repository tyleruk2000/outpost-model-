# Learning AI by making and inspecting a small model

Use this guide inside the lab through Learning path. You can read it without running an experiment. The diagrams in the app show the same sequence as the text. The examples labelled illustrative are teaching examples, not measurements from your model.

## Start here

**What is AI?** Artificial intelligence is a broad name for systems that perform tasks such as recognising images, predicting values or generating language. Machine learning is one approach: a program learns useful patterns from examples rather than having every rule written by a person. A model is the resulting calculation together with its learned numbers.

**What this lab teaches.** You will make a small language model: a model that predicts the next piece of text. You can follow the examples it practises on, watch its prediction errors change, then inspect the calculations behind a reply. The model is intentionally small enough to examine. Expect fragments and nonsense, not a knowledgeable assistant.

**The journey.** Datasets collects text. Tokenisers turns it into numbered pieces. Train starts an experiment that adjusts a model. Runs records the experiment and saves versions of the model. Explore opens a saved version. Chat uses one to produce text. You can revisit any step.

**Try this first.** In Datasets, choose New dataset → Source type: Built-in sample → Add source. Give it a name and press Make dataset. Open the new row and read where the text came from. You have prepared examples; you have not trained a model yet.

**Check your understanding.** Does importing a book teach a model the contents? No: importing prepares data. Training is a later process. Searching a book for passages is another operation again.

## Data, training and validation

**A dataset is a collection of examples.** In this lab they are text. A source is where the text came from: a local file, a bundled sample or a remote collection you chose. The lab reads the source, extracts text, applies selected cleaning steps, separates practice and checking text, and saves the result. The dataset’s recorded sources and Pipeline view show the evidence available for that build.

**Training means practice.** The model sees part of the training text and guesses the next piece. The actual next piece supplies the answer to check against. This gives many practice questions without a person writing a separate answer for each one.

**Validation means checking without learning from that check.** The validation text is held back from the weight updates. The lab periodically measures prediction error on it. Normally the final tenth of each document is held back, but imported data can preserve a different split: read the recorded rule rather than assuming every dataset is 90/10.

**Why separate them?** A model could get very good at the exact passages it practises on without doing as well on other passages. The two measurements help you notice that. Repeated content can still appear in both parts, so the split is not proof of completely unfamiliar material. In real projects, prevent related examples leaking across splits and keep a separate final test set for the last evaluation.

**Try it.** Open your dataset. Read the preview and the two character totals. A character is a letter, punctuation mark, space or other text character; it is a measure of text length, not intelligence. Check skipped files too: the prepared dataset might not contain everything you selected.

**Build it yourself.** Write a reader for one format first. Keep the source name beside the extracted text, define and record the split rule, save the prepared examples and inspect them before training. Add formats and cleaning only when you can verify their output. The lab’s dataset reader and split code are shown in the page’s explanations.

**Check your understanding.** Which measurement changes the weights: training or validation? Training. Validation reports a check; choosing settings after looking at validation results can still influence the wider experiment.

## Text and tokenisation

**A token is a piece of text represented by a number.** A tokeniser is the program that chooses the pieces and translates between text and token IDs. A vocabulary is its list of known pieces. An ID is a label, not a score or meaning.

**Character example.** A character tokeniser splits `cat` into `c`, `a`, `t`. If an illustrative vocabulary labels them 4, 2 and 9, the encoded sequence is `[4, 2, 9]`. Your tokeniser has its own actual IDs. Repeating `c` repeats its ID. Spaces and punctuation are pieces too.

**Byte-pair encoding, or BPE.** This lab starts with the bytes used to store text and repeatedly joins frequent neighbouring pieces. Common text can become longer tokens. A word is not guaranteed to be one token. A non-English character can span several byte tokens. Decode the sequence together to recover the text.

**Try it.** Make a Character tokeniser for your dataset. Open it and edit the Try it text. Select a token and compare the displayed character with its ID. Later make a Byte-pair tokeniser for the same dataset and compare the number of pieces for the same sentence. The merge replay shows how its pieces were joined.

**Build it yourself.** A character tokeniser needs a text-to-ID lookup and the reverse lookup. Save the mapping with the model. For an existing model, use its matching tokeniser: swapping mappings would give learned numbers the wrong labels. The lab’s `server/modellab/tokenisers/char.py` implements the character version.

**Check your understanding.** Does 100 tokens mean 100 words? No. In a character model it is roughly 100 characters; in other tokenisers a token may be part of a word, a whole word or something else.

## Embeddings

**An embedding is a list of numbers used to represent something.** Here, each token ID selects one row of a learned table. That row is a vector: an ordered list of numbers the rest of the model can calculate with. Its width is the number of entries in the list.

**Illustrative example.** ID 4 might select `[0.2, -0.7, 0.1]`. ID 9 selects a different row. These coordinates do not have fixed human labels such as animal, positive or important. Training changes them to help with the prediction task.

**Why this step exists.** Token IDs alone only distinguish pieces. Learned vectors give the model adjustable representations it can combine. Position information can also tell it where pieces appear, because word order matters.

**Try it.** After training, open Explore → Embeddings. Select two tokens and compare their rows. A map may project a wide vector into two visible coordinates; that picture loses information. Nearby points in the picture are not proof of identical meanings.

**Build it yourself.** Create a table with one row per vocabulary item and one column per chosen width. Select rows by token ID and include the table in training. Whole-document search needs representations for passages or documents and a way to compare them with a query. This token table alone is not a document search system.

**Check your understanding.** Is an embedding the token’s ID? No. The ID chooses a row; the embedding is the row of learned numbers.

## Neurons and neural networks

**A neuron is a small calculation.** It multiplies inputs by adjustable weights, adds them together and adds a bias, another adjustable number. A nonlinear function then changes that result. Nonlinear means it cannot be described by one straight line for every input.

**Illustrative example.** With one input `x = 2`, weight `w = 0.5` and bias `b = 0.1`, the weighted sum is `x × w + b = 1.1`. A simple function called ReLU keeps positive numbers and replaces negative ones with zero. The interactive example in this lesson uses ReLU to make the arithmetic visible; this lab’s GPT uses GELU, a different function.

**A network combines many such calculations.** A layer groups calculations together. Later layers take earlier results as inputs. The weights are parameters: numbers that training can adjust. More parameters allow more adjustable behaviour but also need storage, computation and suitable examples.

**Try it.** Change the weight and bias in the toy neuron below. Predict the output before editing a number. Then open Explore → Neurons on a saved model to see measured behaviour in its larger feed-forward calculations.

**Build it yourself.** Start with arrays, multiplication, addition and a nonlinear function. Connect several outputs to the next layer. The next lessons explain how to measure errors and update these weights. A framework such as PyTorch supplies array operations and derivatives; your model code chooses how to combine them.

**Check your understanding.** Is a neuron a miniature person deciding what a sentence means? No. It is a calculation. Patterns in its activity can be studied, but a suggestive example does not establish one permanent human meaning.

## Attention and the transformer

**Attention lets one position combine information from other positions.** For the next-token task, a position normally uses itself and earlier positions. A causal mask blocks later positions during training so the model cannot read the answer it is supposed to predict.

**How it works.** The model makes three learned transformations of each token’s numbers: a query, a key and a value. Comparing a query with keys gives scores. Turning those scores into weights lets it take a weighted mixture of the values. Each head is one such learned mixing calculation; several heads can mix information differently.

**A transformer block combines attention and a feed-forward calculation.** The feed-forward part transforms each position’s numbers. Residual connections add a block’s contribution back to the running representation rather than replacing it. Normalisation controls the scale of values used in these calculations. Several blocks repeat this process.

**Try it.** In Explore → Attention, select a position, layer and head. Look along that position’s row. A larger weight means more contribution to that head’s mixture, not that the model consciously focused on a word. With the usual causal mask, later positions are blocked. Experimental models can deliberately remove that mask, so inspect the settings.

**Build it yourself.** Follow the query, key and value shapes in `server/modellab/model/gpt.py`. Check which dimension represents positions and which represents features before multiplying arrays. The lab’s runnable NumPy examples let you practise these operations without training a complete model.

**Check your understanding.** Does the attention picture explain every reason for a reply? No. It shows one calculation; other heads, layers and later transformations also contribute.

## Loss and evaluation

**Loss is a numerical penalty for a prediction.** For this model, the true next token is known from the example. The loss is larger when the model gives that token a smaller probability. The lab averages this penalty over the positions it evaluates. Lower loss is better prediction on those measured examples.

**Illustrative arithmetic.** For one position the penalty is `-ln(p)`, where `p` is the probability given to the actual next token and `ln` is the natural logarithm. If that chance is 0.5, the penalty is about 0.69. If it is 0.1, the penalty is about 2.30. These are illustrative calculations, not results from your run.

**Read the chart.** The horizontal axis is training step: how many updates have happened. The vertical axis is loss. Training loss checks practice material; validation loss checks the held-back part. A falling training line alongside a rising validation line can suggest overfitting: fitting the practice examples without improving the held-back check. One noisy measurement cannot establish the cause.

**Try it.** Open a run and compare early and late chart points with Samples from similar steps. Do patterns in the text change as the error changes? Keep your observation separate from your explanation: ‘more spaces appeared’ is observable; ‘the model understands grammar’ requires much stronger evidence.

**Build it yourself.** Save evaluation settings and data identity with each measurement. Compare like with like. Different tokenisers change the prediction task and the units behind token-level loss, so their raw losses are not automatically comparable. A useful assistant also needs checks for factual accuracy, source use, task success and failure behaviour.

**Check your understanding.** Does low loss mean a statement is true? No. It measures next-token prediction on specified text, not truth in general.

## Backpropagation and training

**Training changes weights to reduce error.** A forward pass makes predictions. A loss calculation measures error. Backpropagation works backwards through the calculation to find gradients: how a small change to each weight would affect the loss locally. An optimiser uses those gradients to choose updates.

**Illustrative update.** In simple gradient descent, `new weight = old weight - learning rate × gradient`. With a weight of 0.5, gradient of 0.2 and learning rate of 0.1, the new weight is 0.48. This lab uses AdamW, which also keeps running statistics and applies weight decay; its exact update is more involved than this introductory rule.

**A batch is a group of examples used for one update.** A step is that update. The learning rate sets the update scale. Too large a rate can make learning unstable; too small can make progress slow. A checkpoint saves weights and information needed to continue training later.

**Try it.** Start with the Tiny preset and leave other settings unchanged. Watch Runs. Later use a guided experiment that changes one setting, or open One step on a suitable saved run to follow a real update. The page explains when a recalculation can differ from what the original run recorded.

**Build it yourself.** The loop is: load a batch, compute predictions, compute loss, calculate gradients, update weights, clear old gradients and repeat. Periodically evaluate without weight updates and save a checkpoint. Read `server/modellab/training/loop.py` alongside a run’s measurements.

**Check your understanding.** Is chatting another training step? Not in this lab. Chat uses the saved weights; training changes them.

## CPUs, GPUs and memory

**A CPU and a GPU are processors.** A CPU handles many kinds of work. A GPU can perform many similar numerical operations in parallel. Neural networks contain large array calculations, which can suit a GPU. Sending data and starting work also takes time, so tiny models can run faster on a CPU.

**Memory holds the working data.** Training needs weights, intermediate calculation results, gradients and optimiser state. Larger batches, longer sequences and larger models can increase memory use. Disk storage holds datasets and saved checkpoints; disk space and working memory are different limits.

**On this lab’s supported devices.** CPU means the computer’s general processor. MPS is the PyTorch path for supported Apple GPUs. CUDA is the path for supported NVIDIA GPUs. Available devices are detected by this installation. A displayed capability is not proof that every model configuration has been tested on it.

**Try it.** Read the estimated size and device on Train before starting. Compare recorded speed and memory on Runs. If you compare devices, use the same model and settings and account for other work on the computer. A larger number of tokens per second means faster processing, not better predictions.

**Build it yourself.** Start on one device. Measure where time is spent: reading data, transferring it, computing, evaluating or saving. Move work only when a measurement shows a reason. Ensure data and model arrays are on compatible devices; handle out-of-memory failures without corrupting saved results.

**Check your understanding.** Does a GPU make a model more accurate automatically? No. It can change how fast calculations run; model quality still depends on the data, model, training and evaluation.

## Inference and generation

**Inference means using a trained model.** For text generation, it reads a prompt and calculates next-token scores, called logits. Softmax converts scores into probabilities that add to one. A sampling rule chooses a token; that token is appended and the process repeats.

**Temperature changes how concentrated the probabilities are.** Lower positive values usually emphasise the highest-scoring choices; higher ones spread probability more widely. At temperature zero this lab takes a highest-scoring token. Top-k restricts selection to the k highest-scoring candidates. These settings do not add knowledge or train the model.

**Context is what the model can read for this prediction.** It has a finite window of token positions. That input limit is different from the reply budget, which limits how many new tokens a request may generate. A budget prevents an endless local computation when a model never produces a stop condition. The UI should name the actual reason it stopped.

**Try it.** In Explore → Step through, watch one token at a time. Compare the candidate probabilities with the token chosen. In Chat, compare two replies at different temperatures while keeping the saved model and prompt the same. A random choice can differ even without changing settings unless the random state is controlled.

**Build it yourself.** Load matching weights and tokeniser, encode the prompt, run the model, sample a token and decode the growing sequence. Check cancellation, errors and stop conditions. A key-value cache can reuse certain earlier attention calculations during generation; it is not a permanent memory of facts.

**Check your understanding.** Does ‘stopped at the limit’ mean the model finished its sentence? No. It means a configured stopping rule was reached. A model can stop for other reasons too; inspect the reported reason.

## Build a real document assistant

**Start with a task and a test.** For example: answer questions about a small collection of manuals and show the relevant passage. Write a few questions with expected supporting passages, plus questions the manuals cannot answer. This makes it possible to judge whether a change helps.

**The application flow.** A screen collects the question. Server code searches for relevant passages and constructs the model input from instructions, those passages and the question. A model server generates an answer. The application shows the answer and source links, handles failures and lets the user stop it. Retrieved text is input, not trusted instructions.

**Where Ollama fits.** Ollama can run an already-trained model and expose an API for another program to call. The model and tokeniser come together. You can build the application around that service without training a model from scratch. The tiny scratch model in this lab is for understanding the mechanics, not a substitute for a capable assistant.

**Where MCP fits.** Model Context Protocol is a way for an application to discover tools and call them with structured arguments. Outpost’s MCP tools read the areas it makes available, such as library passages. An application can offer those tool descriptions to a capable model, execute its requested tool calls, return the results and ask it to continue. Bound tool calls, handle errors and respect the source’s permissions.

**Training, retrieval and fine-tuning solve different problems.** Retrieval adds selected information to the current input without changing weights. Training from scratch learns new weights from an initial state. Fine-tuning updates an existing model with additional examples. Try improving source quality, retrieval and instructions before assuming a training job is necessary.

**Build it in small stages.** First send one question to an existing local model and display its reply. Then add a fixed passage. Then replace that fixed passage with search results. Add source links and tests for missing evidence. Only then add tool selection, conversation history and comparisons between models. Measure accuracy, response time, memory use and failures throughout.

**What is available here today.** The lab can train, inspect and serve its own small text model. The Outpost URL/MCP chat integration is separate unfinished work. The Map page distinguishes implemented parts from planned ones. Enabling MCP on Outpost alone does not connect this Chat to it.

**Check your understanding.** Does calling an MCP tool change the model’s weights? No. The returned information can be supplied as context for a response; that is not training.

## Other kinds of models and what comes next

**A model is not necessarily a chatbot.** A classifier predicts a category, such as the topic of a message. A regression model predicts a number, such as a future measurement. An embedding model produces a representation useful for comparison. Generative models produce outputs such as text, images or sound. Their inputs, objectives and evaluations differ.

**Some shared ideas.** Examples, numerical representations, adjustable parameters, objectives, optimisation, evaluation and inference recur across many models. A linear model can use only a small weighted calculation. A neural network combines many learned calculations. Not every AI system is a neural network, and not every model predicts the next text token.

**Image and audio models.** They need representations for pixels or sound rather than only text pieces. Some generate step by step, while diffusion models learn to reverse a noising process. Multimodal models combine different input or output types. Those mechanisms are not implemented or demonstrated by this text lab.

**A practical next experiment.** Once the text flow is clear, build a small classifier with labelled examples, a held-out evaluation and an error review. Then try passage embeddings and search. Compare a simple baseline with a more complex model. A baseline is a reference system that makes improvement measurable.

**The next level of understanding.** Work through vectors and matrices, probability, derivatives, numerical optimisation, dataset design and software testing. Reproduce a small result, explain its failure cases and measure a change. The code excerpts, NumPy examples and exercises in this repository are places to practise; the learning path is a foundation rather than a claim to cover all of AI.

**Check your understanding.** Which parts of the lab’s method transfer to a classifier? Preparing examples, defining an objective, training, evaluating and using the result. Generating one text token after another is specific to this model’s task.
