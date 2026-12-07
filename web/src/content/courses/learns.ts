/**
 * Course 2, "How a model learns": loss and ln V, one training step, gradient descent on
 * the person's own run, held-back text and overfitting, fine-tuning and adapters; the
 * build fine-tunes the person's model on new text and compares before and after on that
 * text's held-back part, through the model tree.
 *
 * Checked against: the loss (`server/modellab/model/gpt.py`, `F.cross_entropy`), the
 * training step, optimiser and evaluation (`server/modellab/training/loop.py`
 * `training_step`, `make_optimiser`, `estimate_loss`, `evaluate`), the schedule
 * (`server/modellab/training/schedule.py` `lr_at`), the short training run
 * (`server/modellab/training/routes.py` `start_training_lesson`), the dataset split
 * (`server/modellab/datasets/store.py` `VALIDATION_FRACTION`), the GPT form's field text
 * (`server/modellab/kinds/gpt_kind.py`), native fine-tuning
 * (`server/modellab/fine_tuning/native.py`, `docs/fine-tune-your-model.md`) and the model
 * tree (`docs/concepts/model-tree.md`, `server/modellab/model/lora.py`). Every number that
 * depends on the person's lab is computed from it; no measurement is quoted.
 */
import type { Course } from "./types";

/** Written for this lesson: new prose for a fine-tune, about a different subject from the built-in sample. */
const NEW_TEXT = `A dry summer in the vegetable plot

A long spell without rain is hard on a garden, but most of the damage comes from watering in the wrong way rather than from too little water. A quick sprinkle every evening wets the top of the soil and nothing more. The roots stay near the surface, where the sun dries them by noon, and the plants wilt a little more each day. A good soaking once or twice a week does far more good, because the water sinks deep and the roots follow it down.

Water in the early morning if you can. The soil is cool, less water is lost to the air, and the leaves dry quickly, which keeps mould away. Aim the can or the hose at the base of each plant, not at the leaves, and give each one long enough for the water to soak in before you move on. A plant that has been given a full can of water at its roots will stand a hot afternoon far better than one that has been sprayed lightly all over.

Cover the bare soil between the rows. Grass clippings, straw or old leaves, spread a few fingers deep, keep the sun off the ground and slow the drying. They also keep down the weeds, which would otherwise take water meant for the crops. Leave a small gap around each stem so that the cover does not rot against it.

Some crops need water at particular times more than at others. Beans and peas need it most when they flower and when the pods swell. Potatoes need it when the first tubers form, which is usually when the plants come into flower. Lettuce and spinach run quickly to seed in heat and dry soil, so sow them in a little shade and keep them moist. Onions and garlic, by contrast, should be left fairly dry once the bulbs are full, so that they keep well.

Collect what rain does fall. A water butt fixed to the downpipe of a shed or a house fills surprisingly fast in a single storm, and rain water is kinder to most plants than water from the tap. Keep a lid on the butt so that it does not fill with leaves or become a home for insects.

Finally, accept a little loss. In a very dry year it is better to keep a few rows well watered than to spread the water so thinly that nothing thrives. Choose the crops you care about most, look after them properly, and let the rest take their chance until the weather turns.`;

export const learnsCourse = {
  id: "how-a-model-learns",
  title: "How a model learns",
  summary: "What loss measures, what one training update does, how your own run went downhill, why some text is held back, and how fine-tuning and adapters change a model you already have.",
  canExplain: [
    "What a loss is for one prediction, −ln p, and why a model that knows nothing scores ln V.",
    "What one update does, in order: batch, forward pass, loss, backward pass, optimiser.",
    "What a gradient says about one weight, and why the learning rate warms up and then falls.",
    "Why the lab measures held-back text, and what a growing gap between training and validation loss can suggest.",
    "What fine-tuning keeps from the parent model and what it changes, and how an adapter, a merge and a quantised copy differ.",
    "How to compare a model before and after fine-tuning on the same held-back text, and what that comparison cannot show.",
  ],
  sections: [
    {
      id: "measuring-error",
      title: "Measuring how wrong a model is",
      lessons: [
        {
          id: "loss-and-ln-v",
          title: "Loss: one number for how wrong",
          summary: "The penalty for one prediction, the score of a model that knows nothing, and your own run's first loss.",
          minutes: 7,
          learningPath: "loss-and-evaluation",
          run: "scratch",
          steps: [
            {
              id: "have-run",
              title: "A run to read",
              text: [
                "This course reads your own training run. If you took “How a language model writes”, you already have one.",
              ],
              facts: ["training_lesson_steps"],
              exercise: {
                kind: "doit",
                task: "If the lab has no finished run yet, open the short training experiment and press Start short training run: 24 updates of a Tiny GPT on the CPU. Then check your lab here.",
                check: { name: "run_finished", params: { min_steps: 24 } },
                go: { href: "/train/lesson", label: "Open the short training experiment" },
                hint: "The short experiment needs a dataset and a tokeniser; its screen says what is missing and links to it.",
                afterwards: "The lessons that follow read your newest run trained from scratch: the newest finished run that is not a fine-tune.",
              },
            },
            {
              id: "your-penalty",
              title: "A penalty for each prediction",
              text: [
                "Training needs one number that says how wrong a prediction was. For one prediction it is −ln p: p is the chance the model gave the token that really came next, and ln is the natural logarithm.",
                "Below is the first batch your run trained on, scored by its random starting weights. Pick a token and work out the penalty for the token after it.",
              ],
              terms: [["natural logarithm", "Nat"]],
              widget: { kind: "first-batch", show: "pick" },
              exercise: {
                kind: "try",
                prompt: "Pick a position, then work out −ln p for it on a calculator and check it.",
                afterwards: "The smaller the chance a model gives what really came next, the larger its penalty; a chance of 1 would cost nothing. Pick another position and compare.",
              },
            },
            {
              id: "certain",
              title: "A perfect prediction",
              text: ["Now the other extreme."],
              exercise: {
                kind: "fill",
                prompt: "What is the penalty when the model gave the real next token a chance of 1?",
                answer: { kind: "number", value: 0, tolerance: 0 },
                why: "ln 1 is 0, so a prediction that gave all its chance to the right token costs nothing. Every smaller chance costs more than 0, so the penalty can never go below 0.",
                hint: "What is ln 1?",
              },
            },
            {
              id: "batch-mean",
              title: "One number for the whole batch",
              text: [
                "Here are the penalties of that same batch, position by position: every window of it, or the first four when it has more. Your run recorded one number, its loss, for this update.",
              ],
              terms: [["loss", "Loss"]],
              widget: { kind: "first-batch", show: "all" },
              exercise: {
                kind: "predict",
                prompt: "How do you think the recorded loss is made from these penalties?",
                reveal: { kind: "first-batch-loss" },
                options: [
                  { text: "Their average", right: true, why: "The loss of an update is the average penalty over every prediction in its batch (F.cross_entropy in server/modellab/model/gpt.py averages them)." },
                  { text: "Their sum", right: false, why: "A sum would grow with the batch: twice the windows, twice the loss. The lab averages, so batches of any size give comparable numbers." },
                  { text: "The largest of them", right: false, why: "One bad position would then decide the whole update. The lab averages every penalty instead." },
                ],
                afterwards: "Every loss in this course, at every update and every evaluation, is an average penalty like this one.",
                hint: "Would a batch twice the size give a loss twice as large?",
              },
            },
            {
              id: "ln-v",
              title: "The score of knowing nothing",
              text: [
                "A model that knows nothing gives each of its V tokens the same chance, 1 ÷ V. Its loss is then −ln(1 ÷ V), which is ln V.",
              ],
              terms: [["V", "Vocabulary"]],
              widget: { kind: "lab-facts" },
              exercise: {
                kind: "fill",
                prompt: "What is ln V for your tokeniser? Give it to two decimal places.",
                answer: { kind: "computed", compute: { kind: "ln-v" }, tolerance: 0.01 },
                why: "ln V is the loss of an even guess over your vocabulary. A run that ends above it has learned nothing that helps; below it, the model gives the real tokens more than an even share.",
                hint: "Your vocabulary size V is in the box above. Use a calculator's ln (natural log) key on it.",
              },
            },
            {
              id: "first-loss",
              title: "Where a run starts",
              text: [
                "A new run starts from small random weights, so its first chances are spread almost evenly over the vocabulary.",
              ],
              exercise: {
                kind: "predict",
                prompt: "What do you expect your run's loss was at its first update? Type a number.",
                reveal: { kind: "first-loss" },
                afterwards: "A run trained from random weights is expected to start close to ln V, because its first guesses are close to even. Training is what takes the loss below it.",
                hint: "Think of the number you worked out on the previous step.",
              },
            },
            {
              id: "chart",
              title: "Your run, falling",
              text: [
                "Here is your run as it trained. Lower is better.",
              ],
              widget: { kind: "loss" },
              exercise: {
                kind: "choose",
                prompt: "Your run's first points start close to the line marked ln V, and its later points are well below it. What does that show?",
                options: [
                  { text: "It started out guessing about evenly, and training taught it to give the real next tokens more than an even share", right: true, why: "Right. ln V is the loss of a guess that gives every token the same chance; every point below it is a model doing better than that." },
                  { text: "It reached the lowest loss a model can have", right: false, why: "No. The lowest possible loss is 0, a chance of 1 for every real token. ln V is where a model that knows nothing sits; your run is somewhere between." },
                  { text: "It got worse as it trained, because the line went down", right: false, why: "The other way round. Loss is a penalty, so lower is better: falling away from ln V means the model's chances for the real tokens grew." },
                ],
                hint: "ln V is the score of knowing nothing, and lower is better.",
              },
            },
            {
              id: "back-to-chance",
              title: "From a loss back to a chance",
              text: [
                "A loss can be turned back into a chance: e to the power of minus the loss. That is the typical chance the model gave the real next token, averaged as a geometric mean.",
              ],
              terms: [["geometric mean", "Geometric mean"]],
              exercise: {
                kind: "fill",
                prompt: "Take L, your run's latest validation loss. What is e to the power −L? Give a decimal.",
                answer: { kind: "computed", compute: { kind: "chance-from-val" }, tolerance: 0.001 },
                why: "Undoing the log turns an average penalty back into a chance per token. Compare it with 1 ÷ V, the chance of an even guess, to see how far training has moved.",
                hint: "The chart's legend on the previous step gives the latest validation loss L. Work out e to the power of −L on a calculator.",
              },
            },
          ],
        },
        {
          id: "one-training-step",
          title: "One training step",
          summary: "A batch, a forward pass, a loss, a backward pass and an optimiser update, in order.",
          minutes: 7,
          learningPath: "backpropagation-and-training",
          run: "scratch",
          steps: [
            {
              id: "batch",
              title: "Many predictions per update",
              text: [
                "Each update takes a batch: a few windows of training text. In every window, each position predicts the token that follows it, and the text says what that token really was.",
              ],
              terms: [["batch", "Batch"]],
              facts: ["training_lesson_batch_size", "tiny_context"],
              widget: {
                kind: "flow",
                label: "One batch, scored",
                steps: [
                  { visual: "text", label: "A few windows", detail: "Cut at random from the training text", why: "One batch for one update." },
                  { visual: "scores", label: "A prediction at every position", detail: "Each token predicts the one after it", why: "The text says what really came next." },
                  { visual: "compare", label: "One loss", detail: "The average penalty over every prediction", why: "One number for the update to make smaller." },
                ],
              },
              exercise: {
                kind: "fill",
                prompt: "The short training run uses batches of 4 windows of 64 tokens. How many next-token predictions does one update score?",
                answer: { kind: "number", value: 256, tolerance: 0 },
                why: "4 × 64 = 256. Every position of every window has a known next token, so the update's loss is the average of 256 penalties.",
                hint: "Multiply the windows by the tokens in each.",
              },
            },
            {
              id: "one-step",
              title: "One real update, part by part",
              text: [
                "Press the button to have the lab take one of your run's updates again, on a copy in memory, as training took it, and step through its parts: the batch, the loss and the gradients. Your run does not change.",
              ],
              widget: { kind: "one-update" },
              exercise: {
                kind: "predict",
                prompt: "Once the weights have moved, will the loss on the same batch be lower or higher than before?",
                reveal: { kind: "update-after" },
                options: [
                  { text: "Lower", right: true, why: "Lower loss is the aim, but AdamW uses earlier gradients as well as this batch's gradients, and weight decay also affects the update. A lower loss on this batch is not guaranteed; the measured numbers show what happened." },
                  { text: "Higher", right: false, why: "The loss can rise. AdamW's memory of earlier gradients and weight decay can move weights away from the direction this batch alone suggests; a large step can also overshoot. The before-and-after loss alone does not tell us the cause." },
                  { text: "The same", right: false, why: "The loss can stay the same even when weights change: different weights can produce the same loss, and small differences can disappear when the displayed number is rounded. Read the measured result." },
                ],
                afterwards: "In that one update the optimiser used the gradients to update the model's weights together; an individual weight need not change. Your run repeated this with each drawn batch.",
                hint: "Training aims to lower loss, but AdamW also uses earlier gradients and weight decay. Predict, then read what this update actually did.",
              },
            },
            {
              id: "order",
              title: "The parts of one update",
              text: ["Every update of your run did the same things, in the same order."],
              exercise: {
                kind: "order",
                prompt: "Put one update in order.",
                items: ["Take a batch of windows", "Forward pass: the model's chances", "Loss: the average penalty", "Backward pass: a gradient for every weight", "Optimiser: move every weight"],
                why: "This is server/modellab/training/loop.py: get_batch, then compute_gradients (the forward pass, the loss and loss.backward()), then update_weights (gradient clipping and the optimiser's step).",
                hint: "The model must predict before anything can be scored, and scored before anything can be corrected.",
              },
            },
            {
              id: "gradient",
              title: "What a gradient says",
              text: [
                "The backward pass works back through the calculation to find every weight's gradient: how a small change to that weight would change this batch's loss.",
              ],
              terms: [["backward pass", "Backpropagation"]],
              exercise: {
                kind: "choose",
                prompt: "A weight's gradient is positive. Raising that weight a little, on its own, would…",
                options: [
                  { text: "raise this batch's loss", right: true, why: "Right. A positive gradient means the loss goes up as the weight goes up, at least for a small change and for this batch." },
                  { text: "lower this batch's loss", right: false, why: "The other way round: that is what a negative gradient says." },
                  { text: "make the weight more important", right: false, why: "No. A gradient says nothing about importance, only which way a small change would move the loss." },
                ],
                hint: "Positive means the two move the same way.",
              },
            },
            {
              id: "downhill",
              title: "Moving downhill",
              text: [
                "So training moves each weight a little the other way. Repeating that, update after update, is gradient descent.",
                "Here is one real weight from the update you took in “One real update, part by part”, before it moved.",
              ],
              terms: [["gradient descent", "Gradient descent"]],
              widget: { kind: "update-weight" },
              exercise: {
                kind: "predict",
                prompt: "Which way do you expect this weight moved in the update?",
                reveal: { kind: "weight-moves" },
                options: [
                  { text: "Against its gradient: down if the gradient is positive, up if it is negative", right: true, why: "That is what gradient descent aims for: a positive gradient says lowering the weight lowers this batch's loss, a negative one says raising it does." },
                  { text: "With its gradient: up if the gradient is positive, down if it is negative", right: false, why: "That would raise this batch's loss: a positive gradient says the loss goes up with the weight." },
                  { text: "It stays where it is", right: false, why: "Only a gradient of 0 says no small change helps; this weight's gradient was the largest in the model." },
                ],
                afterwards: "Every weight in your model moved in the same update, each by its own running averages. Plain gradient descent would move each by the learning rate times its gradient; AdamW's steps are usually near the learning rate or below it.",
                hint: "A positive gradient means the loss rises as the weight rises.",
              },
            },
            {
              id: "learning-rate",
              title: "How big a step",
              text: [
                "The learning rate sets how far each update moves. A new run warms it up from 0 over its warm-up updates, then lets it fall along a curve to 0.1 of its peak by the last update.",
                "Here is the learning rate your own run used at every update, as it recorded it.",
              ],
              terms: [["learning rate", "Learning rate"]],
              facts: ["lr_final_fraction"],
              widget: { kind: "schedule", peak: false },
              exercise: {
                kind: "fill",
                prompt: "At which update was your run's learning rate highest?",
                answer: { kind: "computed", compute: { kind: "lr-peak-step" }, tolerance: 0 },
                why: "The warm-up climbs to the full rate at the last warm-up update, and the curve falls after it. Early gradients from random weights are large and inconsistent, so the schedule starts with small steps (server/modellab/training/schedule.py, lr_at).",
                hint: "Focus the chart and move along it with the arrow keys, or start from the warm-up setting written under it.",
              },
            },
            {
              id: "not-training",
              title: "Using a model is not training it",
              text: ["Training changes weights; using a model only reads them."],
              exercise: {
                kind: "choose",
                prompt: "Is chatting with your model another training step?",
                options: [
                  { text: "No: chat uses the saved weights and changes none of them", right: true, why: "Right. Chat runs the forward pass only. There is no loss, no backward pass and no optimiser step." },
                  { text: "Yes: every reply teaches it a little", right: false, why: "Not in this lab. Nothing is updated when the model writes; only a training run changes its weights." },
                ],
                hint: "Which parts of the update does writing need?",
              },
            },
          ],
        },
      ],
    },
    {
      id: "watching-training",
      title: "Watching training work",
      lessons: [
        {
          id: "descent-on-your-run",
          title: "Gradient descent on your run",
          summary: "Read your own run's falling loss, its evaluations, and how far below an even guess it ended.",
          minutes: 6,
          learningPath: "loss-and-evaluation",
          run: "scratch",
          steps: [
            {
              id: "noisy",
              title: "A bumpy way down",
              text: [
                "The faint line is the loss of each update's own batch. The lines with dots are evaluations, on training text and on held-back text.",
              ],
              widget: { kind: "loss" },
              exercise: {
                kind: "choose",
                prompt: "Why does the faint line jump up and down from one update to the next?",
                options: [
                  { text: "Each update is scored on its own batch of windows, and some batches are harder than others", right: true, why: "Right. The training loss of an update measures that update's batch only, so it bounces even while the trend falls." },
                  { text: "The weights are undone every other update", right: false, why: "No. Every update keeps the changes before it; the bumps come from the batches." },
                  { text: "The tokeniser changes as training goes on", right: false, why: "No. The tokeniser is fixed when the run starts and never changes." },
                ],
                hint: "Is every update scored on the same text?",
              },
            },
            {
              id: "evaluations",
              title: "A fair test, now and then",
              text: [
                "Every so often the lab stops to evaluate: it averages the loss over 20 batches of held-back text, without changing any weight.",
              ],
              facts: ["eval_batches"],
              terms: [["evaluate", "Evaluation"]],
              exercise: {
                kind: "choose",
                prompt: "Every evaluation of a run uses the same windows. Why?",
                options: [
                  { text: "So losses from different updates can be compared fairly", right: true, why: "Right. The evaluation draws its windows with the same seed every time (server/modellab/training/loop.py, estimate_loss), so a change in loss comes from the weights, not the text." },
                  { text: "Because the held-back text has only one window", right: false, why: "No. The held-back text has many windows; the lab chooses the same ones on purpose." },
                  { text: "To make evaluation faster", right: false, why: "No. Choosing the same windows costs the same as choosing new ones; the point is a fair comparison." },
                ],
                hint: "What would change if the test text changed every time?",
              },
            },
            {
              id: "below-ln-v",
              title: "Beating an even guess",
              text: ["Your run's first evaluation, at update 0, came before any training, so its losses sit close to ln V. What counts is how far training took them."],
              widget: { kind: "loss" },
              exercise: {
                kind: "fill",
                prompt: "At your run's latest evaluation, how far below ln V was its validation loss? Work out ln V minus that loss.",
                answer: { kind: "computed", compute: { kind: "ln-v-minus-val" }, tolerance: 0.01 },
                why: "That gap is what training bought on text the model never trained on: the larger it is, the more than an even share of its chance the model gave the real next tokens. A gap near 0 would mean it still guesses about evenly.",
                hint: "The chart's note gives ln V, and its legend the latest validation loss. Subtract the loss from ln V.",
              },
            },
            {
              id: "slowing",
              title: "Smaller steps near the end",
              text: ["After its warm-up, the learning rate falls along half a cosine curve to the end of training. Here is your run's."],
              widget: { kind: "schedule", peak: true },
              exercise: {
                kind: "choose",
                prompt: "Why let the learning rate fall towards the end?",
                options: [
                  { text: "Smaller steps let the weights settle into a low point instead of bouncing around it", right: true, why: "Right. That is the reason server/modellab/training/schedule.py gives: large steps make fast progress early, small ones let the weights settle." },
                  { text: "The model has stopped learning by then", right: false, why: "Not necessarily: the loss may still be falling. The rate falls because of the schedule, set before training starts." },
                  { text: "To finish training sooner", right: false, why: "No. The number of updates is fixed; smaller steps do not make them quicker." },
                ],
                hint: "Think of rolling a ball into a dip.",
              },
            },
            {
              id: "what-descent-does",
              title: "What gradient descent did to your run",
              text: ["Put together what one update does and what many updates did."],
              exercise: {
                kind: "several",
                prompt: "Which are true of your run's training?",
                options: [
                  { text: "Each update moved every weight using that update's gradients", right: true, why: "True. The optimiser moved every weight once per update, using this batch's gradient and, for AdamW, its running averages." },
                  { text: "Every update made the next batch's loss lower", right: false, why: "Not guaranteed. A step that helps one batch can hurt the next; only the trend over many updates falls." },
                  { text: "The weights it learned are kept in its saved checkpoints", right: true, why: "True. A checkpoint saves the weights at that update, which is what Explore and Chat open." },
                  { text: "Training changed the text of the dataset", right: false, why: "No. Training only reads the dataset; only the weights change." },
                ],
                hint: "Training changes weights and nothing else.",
              },
            },
          ],
        },
        {
          id: "held-back-text",
          title: "Overfitting and held-back text",
          summary: "Why the lab keeps text back, and what the gap between training and validation loss can suggest.",
          minutes: 6,
          learningPath: "data-training-and-validation",
          run: "scratch",
          steps: [
            {
              id: "split-counts",
              title: "Text the model never trains on",
              text: [
                "When the lab makes a dataset, it holds back the last tenth (0.1) of each document's text as validation text. Training never updates on it.",
                "Doing well on practised text could just mean remembering it; held-back text shows whether what the model learned carries over.",
              ],
              terms: [["validation", "Validation split"]],
              facts: ["validation_fraction"],
              widget: { kind: "dataset-size" },
              exercise: {
                kind: "predict",
                prompt: "How many of your dataset's characters do you expect the lab held back? Type a number.",
                reveal: { kind: "split-counts" },
                afterwards: "Every evaluation of your run measured its validation loss on that held-back part, which it never trained on.",
                hint: "A tenth of the characters in all, give or take where each document ends.",
              },
            },
            {
              id: "gap",
              title: "Two losses, one evaluation",
              text: [
                "Each evaluation measures both the training text and the held-back text, with the same weights.",
              ],
              widget: { kind: "loss" },
              exercise: {
                kind: "fill",
                prompt: "In your run's latest evaluation, what is the validation loss minus the training loss?",
                answer: { kind: "computed", compute: { kind: "val-train-gap" }, tolerance: 0.01 },
                why: "A gap above 0 means held-back text is harder for your model than the text it practised on. Watch how the gap changes over many evaluations, not one.",
                hint: "Read both latest values from the chart's legend and subtract. Your answer can be negative.",
              },
            },
            {
              id: "overfitting",
              title: "When the lines part",
              text: [
                "Here is a recorded run that trained for 1,500 updates on the built-in sample, far longer than the short run. Move the marker along its evaluations and watch the two losses.",
              ],
              terms: [["overfitting", "Overfitting"]],
              widget: { kind: "overfit" },
              exercise: {
                kind: "fill",
                prompt: "At which update was this run's validation loss lowest? After it, the training loss keeps falling while the validation loss rises: overfitting.",
                answer: { kind: "computed", compute: { kind: "recorded-lowest-val" }, tolerance: 0 },
                why: "After that evaluation the model keeps fitting its practice text without doing better on held-back text. One noisy evaluation cannot establish that; it is the trend over the later evaluations that shows it.",
                hint: "Move the marker until the validation number is at its smallest. The gap grows after it.",
              },
            },
            {
              id: "second-run",
              title: "A second run to compare",
              text: [
                "Comparing two runs shows what a setting does, as long as only that setting differs. The next steps set your two newest finished runs trained from scratch side by side.",
              ],
              exercise: {
                kind: "doit",
                task: "If your lab holds only one finished run trained from scratch, open A run of your own, choose the same dataset and tokeniser, change one setting (such as Training steps), start it, and check here when it has finished.",
                check: { name: "scratch_runs_finished", params: { min_count: 2 } },
                go: { href: "/train", label: "Open A run of your own" },
                hint: "If you took the build of “How a language model writes”, your lab already holds two: the short run and your own.",
                afterwards: "From here on, “your run” in this course is the newest of them.",
              },
            },
            {
              id: "two-runs",
              title: "Comparing two runs",
              text: ["Here are your two newest finished runs' settings, the ones that differ first."],
              widget: { kind: "two-runs", show: "settings" },
              exercise: {
                kind: "predict",
                prompt: "Which run do you expect ended with the lower validation loss?",
                reveal: { kind: "runs-lower" },
                options: [
                  { text: "Run A, the newer one", right: true, why: "The validation loss is measured on each run's held-back text, which it never trained on, so it shows whether what the run learned carries over, not only how well it fits its practice text." },
                  { text: "Run B, the older one", right: false, why: "More updates or a wider model can lower the validation loss, or lower only the training loss while the validation loss stalls or rises; only the measurement tells which happened." },
                  { text: "They end within 0.01 of each other", right: false, why: "A setting can make little difference. One pair of runs, each from one seed, cannot show a difference smaller than the variation between seeds." },
                ],
                afterwards: "Loss is an average penalty per token, so it depends on what a token is: compare runs that share a tokeniser and held-back text, and change one setting at a time.",
                hint: "Look at the settings that differ: which run had more updates or more room?",
              },
            },
            {
              id: "causes",
              title: "Learning the text by heart",
              text: [
                "Here are both runs' losses at every evaluation: dashed for training text, solid for held-back text.",
                "On a small dataset, some choices make learning it by heart more likely: the training loss keeps falling while the validation loss stops following it.",
              ],
              widget: { kind: "two-runs", show: "curves" },
              exercise: {
                kind: "several",
                prompt: "Which of these can lead a model to learn a small dataset by heart?",
                options: [
                  { text: "Training for many more updates", right: true, why: "Yes. The Training steps field says so: run too long on a small dataset and the model learns it by heart." },
                  { text: "A much wider model", right: true, why: "Yes. The Width field says a wide model learns a small dataset by heart." },
                  { text: "Holding back validation text", right: false, why: "No. Holding text back only measures; it changes nothing the model learns." },
                  { text: "A lower temperature when chatting", right: false, why: "No. Temperature changes how a token is picked when the model writes, after training." },
                ],
                hint: "Think about room to remember, and time to remember.",
              },
            },
            {
              id: "training-loss-scope",
              title: "What the training loss measures",
              text: ["The evaluation measures the training text too, on its own windows."],
              exercise: {
                kind: "choose",
                prompt: "An evaluation's training loss is measured on…",
                options: [
                  { text: "text the model trains on, in different windows from its batches", right: true, why: "Right. The lab uses another seed for the evaluation's windows, but they still come from the training text; only the validation loss measures text the model never saw." },
                  { text: "text the model has never seen", right: false, why: "That is the validation loss. The training loss comes from the text it practises on." },
                ],
                hint: "Training loss, training text.",
              },
            },
          ],
        },
      ],
    },
    {
      id: "changing-a-model",
      title: "Changing a model you have",
      lessons: [
        {
          id: "fine-tuning-and-adapters",
          title: "Fine-tuning and adapters",
          summary: "More training from saved weights, and the lighter ways of changing a model in the model tree.",
          minutes: 7,
          learningPath: "fine-tuning-a-saved-model",
          steps: [
            {
              id: "what-changes",
              title: "Training that starts from trained weights",
              text: [
                "Fine-tuning is more training that starts from weights a model already has, on new text, with the same loss, gradients and optimiser.",
                "In the lab, a fine-tune's step 0 is an exact copy of the parent's saved step. Here is a model that was fine-tuned this way.",
              ],
              terms: [["Fine-tuning", "Fine-tuning"]],
              widget: { kind: "lesson-tree", show: "model" },
              exercise: {
                kind: "predict",
                prompt: "How many of the model's numbers do you expect the full fine-tune changed?",
                reveal: { kind: "tree", ask: "changed" },
                options: [
                  { text: "All of them", right: true, why: "Every update moves every weight that has a gradient, so after many updates almost every number differs from the parent's." },
                  { text: "About half of them", right: false, why: "Nothing picks half: the optimiser moves every weight with a gradient at every update." },
                  { text: "Only the attention layers' numbers", right: false, why: "That is closer to what an adapter does, on the layers it is given. A full fine-tune trains every weight." },
                ],
                afterwards: "A full fine-tune is a whole new model, as large as its parent. The next steps are lighter ways of changing it.",
                hint: "Which weights does an update move?",
              },
            },
            {
              id: "same-tokeniser",
              title: "Same pieces, same numbers",
              text: ["The fine-tune encodes the new text with the parent's own tokeniser."],
              exercise: {
                kind: "choose",
                prompt: "Why keep the parent's tokeniser?",
                options: [
                  { text: "So each token ID still names the same piece, and the learned rows keep their meaning", right: true, why: "Right. The model's embedding rows were learned for the parent's IDs; a new tokeniser would give those rows the wrong pieces. Characters the vocabulary lacks become its unknown ID." },
                  { text: "Because fitting a tokeniser takes too long", right: false, why: "No. The reason is the meaning of the IDs, not the time." },
                ],
                hint: "What does an ID choose inside the model?",
              },
            },
            {
              id: "parent-unchanged",
              title: "The original stays as it was",
              text: ["The fine-tune is a new run with its own saved steps and a fresh optimiser."],
              exercise: {
                kind: "choose",
                prompt: "What happens to the parent run when you fine-tune it?",
                options: [
                  { text: "Nothing: its weights and saved steps do not change", right: true, why: "Right. Only the new run's copy is trained. You can still open the parent in Explore and Chat as it was." },
                  { text: "Its latest checkpoint is replaced by the fine-tune", right: false, why: "No. The fine-tune writes its own saved steps in its own run." },
                ],
                hint: "Fine-tuning works on a copy.",
              },
            },
            {
              id: "adapter",
              title: "An adapter: learn the change, small",
              text: [
                "An adapter (LoRA) keeps a weight matrix frozen and learns its change as the product of two thin matrices, B A. Their rank r is much smaller than the matrix.",
                "Here is an adapter's change to one real layer, with the layer's shape and r.",
              ],
              terms: [["adapter", "Adapter"], ["rank", "Matrix rank"]],
              widget: { kind: "lesson-tree", show: "layer" },
              exercise: {
                kind: "fill",
                prompt: "B is outputs × r and A is r × inputs, so together they hold r × (inputs + outputs) numbers. How many is that for this layer?",
                answer: { kind: "computed", compute: { kind: "adapter-numbers" }, tolerance: 0 },
                why: "The whole matrix holds outputs × inputs numbers; B and A hold far fewer, and their product can only point its change in r independent directions, as the picture's singular values show.",
                hint: "Add the layer's inputs and outputs, then multiply by r.",
              },
            },
            {
              id: "merge-loss",
              title: "Folding the adapter in",
              text: [
                "W0 + B A is an ordinary matrix of the same shape as W0, so the adapter can be added into the base once, giving one model that runs without it.",
              ],
              terms: [["added into the base", "Merged adapter"]],
              widget: { kind: "lesson-tree", show: "model" },
              exercise: {
                kind: "predict",
                prompt: "Compared with the base and adapter run together, what do you expect the merged model scores on the same held-back text?",
                reveal: { kind: "tree", ask: "merge" },
                options: [
                  { text: "The same, up to rounding", right: true, why: "Adding B A into W0 once gives the same sums as adding it at every run, apart from rounding in the last digits." },
                  { text: "Higher: merging loses some of what the adapter learned", right: false, why: "Nothing is dropped: every number of B A is added into the base." },
                  { text: "Lower: merging adds to what it learned", right: false, why: "Merging learns nothing; it only adds the change the adapter already learned." },
                ],
                afterwards: "A merged model is as large as the base, but needs no adapter file to run.",
                hint: "Is (W0 + B A) x the same as W0 x + B A x?",
              },
            },
            {
              id: "quantise-size",
              title: "Fewer bits per weight",
              text: [
                "Quantising stores each weight in fewer bits: the lab's 8-bit copy divides each row's range into 255 steps, the 4-bit copy into 15. It saves disk space only: the numbers are turned back into 32-bit weights before the model runs.",
              ],
              terms: [["Quantising", "Affine quantisation"]],
              widget: { kind: "lesson-tree", show: "model" },
              exercise: {
                kind: "predict",
                prompt: "The merged model stores each weight in 32 bits. What size do you expect the 4-bit copy's file to be, as a percentage of the merged model's? Type a number.",
                reveal: { kind: "tree", ask: "quant" },
                afterwards: "Each weight comes back as the nearest of its row's steps, so a quantised copy's scores can differ a little from the model it was made from.",
                hint: "4 bits is an eighth of 32. Is a weight the only thing in the file?",
              },
            },
            {
              id: "lowest",
              title: "One base, many models",
              text: [
                "The Model tree screen grows several models from one finished fine-tune: an adapter trained on the same batches, the adapter merged in, the average of the two fine-tunes, and 8-bit and 4-bit copies. It measures each on the same held-back text.",
              ],
              terms: [["Model tree", "Model tree"]],
              widget: { kind: "lesson-tree", show: "model" },
              exercise: {
                kind: "predict",
                prompt: "Which model do you expect has the lowest held-back loss?",
                reveal: { kind: "tree", ask: "lowest" },
                options: [
                  { text: "The full fine-tune", right: true, why: "It trained every weight on the new text, so it has the most room to fit it; that usually shows on held-back text too, but only the measurement says." },
                  { text: "The adapter", right: false, why: "An adapter moves far fewer numbers; with the same updates it can match a full fine-tune, or learn less, as the measurement shows." },
                  { text: "The average of the two fine-tunes", right: false, why: "An average sits between its parents' weights; whether it scores between them too is what the tree measures." },
                ],
                afterwards: "Every model in the tree keeps the parent's tokeniser, so every ID keeps its meaning and their losses are like for like.",
                hint: "Which model changed the most numbers on the new text?",
              },
            },
          ],
        },
      ],
    },
    {
      id: "build",
      title: "Build",
      lessons: [
        {
          id: "build-fine-tune",
          title: "Build: fine-tune and compare on held-back text",
          summary: "Fine-tune your model on new text, then compare it before and after on that text's held-back part.",
          minutes: 15,
          build: true,
          makes: "a second dataset, a fine-tune and a model tree",
          learningPath: "fine-tuning-a-saved-model",
          steps: [
            {
              id: "checklist",
              title: "What you start from",
              text: ["Each line is checked against your lab now."],
              widget: {
                kind: "checklist",
                items: [
                  { label: "A dataset", check: { name: "dataset_ready", params: {} }, go: { href: "/datasets?new=sample", label: "Make one" } },
                  { label: "A finished run of at least 24 updates, to fine-tune", check: { name: "run_finished", params: { min_steps: 24 } }, go: { href: "/train/lesson", label: "Train one" } },
                ],
              },
            },
            {
              id: "new-text",
              title: "New text",
              text: [
                "A fine-tune needs a different dataset from its parent's. Here is some new prose, written for this lesson, about a different subject from the built-in sample.",
              ],
              widget: { kind: "paste-text", title: "A dry summer in the vegetable plot", text: NEW_TEXT },
              exercise: {
                kind: "doit",
                task: "Copy the text. On Datasets press New dataset, choose Source type Paste text, add a Title, paste into Text and press Add source. Then name the dataset and press Make dataset.",
                check: { name: "datasets_ready", params: { min_count: 2 } },
                fresh: true,
                go: { href: "/datasets", label: "Open Datasets" },
                hint: "If copying is blocked, open the text above, select it all and copy it by hand.",
                afterwards: "The lab cut the text in two: the last tenth is held back, and the build compares on that part.",
              },
            },
            {
              id: "fine-tune",
              title: "Fine-tune your model",
              text: ["Now train a copy of your model on the new text."],
              terms: [["Fine-tune", "Fine-tuning"]],
              exercise: {
                kind: "doit",
                task: "On Fine-tune a saved model, choose your run, its latest saved step and the new dataset, press Preview new text, leave Updates at 25 and press Start new learning run. Come back when it has finished.",
                check: { name: "fine_tune_finished", params: { min_steps: 25 } },
                fresh: true,
                go: { href: "/train/fine-tune", label: "Open Fine-tune a saved model" },
                hint: "The preview counts unknown pieces: characters the parent's tokeniser never saw. A byte-pair tokeniser has none.",
                afterwards: "The fine-tune saved step 0, the parent's weights, and step 25, after its updates.",
              },
            },
            {
              id: "grow",
              title: "Grow the model tree",
              text: [
                "The model tree measures the base (the fine-tune's step 0) and the fine-tune on the same held-back windows of the new text, and grows an adapter, a merge, an average and quantised copies beside them.",
              ],
              exercise: {
                kind: "doit",
                task: "On Model tree, choose your fine-tune, keep the adapter's rank at 4 and press Grow the tree. Come back when it is saved.",
                check: { name: "model_tree_ready", params: {} },
                fresh: true,
                go: { href: "/model-tree", label: "Open Model tree" },
                hint: "Model tree offers only finished fine-tunes: yours appears there once its last update is saved.",
                afterwards: "Every model in your tree now has a loss on the same held-back text.",
              },
            },
            {
              id: "compare",
              title: "Before and after",
              text: ["Here is every model in your newest tree, scored on the new text's held-back part."],
              widget: { kind: "tree" },
              exercise: {
                kind: "choose",
                prompt: "What does the base's loss measure?",
                options: [
                  { text: "Your model before fine-tuning, on the new text's held-back part", right: true, why: "Right. The base is the fine-tune's step 0, the parent's weights. Set beside the full fine-tune, it is before and after on the same text." },
                  { text: "Your model on the built-in sample", right: false, why: "No. Every model in the tree is measured on the fine-tune's dataset, your new text." },
                  { text: "The best any model could do", right: false, why: "No. It is one model's score; the best possible loss is 0." },
                ],
                hint: "The base is step 0 of the fine-tune.",
              },
            },
            {
              id: "what-it-shows",
              title: "What the numbers show",
              text: ["Read your tree's numbers as a measurement, not a verdict."],
              exercise: {
                kind: "several",
                prompt: "Which can you say from your tree's held-back losses?",
                options: [
                  { text: "Whether fine-tuning raised or lowered the loss on this held-back text", right: true, why: "Yes: compare the base with the full fine-tune. Either can happen; the guide records a run where four updates raised it slightly." },
                  { text: "Which of the tree's models gave the real next tokens most chance on this text", right: true, why: "Yes: the lowest held-back loss." },
                  { text: "Whether the model can now answer questions about the text", right: false, why: "No. Loss measures next-token prediction on prose; it does not show correct answers or following instructions." },
                  { text: "How the same steps would work on a large model", right: false, why: "No. One small model on one CPU says what the operations do, not how they behave at scale." },
                ],
                hint: "Loss is next-token prediction on this text, nothing more.",
              },
            },
            {
              id: "done",
              title: "What you can now explain",
              text: [
                "You measured a model's error, followed it down as it trained, kept text back to test it, and changed a trained model and measured the change. After this check, the end of the lesson lists what you can now explain.",
              ],
              exercise: {
                kind: "choose",
                prompt: "Your fine-tune has a lower held-back loss than its base. Is it better at everything?",
                options: [
                  { text: "No: it predicts this kind of text better, measured on this held-back part", right: true, why: "Right. A loss is a measurement of one task on one text. Anything else needs its own test." },
                  { text: "Yes: a lower loss means a better model", right: false, why: "Only for the task and text it was measured on. On the built-in sample, it may well have got worse." },
                ],
                hint: "What text was it measured on?",
              },
            },
          ],
        },
      ],
    },
  ],
} as const satisfies Course;
