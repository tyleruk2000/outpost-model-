# Start from an encoder that has already been trained

The [scratch encoder lesson](embedding-training.md) starts with random weights.
A **pretrained model** starts with weights learned during an earlier training
process. You can use those saved weights to encode text, then measure whether
the resulting search helps with your questions.

**Why start here?** Learning useful patterns from a small private collection
alone is difficult. An existing encoder provides a starting calculation. Its
name and previous training do not establish that it retrieves the right
answers from your particular library. You still need your own checks.

```mermaid
flowchart TD
  accTitle: Existing weights are a starting point for an experiment
  accDescr: Verified existing weights and their matching tokeniser encode your fixed questions and passages. Measure their rankings before choosing whether adaptation is useful.
  W["Verified existing weights"] --> E["Encode fixed questions and passages"]
  T["Matching tokeniser and input rules"] --> E
  X["Fixed question and passage text"] --> E
  E --> R["Rank the passages"]
  G["Recorded relevance grades"] --> C["Check ranks and read the results"]
  R --> C
  C --> D["Keep this baseline before changing anything"]
```

## Keep three different things separate

| Thing | What it contains | What changes it? |
| --- | --- | --- |
| Model weights | The adjustable numbers used to calculate a representation. | Training updates. |
| Search library | The passages that may be returned, with their source locations. | Importing, editing or removing documents. |
| Stored passage vectors | The representations calculated for those particular passages. | Saving newly encoded vectors or removing stored ones. |

Encoding a new document calculates its vector. That operation does not update
the model's weights. Adapting the model changes the calculation, so you then
need to check the vectors and search results again.

**Try predicting this.** You add a new passage and save its vector without
training. Which of the three things changed? The library and its stored vectors
changed; the model weights stayed the same.

## The model and tokeniser must travel together

An ID selects a row in the model's learned token table. The matching tokeniser
defines which piece selects which row. A different tokeniser can assign the
same number to a different piece, so substituting one changes the input.

```mermaid
flowchart TD
  accTitle: A tokeniser defines how text selects a model's learned rows
  accDescr: Original text passes through the matching tokeniser. Its content IDs and special markers select learned rows, which the encoder transforms into one output row per retained position.
  X["Original text"] --> T["The model's matching tokeniser"]
  T --> I["Content IDs and required special markers"]
  I --> L["Look up the corresponding learned rows"]
  L --> E["Run the encoder layers"]
  E --> H["One output row per retained input position"]
```

A **special token** is a reserved piece used by a model's input format. Some
models use markers around the content. These markers select learned rows too.
The padding mask says which positions are real and which are padding. Padding
uses a special token too. A boundary marker can be marked as real even though
it is not an ordinary text piece. Whether it contributes to pooling is a
separate decision in the model's input recipe.

**Why inspect the pieces first?** A surprising result might begin before the
first layer. The selected normalisation, unknown pieces, markers or length
limit can change what the model receives. Keep the original text beside the
pieces so you can see that boundary.

### Where your own documents enter this process

The scratch lesson fits its character table on training text. When adapting
the imported encoder in this recipe, its original tokeniser stays fixed.
Your documents supply training examples and can change the learned weights;
they do not automatically add new pieces to that tokeniser's vocabulary.
Unfamiliar words must use the existing pieces or its unknown-token rule.

```mermaid
flowchart TD
  accTitle: The scratch route fits a vocabulary and starts with random weights
  accDescr: Training text fits a new character table. That text is then encoded with the table to make numbered examples. Separately initialise model weights with the matching number of vocabulary rows. Training uses both the numbered examples and these random starting weights.
  A["Scratch training text"] --> B["Fit a character table"]
  A --> C["Encode training examples"]
  B --> C
  B -. "sets the number of rows" .-> W["Random starting weights"]
  C --> G["Train the scratch model"]
  W --> G
```

```mermaid
flowchart TD
  accTitle: The pretrained route keeps token IDs and adapts copied weights
  accDescr: The verified pretrained package supplies a fixed tokeniser and a copy of learned weights. Encode your training text with that tokeniser. Adapt the copied weights using these numbered examples; the values in the token rows can change while their IDs keep the same correspondence.
  D["Verified pretrained package"] --> E["Fixed tokeniser"]
  X["Your training text"] --> F["Encode training examples"]
  E --> F
  D --> W["Copy of learned weights"]
  F --> H["Adapt the copied model"]
  W --> H
```

**Why keep the vocabulary fixed here?** Its rows already correspond to the
existing model's learned pieces. Expanding a vocabulary is a separate model
change: new IDs need compatible rows and their own training and checks.
This adaptation recipe changes weights while preserving that input contract.

## Follow the representation through the layers

In a Transformer encoder, each layer applies its own learned calculations to
the running rows. Attention
mixes information between permitted positions; a small neural network changes
each position's row. The next layer receives those changed rows and performs
another calculation.

```mermaid
flowchart TD
  accTitle: Later layers work on the representations made by earlier layers
  accDescr: Token, position and any input-type rows enter the first layer. Attention and a neural network change each position's row. Later layers repeat this with their own learned calculations before the final rows reach pooling.
  A["Token, position and any input-type rows"] --> B["First layer: attention and neural network"]
  B --> C["Changed row at every real position"]
  C --> D["Next layer: another set of learned calculations"]
  D --> E["Repeat for this model's remaining layers"]
  E --> F["Final rows ready for the selected pooling recipe"]
```

When interpreting a recorded layer trace, compare the same token position and
coordinate across layers. You are following one value in a changing representation. Its number
can change sign or magnitude. That coordinate is not automatically a named
fact or a human-readable topic.

An attention chart shows a recorded mixing calculation. Reading it can reveal
which positions were given larger mixing weights in that head. Establishing
the effect of changing text needs a measured comparison under the same
conditions. Attributing an effect to one head needs a corresponding
intervention on that head.

## Pooling is part of the deployed model's behaviour

The encoder returns one row per position. Search needs a representation to
compare for the whole input. The selected pooling and normalisation rules
define how those rows become that vector.

```mermaid
flowchart TD
  accTitle: The input recipe and pooling rules determine the final vector
  accDescr: Length handling and markers determine the encoder inputs before the encoder produces hidden rows. The mask and pooling recipe then determine which rows contribute and how they are combined or selected. Normalisation produces the final vector.
  R["Length handling and marker rules"] --> I["Actual encoder inputs"]
  I --> E["Run the encoder"]
  E --> H["Final hidden rows"]
  H --> P["Apply the specified pooling rule"]
  M["Real-position mask and pooling policy"] --> P
  P --> N["Apply the required normalisation"]
  N --> V["Final vector used for ranking"]
```

Two programs can load the same weights yet produce different vectors if one
omits markers from its mean or handles long inputs differently. Record the
whole recipe: input normalisation, tokeniser, length handling, masks, pooling
and final normalisation, as well as the weights.

**Why test the destination program?** Exporting a file only creates an artefact.
Running the intended search code establishes how that program actually reads
and uses it. Compare identical inputs and record numerical differences and
ranking changes. A matching file shape alone cannot establish matching search.

## Adapt the weights to a defined search task

Fine-tuning continues training from existing weights. For the passage-search
task, questions and relevance grades identify useful passages and reviewed
alternatives. A training objective turns their scores into a penalty; gradients
and the optimiser use that penalty to update parameters.

```mermaid
flowchart TD
  accTitle: Adapt a separate candidate and keep the original for comparison
  accDescr: Copy the verified starting weights. Score training questions and passages, calculate a penalty using known answers and reviewed alternatives, update the candidate and save its state. Compare the original and candidate on fixed evaluation inputs.
  B["Keep the original verified weights"] --> C["Make a separate candidate"]
  C --> S["Score eligible training questions and passages"]
  J["Known answers and reviewed alternatives"] --> P["Calculate the training penalty"]
  S --> P
  P --> U["Update the candidate's parameters"]
  U --> K["Save a complete training state"]
  K --> E["Compare original and candidate on fixed evaluation inputs"]
  B --> E
```

Full-weight adaptation lets the optimiser update the model's trainable
parameters that contribute to the objective. Some other methods train a
smaller set of extra parameters. Follow [fine-tuning and LoRA](standard-tools.md)
for that distinction and the outside-app language-model example.

**Why keep the original?** It is the control for your experiment. If you only
measure the candidate, you cannot tell whether adaptation helped. Use the same
questions, candidate passages, grades and scoring rules for both. Keep final
questions out of choices about training settings.

A lower training penalty is a result on the training examples. Check known
answers on other questions, individual regressions, missing labels and the
effect of any omitted long inputs. A candidate that worsens search is still
a useful measured result; it tells you that this recipe has not earned adoption.

## Rebuild passage vectors when the encoder changes

A query and passage need compatible representations. Keeping old stored
passage vectors while calculating query vectors with changed weights mixes
two versions of the calculation. The same number of coordinates does not establish
compatibility.

```mermaid
flowchart TD
  accTitle: Changed encoder weights require compatible passage and query vectors
  accDescr: The candidate encodes both the question and the passage library before their vectors are compared. Evaluate the original system separately with its own compatible vectors, then compare both systems on the same questions and grades.
  N["Candidate weights and matching input recipe"] --> Q["Encode the question with the candidate"]
  N --> P["Re-encode the fixed passage library with the candidate"]
  Q --> C["Compare compatible candidate vectors"]
  P --> C
  C --> E["Evaluate the candidate search results"]
  O["Original weights and original passage vectors"] --> B["Evaluate the original system separately"]
  B --> D["Compare both systems on the same questions and grades"]
  E --> D
```

**Why keep versions together?** A complete search experiment identifies the
model, input recipe, document versions and stored vectors. This makes it
possible to reproduce a result and to return to the earlier working system.
See [real-world search patterns](real-world/search.md) for the wider application
and [RAG](real-world/rag.md) for how selected passages reach a chat model.
