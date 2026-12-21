/**
 * CLIPSeg's example, the one the lab runs: the docstring of
 * `CLIPSegForImageSegmentation.forward`, transformers v4.57.6,
 * `src/transformers/models/clipseg/modeling_clipseg.py` lines 1251 to 1269, explained a
 * line at a time. Every claim was checked against the file and lines named in its
 * `source` (the transformers tag, torch 2.15.0, or the model's own files at revision
 * 999e0328), or against `examples/hub_models/clipseg_segment.py` for what the lab does.
 */
import verbatim from "../../../../examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt?raw";
import { displayLines, type ExplainedLine, type PinnedExample } from "./displayLines";

const FIRST_LINE = 1251;

const explanations: ExplainedLine[] = [
  {
    kind: "code", lines: [1251, 1251], text: "import torch", step: "load",
    why: "Line 1264 uses the name `torch`, and Python knows a name only once it has been imported: without this line the example stops there with a NameError.",
    what: "Loads PyTorch, the library that holds numbers in tensors and does the model’s arithmetic, under the name `torch`.",
    goesIn: "The name of an installed package, `torch`.",
    comesOut: "The name `torch`, ready to use. Nothing is printed.",
    terms: [["imported", "Python import"], ["tensors", "Tensor"]],
    source: "Python 3.13 language reference, “The import statement”; line 1264 of this excerpt",
  },
  {
    kind: "code", lines: [1252, 1252], text: "from transformers import AutoProcessor, CLIPSegForImageSegmentation", step: "load",
    why: "Transformers examples like this one load two things: something that prepares the inputs, and the model. These are the two classes that build them, on lines 1255 and 1256.",
    what: "Takes two names from the transformers library. `AutoProcessor` finds and builds the right processor for a model from the model’s own files. `CLIPSegForImageSegmentation` is CLIPSeg with the part that makes a grid of scores for each phrase.",
    goesIn: "The library’s name and the two names to take from it.",
    comesOut: "Two classes Python now knows. An import downloads nothing.",
    terms: [["transformers", "Transformers"], ["processor", "Hugging Face processor"]],
    source: "transformers v4.57.6: models/auto/processing_auto.py lines 204–209 (the class is picked from the model’s files), models/clipseg/modeling_clipseg.py line 1177",
  },
  {
    kind: "code", lines: [1253, 1253], text: "from transformers.image_utils import load_image", step: "load",
    why: "The example fetches its picture from the web, so it runs on any computer without a file of your own. This helper does the fetching, on line 1259.",
    what: "Takes `load_image` from transformers’ image helpers.",
    goesIn: "The module `transformers.image_utils` and the name `load_image`.",
    comesOut: "A function, `load_image`, ready to call.",
    source: "transformers v4.57.6: image_utils.py lines 453–492",
  },
  {
    kind: "code", lines: [1255, 1255], text: "processor = AutoProcessor.from_pretrained(\"CIDAS/clipseg-rd64-refined\")", step: "load",
    why: "A model reads only numbers, laid out exactly as they were in its training. The processor makes those numbers from your picture and phrases with the settings saved beside the model; without it you would resize, scale and split the text yourself and have to match every setting by hand.",
    what: "Reads the model’s settings files from the Hugging Face Hub and builds the processor they name, `CLIPSegProcessor`. It holds two parts: a tokeniser for the phrases, built from CLIP’s `vocab.json` and `merges.txt`, and an image processor for the picture, `ViTImageProcessor`.",
    goesIn: "The model’s name on the Hub, `CIDAS/clipseg-rd64-refined`.",
    comesOut: "A processor in `processor`. The first time, the settings and the tokeniser’s two files are downloaded from huggingface.co.",
    terms: [["processor", "Hugging Face processor"], ["Hugging Face Hub", "Hugging Face Hub"], ["tokeniser", "Tokeniser"], ["image processor", "Image processor"]],
    source: "the model’s files at its pinned commit, `999e0328`: preprocessor_config.json and tokenizer_config.json (\"processor_class\": \"CLIPSegProcessor\", \"tokenizer_class\": \"CLIPTokenizer\"); transformers v4.57.6: models/clipseg/processing_clipseg.py lines 23–41",
  },
  {
    kind: "code", lines: [1256, 1256], text: "model = CLIPSegForImageSegmentation.from_pretrained(\"CIDAS/clipseg-rd64-refined\")", step: "load",
    why: "The processor only prepares inputs. The model’s learned numbers, its weights, are what turn those inputs into scores: this line fetches them and builds the model around them.",
    what: "Builds CLIPSeg from `config.json` and fills it with the weights in `model.safetensors`; the library tries safetensors before the older `pytorch_model.bin`. It leaves the model ready to use, not to train: `from_pretrained` puts it in evaluation mode, which switches dropout off.",
    goesIn: "The same name. No `revision` is given, so the library reads the repository’s `main` branch as it is that day. The lab pins revision 999e0328 instead, so the files cannot change under it.",
    comesOut: "A model in `model`. The first time, 603 MB of weights stored as float32 are downloaded and kept in the library’s cache folder on your computer.",
    terms: [["weights", "Parameter"], ["safetensors", "Safetensors"], ["dropout", "Dropout"], ["revision", "Revision"], ["float32", "FP32"]],
    source: "transformers v4.57.6: modeling_utils.py lines 4395 (revision defaults to \"main\"), 4451–4453 (the standard cache), 1017–1018 (safetensors tried first), 5067–5068 (model.eval()); the lab’s recorded facts, `manifest.json`: `model.safetensors`, 603,049,496 bytes",
  },
  {
    kind: "code", lines: [1258, 1258], text: "url = \"http://images.cocodataset.org/val2017/000000039769.jpg\"", step: "prepare",
    why: "The example needs a picture anyone can fetch, so it names one on the web: a photo from COCO, a public collection of labelled photos, of two cats on a pink blanket with two remote controls.",
    what: "Keeps the picture’s address, as text, in `url`. Nothing is fetched yet.",
    goesIn: "The address, written into the code.",
    comesOut: "`url`. The address is plain http, so the transfer is not encrypted and the example would not notice a changed file. When the lab fetches the same picture, in step 1, it checks the file’s size and SHA-256 against the ones it recorded.",
    source: "the example picture in the lab’s recorded facts, `manifest.json` (173,131 bytes, SHA-256 dea9e7ef…), “Cats and remote controllers” by DocChewbacca, CC BY-SA 2.0",
  },
  {
    kind: "code", lines: [1259, 1259], text: "image = load_image(url)", step: "prepare",
    why: "The processor needs a decoded picture, not an address.",
    what: "Downloads the file with `requests`, opens it with Pillow, turns it the right way up by its EXIF orientation, and converts it to RGB: three colour channels, red, green and blue.",
    goesIn: "The address in `url`.",
    comesOut: "A Pillow image in `image`, 640 × 480 pixels for this picture.",
    source: "transformers v4.57.6: image_utils.py lines 467–471 (requests.get), 490 (ImageOps.exif_transpose), 491 (convert(\"RGB\")); the picture’s size as recorded in the design of 20 December 2026",
  },
  {
    kind: "code", lines: [1261, 1261], text: "texts = [\"a cat\", \"a remote\", \"a blanket\"]", step: "prepare",
    why: "CLIPSeg looks for whatever a phrase describes, so the phrases are your question. One grid of scores comes back for each phrase.",
    what: "Makes a Python list of three short phrases.",
    goesIn: "Three phrases written into the code. In the lab you type one to four of your own.",
    comesOut: "`texts`, a list of three strings.",
    source: "transformers v4.57.6: docs/source/en/model_doc/clipseg.md line 41 (a segmentation map from a free-text prompt); examples/hub_models/clipseg_segment.py MAX_PHRASES",
  },
  {
    kind: "code", lines: [1262, 1262], text: "inputs = processor(text=texts, images=[image] * len(texts), padding=True, return_tensors=\"pt\")", step: "prepare",
    measuredKeys: ["prepare.input_ids", "prepare.attention_mask", "prepare.pixel_values"],
    why: "The model takes its inputs in pairs, one picture for each phrase, so the picture is repeated once per phrase: `[image] * len(texts)` is a list of three copies. With fewer pictures than phrases the model refuses, saying “Make sure to pass as many prompt texts as there are query images”.",
    what: "The tokeniser splits each phrase into tokens and turns each into its id, between a start token and an end token. `padding=True` adds padding to the shorter phrases, so every row is as long as the longest: the rows must be the same length to be stacked into one block of numbers, and without padding the processor stops with an error. The image processor resizes each picture to 352 × 352 pixels, without keeping its proportions, scales each value to between 0 and 1, then subtracts a mean and divides by a standard deviation for each colour. `return_tensors=\"pt\"` asks for PyTorch tensors.",
    goesIn: "Three phrases and three copies of the picture.",
    comesOut: "`inputs`, holding three tensors: `input_ids` [3, n], a row of token ids for each phrase, n being the longest phrase’s length in tokens; `attention_mask` [3, n], the padding mask, 1 for a real token and 0 for padding; `pixel_values` [3, 3, 352, 352], three pictures of three colour channels, each 352 rows by 352 columns.",
    terms: [["tokeniser", "Tokeniser"], ["tokens", "Token"], ["id", "Token id"], ["start token", "Special token"], ["padding", "Padding"], ["image processor", "Image processor"], ["tensors", "Tensor"], ["padding mask", "Content mask"]],
    seeInLab: { label: "Tokenisers: how text becomes tokens, on a tokeniser you train", href: "/tokenisers" },
    source: "transformers v4.57.6: models/clipseg/processing_clipseg.py lines 57–123 (input_ids, attention_mask, pixel_values); models/clipseg/modeling_clipseg.py lines 1201–1204 (as many phrases as pictures); models/clip/tokenization_clip_fast.py line 116 (start and end tokens); tokenization_utils_base.py line 1227 (padding=True pads to the longest), and without it “Unable to create tensor”, observed with the locked versions on the random-weight CLIPSeg of examples/hub_models/tests/tiny_clipseg.py; models/vit/image_processing_vit.py lines 105–150 and 262–284; the model’s preprocessor_config.json (352 × 352, rescale 1/255, ImageNet mean and standard deviation)",
  },
  {
    kind: "code", lines: [1264, 1265], text: "with torch.inference_mode():\n    outputs = model(**inputs)", step: "call",
    why: "This is where the model runs. `torch.inference_mode()` switches on inference mode, for when you only want results: PyTorch then keeps no record of the operations it would need to work out gradients in training, a record that costs memory and time. Without the line the call still works; PyTorch just keeps that record.",
    what: "`model(**inputs)` hands each tensor in `inputs` to the model by its name. Inside, the image half of CLIP, a model trained on 400 million pictures with their captions, reads each picture, and its text half reads each phrase; both stay as CLIP learned them. A small decoder added on top turns the two readings into a grid of scores for each pair.",
    goesIn: "The three tensors from line 1262.",
    comesOut: "`outputs`, an object holding `logits` and what was made on the way to them (`conditional_embeddings`, `pooled_output`, `vision_model_output`, `decoder_output`).",
    terms: [["inference mode", "Inference mode"], ["gradients", "Gradient"], ["tensor", "Tensor"]],
    seeInLab: { label: "Tiny laboratory: one training step, which needs that record to work out the gradients", href: "/tiny-laboratory" },
    source: "torch 2.15.0: torch/autograd/grad_mode.py lines 213–222 (inference_mode) and 22–27 (no_grad); transformers v4.57.6: models/clipseg/modeling_clipseg.py lines 1222–1336 (forward: the CLIP halves under torch.no_grad on lines 1205 and 1274, the decoder on line 1322), 103–124 (the output’s fields); docs/source/en/model_doc/clipseg.md line 27; docs/source/en/model_doc/clip.md line 28",
  },
  {
    kind: "code", lines: [1267, 1267], text: "logits = outputs.logits", step: "call",
    measuredKeys: ["call.logits"],
    why: "Of everything in `outputs`, the grids of scores are what you came for.",
    what: "Takes the `logits` field out of `outputs`.",
    goesIn: "`outputs`, from line 1265.",
    comesOut: "A tensor of shape [3, 352, 352]: for each phrase, a grid of 352 rows by 352 columns, one logit for each square of the resized picture. A logit can be any number, negative or positive; higher means the model puts the phrase more strongly in that square, which is how the library’s own training loss for CLIPSeg reads it. The shape has three numbers, not four, because the decoder’s last layer makes one channel and `squeeze(1)` drops it; with one phrase it is [1, 352, 352].",
    terms: [["tensor", "Tensor"], ["shape", "Tensor shape"], ["logit", "Logit"], ["loss", "Loss"]],
    seeInLab: { label: "Explore: a language model’s logits, one for each possible next token", href: "/explore" },
    source: "transformers v4.57.6: models/clipseg/modeling_clipseg.py lines 103–108 (`logits` of shape `(batch_size, height, width)`), 1160 (squeeze(1)), 1331–1336 (BCEWithLogitsLoss on the logits); one phrase and three, observed on the random-weight CLIPSeg of examples/hub_models/tests/tiny_clipseg.py with the locked versions, 21 December 2026",
  },
  {
    kind: "code", lines: [1268, 1268], text: "print(logits.shape)", step: "call",
    why: "A quick check that the output has the shape you expect, before you use it.",
    what: "Prints the shape of `logits`: how many numbers it holds along each axis.",
    goesIn: "`logits`.",
    comesOut: "The next line, on the screen.",
    source: "lines 1268 and 1269 of this excerpt",
  },
  {
    kind: "output", lines: [1269, 1269], text: "torch.Size([3, 352, 352])", step: "call",
    what: "The library’s example prints this: three grids of 352 by 352. It is the shape of the scores, not the scores themselves.",
    why: "The library’s authors wrote it into the docstring as what you should see. It is their text, not a measurement by the lab.",
    source: "transformers v4.57.6: models/clipseg/modeling_clipseg.py line 1269",
  },
];

export const CLIPSEG_EXAMPLE: PinnedExample = {
  model: "CLIPSeg",
  repository: "CIDAS/clipseg-rd64-refined",
  tag: "v4.57.6",
  path: "src/transformers/models/clipseg/modeling_clipseg.py",
  firstLine: FIRST_LINE,
  lastLine: 1269,
  verbatim,
  display: displayLines(verbatim, FIRST_LINE),
  explanations,
  notRun: false,
};

/** One change the lab's run makes to the example, tied to the example's lines. */
export interface LabChange {
  lines: readonly [number, number];
  title: string;
  text: string;
  source: string;
}

/** What `segment` (examples/hub_models/clipseg_segment.py) changes from the example: these three, and nothing else in the calls. */
export const LAB_CHANGES: readonly LabChange[] = [
  {
    lines: [1258, 1259],
    title: "The picture comes from a file on your computer",
    text: "`open_picture` opens your PNG or JPEG instead of `load_image(url)`. Like `load_image` it turns the picture by its EXIF orientation and converts it to RGB; first it refuses a picture over 4,096 pixels a side, or 16,777,216 in all, from its header, before decoding it.",
    source: "examples/hub_models/clipseg_segment.py open_picture",
  },
  {
    lines: [1255, 1256],
    title: "The model is read from the lab’s checked folder, offline",
    text: "`from_pretrained` gets the folder of the 8 files the lab downloaded and checked, with `local_files_only=True`, and for the model `use_safetensors=True`, instead of the Hub name. Nothing is fetched, and the weights can only come from `model.safetensors`.",
    source: "examples/hub_models/clipseg_segment.py segment; transformers v4.57.6 modeling_utils.py lines 4472–4473 (local_files_only) and 983–985 (use_safetensors=True with no safetensors file is an error)",
  },
  {
    lines: [1267, 1267],
    title: "A sigmoid and a threshold turn the logits into masks",
    text: "After line 1267 the lab adds `scores = torch.sigmoid(logits)`, which turns each logit into a score between 0 and 1, and `statistics` counts the squares whose score is at least the threshold you choose.",
    source: "examples/hub_models/clipseg_segment.py segment, statistics",
  },
];
