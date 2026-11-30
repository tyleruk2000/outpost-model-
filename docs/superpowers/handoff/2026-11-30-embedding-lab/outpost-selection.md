# Pinned Outpost documentation selection

Revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. Selection `outpost-docs-selection-v1`. This is an agent source and section review for Phase 4A. The manifest and section scope require independent review before staging. The accompanying JSON holds the exact selection, digests and candidate labels.

The bounded read opened 14 named documentation blobs at the pin, totalling 82,754 bytes, and the 1,068-byte original licence. Each byte count and Git blob digest matched the local object metadata. SHA-256 was calculated from the original blob bytes. The prior plan inventory accounts for 91 pinned Markdown files and 1,289,315 bytes under `docs/`. The other 77 Markdown files (1,206,561 bytes) were excluded by exact allowlist without opening them. No linked sources, working-tree documents, evaluation material or live service were opened. Whole-blob exclusions bring the total excluded Markdown paths in that inventory to 81 (1,231,723 bytes). Candidate blobs were read to make this selection. No source blobs were staged or written out during review.

| Split | Retained files | Families | Retained original bytes | Selected headings |
| --- | ---: | --- | ---: | ---: |
| train | 4 | maps, reading, household-records | 20,987 | 9 |
| validation | 5 | maintenance, orientation | 32,711 | 22 |
| final | 1 | messages | 3,894 | 3 |

The selection contains 10 source files (57,592 bytes), with 34 selected and 43 unselected ATX headings in those files. Four whole-blob exclusions account for 34 additional headings and 25,162 original bytes. Chunk, scored query and eligible training counts await an implemented run.

## Retained file identities

| Exact path | Split | Family | Bytes | Git blob OID | SHA-256 |
| --- | --- | --- | ---: | --- | --- |
| `docs/map-getting-around.md` | train | maps | 6,306 | `303763888d090e65ca41886d063b85f6f0902199` | `82eea6394c679c7dd20111ad9124f249dea1d804d6fde875d5a8e230ff25a400` |
| `docs/epub.md` | train | reading | 3,445 | `41c077b7f34dc7f33a0f21a4e385acc383de7ec1` | `6854b6117b094094ff2fbaca082fcb8a9dd64705ebdacc8572363a507f3afa31` |
| `docs/ocr.md` | train | reading | 2,858 | `acf86edcf3a83e7fe915b32f910c68cb4a7ce581` | `b8defb348047b56e5308c81d93f0c9d9482341fe7507cf3c5a50000ecbecf386` |
| `docs/household-papers.md` | train | household-records | 8,378 | `819aaa802677b7963b5347372b79064559a71d59` | `c9530ce97387358eaa73b7dac0b63b14fce9747fe0a9d83921f03c642873d641` |
| `docs/downloads-and-tasks.md` | validation | maintenance | 4,204 | `0fcd33c662c8a72cf58376d6eded5f10bb6828e5` | `227c278a54368fe6420ff180e57819ef1be7bd77e5e75491fe4a16eba61c7606` |
| `docs/storage.md` | validation | maintenance | 17,195 | `f1bfee145db9d69fb78db386b1fbf3dca470158e` | `e41c9f4e9ff4cdf1d226f1d7b68ccf80b4f53bf305854f4379506ca2efce0ab7` |
| `docs/updating.md` | validation | maintenance | 3,153 | `4d24923b360da1275e8011da2995601671260e00` | `35efe27a0df8b8f737373c49f2d937b88cc3d1f74273513a2052f430cfae8b93` |
| `docs/tools-compass.md` | validation | orientation | 3,534 | `08e11c0c72c91fd67d65499c693d516c14ef2957` | `dcd4a3855e88113fd36612719cbd81187a3cb2731b6ec73f82dadd49879c66ad` |
| `docs/tools-solar-clock.md` | validation | orientation | 4,625 | `99c389523f277075c68d7ab41a38f8fea6787546` | `503b247699c915a8de132df5f0751c4af0bedd36ed1216419885431ebc8eea5f` |
| `docs/messages.md` | final | messages | 3,894 | `ecfc6925e487338947e96da48c89580d9d28e413` | `3aed8a8ae19d22c707a32ac69ec081f18e137f2d96d018a3a0c616b5947626a5` |

## Whole-blob exclusions

- `docs/map-styles.md` (train/maps, 4,084 bytes, 9 headings). The guide embeds the exact form of a third-party map attribution in its credit instructions. Because staging and export keep the whole blob, drop the file conservatively instead of assuming that provenance or reuse is covered by Outpost’s notice.
  - `Map styles, contours and layers › Where the data comes from › Attribution you must keep` (1, line 55).
- `docs/weather.md` (train/weather, 11,242 bytes, 11 headings). The source section directly quotes the Environment Agency. Other sections describe named publishers’ terms and standard wordings. The direct quotation’s permission for the retained blob was not established.
  - `Weather and hazards › The sources` (1, line 66).
- `docs/contacts.md` (final/messages, 7,250 bytes, 10 headings). The phone-export procedure explicitly derives from Apple and Google help pages. The narrow read did not establish the provenance or reuse conditions of the embedded procedural wording.
  - `Contacts › Bringing contacts in from a phone › Making the file on a phone` (1, line 75).
- `docs/garden.md` (final/garden, 2,586 bytes, 4 headings). The guide incorporates the Royal Horticultural Society’s calendar-derived descriptions and relays a Met Office explanation. It is unclear how much wording or selection is carried through from those sources, so exclude the original bytes as a whole.
  - `Tools: Garden › The month` (1, line 11).
  - `Tools: Garden › Your last frost` (1, line 24). This section describes information from the named calendar and attributes a close paraphrase to the Met Office.

The licence notice covers Outpost's accompanying documentation. A source link or name is retained as a reference in an otherwise eligible original blob. The linked material stays outside this selection. A file that embeds material of uncertain provenance is excluded whole, because a source record or export retains original bytes.

## Heading selection and weak positives

The full ATX path is case-sensitive and the occurrence number is 1-based for identical paths in document order. Each current entry is occurrence 1. Each selection covers the text directly following that heading until the next ATX heading at any depth. Line numbers identify locations in the pinned source for review.

The leaf heading supplies the weak query under `weak-heading-v1`. Exclude heading lines and standalone repeated titles or headings from positive model input. Reject a body under 40 trimmed UTF-8 bytes or a proposed positive that still contains the full normalised heading. The preliminary read considered each selected direct body under those checks. Chunk-specific positive checks, near-match checks and measurements still apply. Only supported chunks receive grade 2 as `weak_heading`. Validation and final use their own passage inventories with partial coverage.

### `docs/map-getting-around.md`

Original product instructions and example road labels. Tobler is cited as the name of the method; the text describes the app’s pace calculations and limitations, with no source passage or coefficients copied from a cited publication detected.

**Selected direct bodies**

- `Road routes, reach, walking and cycling` (1, line 1). The opening describes directions, travel modes and areas accessible within a time limit.
- `Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain` (1, line 47). The body explains how terrain, slope, paths and assumed pace shape the estimated walking area and its printed rings.

**Excluded direct bodies**

- `Road routes, reach, walking and cycling › Road routes` (1, line 5). The section repeats its title in the body and in a documentation link.
- `Road routes, reach, walking and cycling › Reachable from here` (1, line 21). The body repeats the full control label in its opening and link, creating a direct heading match.
- `Road routes, reach, walking and cycling › Walking and cycling` (1, line 66). The full title recurs in control labels and status messages.

### `docs/epub.md`

Original reader instructions and limits. There is no book text, cover image or external example in the blob.

**Selected direct bodies**

- `Reading EPUB books › What you see, and what you do not` (1, line 23). The reader preserves document structures while substituting its own layout and omitting unsupported content.
- `Reading EPUB books › Books that cannot be read` (1, line 60). The body describes behaviour for protected, damaged and irregular archives, including recovery of available plain text.

**Excluded direct bodies**

- `Reading EPUB books` (1, line 1). The title has no direct body.
- `Reading EPUB books › Using it` (1, line 3). An identical generic heading occurs in OCR and Compass.
- `Reading EPUB books › Limits` (1, line 46). An identical generic heading occurs in OCR and Messages.

### `docs/ocr.md`

Original product prose and a local settings example. Tesseract links name the sources of optional language data. No language file or external instructions were retrieved.

**Selected direct bodies**

- `Scanned pages and images (OCR)` (1, line 1). The opening explains local text extraction from image-only material, its default setting and its trade-offs.
- `Scanned pages and images (OCR) › Other languages` (1, line 45). The body explains the English default and how extra local recognition data is configured.

**Excluded direct bodies**

- `Scanned pages and images (OCR) › Using it` (1, line 9). An identical generic heading occurs in the EPUB and Compass guides.
- `Scanned pages and images (OCR) › What to expect` (1, line 24). The heading is too general without the document title.
- `Scanned pages and images (OCR) › Limits` (1, line 30). An identical generic heading occurs in EPUB and Messages.

### `docs/household-papers.md`

Original product descriptions and illustrative UI examples. No identifiable household record, actual medical details or copied external prose was detected.

**Selected direct bodies**

- `Medical sheets, keeping in touch and grab cards › Medical sheets › Who can read a sheet` (1, line 27). The body explains access from the network, optional search and model access, and the behaviour of locked records.
- `Medical sheets, keeping in touch and grab cards › Several households` (1, line 118). The body describes per-household scoping for plans, printed records and copies saved on a device.
- `Medical sheets, keeping in touch and grab cards › On paper together` (1, line 139). The body explains how to assemble and print multiple preparedness records in a single binder.

**Excluded direct bodies**

- `Medical sheets, keeping in touch and grab cards` (1, line 1). The introduction only points to three screens and gives little standalone support.
- `Medical sheets, keeping in touch and grab cards › Medical sheets` (1, line 6). The body repeats the label and includes an illustrative countdown whose numbers do not demonstrate the stated rate.
- `Medical sheets, keeping in touch and grab cards › Medical sheets › Encrypting a sheet` (1, line 42). The title appears as a sentence opening in the body.
- `Medical sheets, keeping in touch and grab cards › Medical sheets › On a phone` (1, line 66). The heading describes a device without identifying what the passage explains.
- `Medical sheets, keeping in touch and grab cards › Keeping in touch` (1, line 76). The heading is repeated as the feature label.
- `Medical sheets, keeping in touch and grab cards › Grab cards` (1, line 97). The heading is repeated as the feature label.

### `docs/downloads-and-tasks.md`

Original screen and behaviour descriptions, including examples of first-party states. References to search jobs describe task administration.

**Selected direct bodies**

- `Downloads and tasks › Tasks › A task's page` (1, line 46). The body explains the progress, timing, history and retry information on the detail view.

**Excluded direct bodies**

- `Downloads and tasks` (1, line 1). The body repeats the screen label.
- `Downloads and tasks › Downloads` (1, line 16). The heading is a generic word repeated in the body.
- `Downloads and tasks › Tasks` (1, line 32). The heading is a generic word repeated in the body.

### `docs/storage.md`

Original storage documentation. The raw examples use illustrative paths, addresses and variable names; no credentials, third-party source block or user record was detected. Sections containing deployment recipes are excluded from extraction.

**Selected direct bodies**

- `Storage › Two kinds of place` (1, line 3). The body distinguishes the database and application files from content folders on storage roots.
- `Storage › Adding a location` (1, line 19). The body covers setup, overlap checks, default placement and when a location can be removed.
- `Storage › The marker file and reconnecting` (1, line 38). The body explains how identifiers recognise moved storage and what happens when a copy or different drive is found.
- `Storage › The marker file and reconnecting › Moving a library to another disk or folder` (1, line 55). The steps describe preserving the hidden identifier while moving the folder under a configured root.
- `Storage › What happens when a drive is unplugged` (1, line 63). The body explains the effect of an unavailable disk on opening documents, transfers and deletion.
- `Storage › What happens when a drive is unplugged › A network share whose server is switched off` (1, line 72). The body gives timeout, isolation and recovery behaviour when a share stops answering.
- `Storage › Connecting a network share` (1, line 85). The body distinguishes the Mac connection action from instructions to mount elsewhere.
- `Storage › External USB drives` (1, line 149). The body describes making removable storage visible and notes differences between installations.
- `Storage › Moving collections and documents` (1, line 158). The body explains the checked transfer, overwrite and interruption behaviour for content moves.
- `Storage › Checking files` (1, line 180). The body gives the collection checksum outcomes and what each means.
- `Storage › Checking files › What is written is read back` (1, line 186). The body explains how transfers verify the recorded bytes and retry when a drive silently loses data.
- `Storage › Managing and cleaning up` (1, line 212). The body explains how to find, preview, move or remove stored items and identify leftovers.
- `Storage › Backing up` (1, line 247). The body describes the archive’s contents and the restore lifecycle, including storage location handling.
- `Storage › Backing up › Protecting backups with a passphrase` (1, line 262). The body describes encrypted archive setup, the recovery dependency on the phrase and the scope of protection.

**Excluded direct bodies**

- `Storage` (1, line 1). The title has no direct body.
- `Storage › What happens when a drive is unplugged › Keeping the map on the device and the library on a NAS` (1, line 78). This map-focused recipe could overlap the train maps family.
- `Storage › Connecting a network share › On a Mac` (1, line 91). The broadly worded heading depends on its parent for meaning; the network access recipe is also outside the narrow section selection.
- `Storage › Connecting a network share › In Docker and on Linux` (1, line 110). The broadly worded heading depends on its parent for meaning.
- `Storage › NAS set-up examples` (1, line 116). The direct body is context for installation examples, rather than a standalone explanation.
- `Storage › NAS set-up examples › A share mounted by the host, then bind-mounted` (1, line 122). The section is a deployment recipe with an example mount configuration.
- `Storage › NAS set-up examples › A share mounted by Docker` (1, line 142). The section is a deployment recipe with configuration and service commands.
- `Storage › Offline maps` (1, line 165). The section covers the train maps family and repeats its title.
- `Storage › The database` (1, line 196). The title is generic and repeated in the body.
- `Storage › Managing and cleaning up › Clean up` (1, line 231). The short heading would duplicate the adjacent maintenance overview and is less specific about the actions covered.
- `Storage › Backing up › Automatic backups` (1, line 282). The title recurs as a settings label in the body.
- `Storage › Taking everything out` (1, line 303). The inventory includes household papers, weather and messages; scope it away from held-out family crossover.

### `docs/updating.md`

Original Outpost release and installation instructions. The code and examples refer to local Outpost operations.

**Selected direct bodies**

- `Updating Outpost` (1, line 1). The opening identifies where to find version and update information and who can start an update.
- `Updating Outpost › What each kind of installation allows` (1, line 8). The body explains the update options and responsibility for each installation type.
- `Updating Outpost › Getting a release` (1, line 17). The body describes obtaining a release and the checks used to accept its package.

**Excluded direct bodies**

- `Updating Outpost › Installing` (1, line 32). The single-word heading is broad; keep the more specific version and release scopes above.
- `Updating Outpost › Docker without the update service` (1, line 51). The fallback deployment recipe contains shell commands and depends on prior steps.

### `docs/tools-compass.md`

The worked figures are introduced as an app example. The text identifies the external magnetic model, agencies and caution zones, with no coefficient table, source passage or source warning copied detected.

**Selected direct bodies**

- `Tools: Compass › The live compass` (1, line 37). The body explains the phone sensor display, permission and HTTPS needs, and what can disturb the reading.

**Excluded direct bodies**

- `Tools: Compass` (1, line 1). The full tool label is repeated in the opening.
- `Tools: Compass › Using it` (1, line 8). The heading is shared with EPUB and OCR and the body includes a worked example that can be left outside the weak selection.
- `Tools: Compass › How accurate it is` (1, line 52). The heading is shared with Solar clock and the body is focused on a named external model’s validity and limitations.

### `docs/tools-solar-clock.md`

Original descriptions of app features and ordinary methods, with a clearly marked bibliography of references. No reproduced third-party passage, table or diagram was detected in the bytes. The references alone do not bring the linked works into scope.

**Selected direct bodies**

- `Solar clock › Clock recovery` (1, line 18). The body describes offline time estimation from measured shadows, with uncertainty and equipment in view.
- `Solar clock › Make a sundial` (1, line 41). The body describes generating a latitude-specific printable instrument and an equatorial alternative.
- `Solar clock › Make a nocturnal` (1, line 49). The body describes using a star angle to estimate time and the limitations of the printable instrument.

**Excluded direct bodies**

- `Solar clock` (1, line 1). The full tool label is repeated in the opening.
- `Solar clock › Now` (1, line 11). The single-word tab label supplies little query context.
- `Solar clock › How accurate it is` (1, line 60). The heading is shared with Compass and the body is focused on a named reference comparison.
- `Solar clock › Sources` (1, line 67). The bibliography names third-party materials, some with uncertain underlying usage rights. Its citation strings have no weak-answer role and are excluded from extraction.

### `docs/messages.md`

Original product descriptions and illustrative short display names and example messages. No actual contact record, file or external article was detected.

**Selected direct bodies**

- `Messages: the household board` (1, line 1). The opening describes a shared offline board for short posts, status and file hand-offs.
- `Messages: the household board › Who is who` (1, line 9). The body explains how display names are chosen and the limits of attribution and edit rights on a shared network.
- `Messages: the household board › Sending a file to another device` (1, line 40). The body describes adding a file, saving it on another device, and size and retention controls.

**Excluded direct bodies**

- `Messages: the household board › Check-ins` (1, line 23). The feature label is copied into the opening of its body.
- `Messages: the household board › New messages` (1, line 55). The full heading is used as the opening of the first sentence.
- `Messages: the household board › What is kept` (1, line 61). The generic heading and discussion of backups broaden the scope towards the validation maintenance family.
- `Messages: the household board › Limits` (1, line 69). The heading is shared with EPUB and OCR.

## Agent-reviewed negative candidates

The allowed directed family pairs are maps to reading, reading to maps, and household records to maps. The table narrows each query to a specific unrelated body. At import, approve a grade-zero chunk only after checking its final text for actual relevance, overlap and uncertain context. A train query needs a surviving reviewed negative. Review provenance is agent development evidence.

| Query section | Candidate section | Review basis |
| --- | --- | --- |
| `docs/map-getting-around.md` · Road routes, reach, walking and cycling | `docs/epub.md` · Reading EPUB books › Books that cannot be read | Archive readability does not explain finding routes or travel reach. |
| `docs/map-getting-around.md` · Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain | `docs/epub.md` · Reading EPUB books › Books that cannot be read | Archive recovery gives no information about estimating terrain-limited walking distance. |
| `docs/epub.md` · Reading EPUB books › What you see, and what you do not | `docs/map-getting-around.md` · Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain | Terrain modelling is unrelated to EPUB rendering and format support. |
| `docs/epub.md` · Reading EPUB books › Books that cannot be read | `docs/map-getting-around.md` · Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain | A walking-area calculation gives no information about opening an unreadable archive. |
| `docs/ocr.md` · Scanned pages and images (OCR) | `docs/map-getting-around.md` · Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain | A terrain surface used to estimate foot travel does not describe extracting text from scans. |
| `docs/ocr.md` · Scanned pages and images (OCR) › Other languages | `docs/map-getting-around.md` · Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain | Travel pace and terrain provide no information about OCR language files. |
| `docs/household-papers.md` · Medical sheets, keeping in touch and grab cards › Medical sheets › Who can read a sheet | `docs/map-getting-around.md` · Road routes, reach, walking and cycling | An introduction to planning travel does not address who may access household medical records. |
| `docs/household-papers.md` · Medical sheets, keeping in touch and grab cards › Several households | `docs/map-getting-around.md` · Road routes, reach, walking and cycling › Reachable from here › On foot, over the terrain | The walking-area calculation does not explain how records are scoped to households. |
| `docs/household-papers.md` · Medical sheets, keeping in touch and grab cards › On paper together | `docs/map-getting-around.md` · Road routes, reach, walking and cycling | The opening deals with planning travel and does not explain assembling or printing a preparedness binder. The walking terrain section contains printing instructions and is deliberately outside this candidate scope. |

## Original licence notice and staging rule

Use only explicit local staging against the pinned Git object. Before reading a retained blob, verify an exact regular path in the pinned tree. Keep the original document bytes and original MIT notice with the snapshot and exports. The app reads only the verified local stage. If a pinned object is unavailable locally, staging fails without fetching.

`LICENSE` is 1,068 bytes. Git blob `c02b0d0c04f3a1fa4643d630c44995f3517389a4`. SHA-256 `3d131d62d2aed44f17893f325cfda6c2028c2c2cb395e75a7584df284f42c018`.

```text
MIT License

Copyright (c) 2026 tyleruk2000

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
