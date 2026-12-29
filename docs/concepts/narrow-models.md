# A narrow model for a search box: would a small model correct slips better than a rule?

A person in a hurry types "change car vattery" into the search box of their home library.
The library holds no passage with "vattery", but it holds "battery", one key away. Outpost,
the owner's offline home library, already offers "Did you mean battery?" by a rule: the
nearest word in the person's own library at most two edits away (one for a word of 4 letters
or fewer), held by at least 2 passages, the same first letter first, then the commoner word
(as this repository recorded it on 25 December 2026; Outpost's code was not read again for
this lesson). The question this lesson asks is the one a team asks before it adds a model to
a product: would a small model trained for this one job do it better, and how would we know?

In the one read this lesson recorded, on 28 December 2026, the rule won. Of 260 slips written
by hand for the test, the rule was right on 204, a counted corrector on 207, which could not be
told apart from the rule, and the lab's Tiny GPT, held to the library's words, on 158, 156 and
145 (three seeds): the rule was right more often at every seed. The rest of this guide says how
that was measured, what it rests on, and what a prompted local chat model did on the
development slips.

Found after the read, on 29 December 2026: 5 of the 260 authored slips were also typed words in
the new-words training lines (7 lines, each answered with a training word, never the word the
test expects), and in 1 line of the new-words lines and 2 lines of the known-words lines the
typed word was a word of a nonsense string the test scores, answered with a word. The rule uses
no training lines. The read cannot be repeated, so its counts stand as recorded; which way those
lines moved any count on the test was not measured. Trained again without them and counted on
the 441 development slips, the GPT held to the list (new words) was right on 243, 243 and 246
(251, 253 and 264 before), still fewer than the rule's 361 at every seed: see
[Trained again on clean lines](#trained-again-on-clean-lines).

This guide goes with **Build with models → A narrow model for a search box** (`/narrow`).
Everything it says about the lab is what the code in `server/modellab/narrow/` does. The
results are one recorded read on the owner's Mac on 28 December 2026 and one recorded
measurement of the reference arm on 29 December 2026, copied from the files the page shows
them from, `web/src/features/narrow/narrowRecorded.json` and `narrowReference.json`, which the
lab's own code reduces from the committed records in `server/tests/fixtures/narrow/`; a test
(`server/tests/test_narrow_guide.py`) checks every figure below against those files.

## The idea

A **narrow model** does one job with one small answer that code can check, and is judged on
that job alone. Correcting one typed word is such a job: the input is the word, the answer is
one word of the library or nothing, and when the slip was made by code from a known word, the
right answer is known exactly.

```mermaid
flowchart LR
  accTitle: How the lesson's examples and scores are made
  accDescr: The sample's words are counted by passage and split by word into training, development and test words. Code makes slips of the training and development words by kind, and the training slips become lines of the form slip, then the word. The rule needs no training; the counted corrector counts edits in the training slips; the Tiny GPT trains on the lines. Development slips choose the settings; the authored test, written by hand for the test words, is read once.
  W[Words of the sample, counted by passage] --> S[Split by word: training, development, test]
  S --> K[Slips made by code, by kind]
  K --> L[Training lines: slip, then the word]
  L --> C[Counted corrector and Tiny GPT]
  S --> R[The rule: no training]
  C --> D[Development slips choose the settings]
  R --> D
  D --> T[Authored test, read once]
```

Three arms are compared on the same cases, and each is asked only about a word that is in
fewer than 2 passages (the rule's own trigger), so they differ only in what they offer:

- **The rule**, Outpost's correction rule written again in Python (`narrow/rule.py`): the
  nearest offerable word by [edit distance](../glossary.md#edit-distance-dameraulevenshtein),
  within its limit.
- **The [counted corrector](../glossary.md#counted-corrector)**,
  which scores each of the rule's candidates by how common the word is and how often the
  training slips made each edit (`narrow/counted.py`). It learns from counts, not weights.
- **The Tiny GPT**, the lab's smallest model (107,008 parameters), trained from nothing on
  lines such as `vattery>battery.`, with the loss counted on the answer only. It answers in
  two ways: **free**, writing letters until a full stop, and **held to the list**, a
  [beam](../glossary.md#beam-beam-search) of 3 that may only spell one of the library's
  offerable words, or nothing.

## What was measured on 28 December 2026

The read used the setting frozen before it (tiny-2000: Tiny, 2,000 updates, batches of 32),
both splits, seeds 0, 1 and 2, on 8 threads with a load average of 8.97 when it started and
10.78 when it ended, on 12 cores. Each row is right of the 260 authored slips, with its 95%
Wilson interval, and the paired difference from the rule (the arm's share right minus the
rule's, Bonett and Price's interval, on the same slips).

| Arm | Right of 260 | Interval | Minus the rule | Its interval |
| --- | --- | --- | --- | --- |
| The rule | 204 | 0.731 to 0.830 | | |
| Counted corrector, new words | 207 | 0.743 to 0.841 | +0.012 | −0.030 to 0.053 |
| Counted corrector, known words | 205 | 0.735 to 0.834 | +0.004 | −0.036 to 0.044 |
| GPT held to the list, new words, seed 0 | 158 | 0.547 to 0.665 | −0.177 | −0.242 to −0.109 |
| GPT held to the list, new words, seed 1 | 156 | 0.539 to 0.658 | −0.185 | −0.247 to −0.119 |
| GPT held to the list, new words, seed 2 | 145 | 0.497 to 0.617 | −0.227 | −0.293 to −0.158 |
| GPT held to the list, known words, seed 0 | 175 | 0.614 to 0.727 | −0.112 | −0.175 to −0.046 |
| GPT held to the list, known words, seed 1 | 177 | 0.622 to 0.734 | −0.104 | −0.169 to −0.037 |
| GPT held to the list, known words, seed 2 | 175 | 0.614 to 0.727 | −0.112 | −0.176 to −0.046 |
| GPT free, new words, seed 0 | 33 | 0.092 to 0.173 | −0.658 | −0.716 to −0.589 |
| GPT free, known words, seed 1 | 48 | 0.142 to 0.236 | −0.600 | −0.659 to −0.532 |

**New words** means no test word, in any form of slip, was in the training lines: the case of a
word the library gains after training. **Known words** means every word, test words included,
was in the training lines as itself and with slips made by code, with any training slip equal
to or one edit from an authored or development slip removed. The free GPT's other seeds are on
the page; they are as far below the rule. In a clean query, a word in one passage only is spelt
correctly and is right only if nothing is offered: a free GPT that writes such a word back as it
was typed is counted as offering a correction, so that item counts as wrong. The training lines
of both splits include each word in one passage typed as itself (`word>word.`), which may push
the free GPT that way; how often it did so was not measured separately.

The pass rule was written before any run. There are exactly two primary comparisons: the
counted corrector (new words) against the rule, and the GPT held to the list (new words)
against the rule. An arm is "better than the rule" only if the paired verdict on the 260 slips
is that it was right more often, for each of seeds 0, 1 and 2, and it was also right more
often than the rule on the development slips at each seed. By that rule:

- The counted corrector was right on 16 slips the rule got wrong and wrong on 13 the rule got
  right; McNemar's exact p was 0.71. The two cannot be told apart on these slips, so the
  counted corrector was **not shown to be better** than the rule. That is not the same as
  doing equally well.
- The GPT held to the list was right less often than the rule at every seed, and was also
  behind on the development slips at every seed, so it was **worse** than the rule on this
  test.

Of the slips beyond the rule's limit, which neither the rule nor the counted corrector can
reach, the GPT held to the list got 3 right at each new-words seed and 8 to 10 at the
known-words seeds.

### What this rests on

- **One word list.** The words are those of the lab's built-in sample ("Being ready", 82
  non-empty lines): 1,056 words of 3 letters or more, of which 430 are in at least 2 lines and
  so offerable, and 626 in one line only. A person's own library would give other numbers.
- **Slips an AI agent wrote, not people's typing.** The 260 slips were written by an agent that
  had not seen the code that makes the training slips, and checked by a second, which fixed or
  replaced 10. No person typed them into a search box, and which slips people make, and how
  often, was not measured (Outpost keeps no search log). 50 of the slips are of kinds the code
  never makes: an extra letter that is not a double (25) and a spelling by sound (25). On those
  50 the rule and the counted corrector were each right on 25.
- **A ceiling every arm shares.** Of the 260 slips, 32 lie beyond the rule's limit, and on 84
  another offerable word is as near as the meant one or nearer, so the order decides. Both
  counts were worked out and committed before any arm read the test.
- **130 words twice.** The 260 slips are two of each of 130 test words, so they are not
  independent, and the paired verdict is a little surer than the words allow. The page shows the
  difference resampled over words beside each verdict; it never changes the verdict.
- **Read once.** The authored test's 350 items (with clean queries, real-word errors and 30
  nonsense strings) were read once, and each look was counted in the lab-wide count of looks
  at held-out cases: none of the 699 cases the ledger counts (the 350 items, and 349 distinct
  beginnings among the 427 completion cases below, since two words can begin alike) had been
  looked at before the read, and every one once after it. The
  test is not read again: the reference arm below is measured on development slips only.
- **A busy Mac.** Other agents were working on the same computer; every time below has its
  load beside it.

## How the examples are made

The 430 offerable words are split by word, with a fixed seed: 130 test words, 65 development
words and 235 training words; the other 626 words are training words only. "battery" is
pinned to the test words, so the worked example on the page is one no model trained on. For
each training word, code makes one slip of each kind, named on the page: one letter dropped,
one doubled, two side by side swapped, one replaced by a neighbouring key on a UK keyboard,
the first letter replaced by a neighbouring key (Outpost's "vattery"), one replaced by any
letter, and two slips at once. A slip that comes out as an offerable word, or as the same
string as another kind's slip of that word, is dropped and counted. Strings with no offerable
word within 3 edits are added with the answer nothing, so the GPT can learn to offer nothing.
This gave 7,512 training lines for the new-words split and 7,536 for the known-words split.
The kinds of slip are an assumption about how people slip, not a measurement.

Those are the lines the read's models were trained on. Since 29 December 2026 the code also
leaves out, in both splits, every line but a word typed as itself whose typed word is a word of
a query the test scores, and no line answered with nothing is such a word: 7,502 lines for new
words and 7,534 for known words. A run started in the lab now trains on these; a run trained
before keeps its own lines and its own counts.

The 65 development words give 444 development slips, made the same way with a seed of their
own. Every setting was chosen on them, never on the test. On 29 December 2026, after the read,
3 development slips were found to be the same strings as words in queries the test scored (2
authored slips and a word of 1 nonsense string), and they were removed, leaving 441; no result
changed direction. The code now leaves out any development slip equal to a word of a query the
test scores, where the slips are made.

## Development decides, the test reports

Four settings of the GPT were written down before any was run, each trained at seeds 0, 1 and
2, and the one with the highest median of development slips right, held to the list, on new
words, was chosen: tiny-2000 (median 253 of 444), ahead of tiny-4000 (234), tiny-8000 (203)
and tiny-8000 with batches of 64 lines (196). More updates gave fewer right. The setting was
then frozen in a commit of its own, and only after that was the test read.

The frozen record is kept as it was, on the 444. Worked out again on the 441 from the offer each
arm made on each slip, which the recorded run keeps, with nothing trained again: tiny-2000's
median is still 253, and each other setting's is at most its figure above, so the choice
stands. On the 441 the rule was right on 361 and the counted corrector (new words) on 394; the
GPT held to the list (new words) on 251, 253 and 264, fewer than the rule at every seed, so the
pass rule's development clause gives the same answer. The curves at each check, the other
settings' medians and the times per answer were counted on all 444 and are kept as measured.

A falling loss is not a better corrector: the curve on the page shows the loss falling while
the development slips right stay below the rule's line.

## Trained again on clean lines

On 29 December 2026, after the read, the training lines whose typed word is a word of a query
the test scores were taken out: 8 of the new-words lines (7 whose typed word is one of 5
authored slips, 1 whose typed word is a word of a nonsense string) and 2 of the known-words
lines (each a word of a nonsense string), with 2 lines answered with nothing fewer, since there
is one for each line with a letter dropped. They were there because the known-words split's
step that keeps out held-back slips was never applied to the new-words split, which kept out the
test and development words but not a training word's slip that happens to be the same string
as an authored slip; and the slips that step kept out never included the words of the nonsense
strings. The frozen setting, tiny-2000, was then trained again on the owner's Mac, on its
processor, through the lab's own run path: both splits, seeds 0, 1 and 2, with the frozen
settings, nothing chosen again or tuned. The new models were scored on the 441 development
slips only; the authored test was not read again. Each row is development slips right of 441.

| Arm | Recorded run | Trained again |
| --- | --- | --- |
| The rule | 361 | 361 |
| Counted corrector, new words | 394 | 394 |
| Counted corrector, known words | 392 | 392 |
| GPT held to the list, new words, seed 0 | 251 | 243 |
| GPT held to the list, new words, seed 1 | 253 | 243 |
| GPT held to the list, new words, seed 2 | 264 | 246 |
| GPT held to the list, known words, seed 0 | 279 | 295 |
| GPT held to the list, known words, seed 1 | 289 | 283 |
| GPT held to the list, known words, seed 2 | 300 | 283 |
| GPT free, new words, seed 0 | 70 | 78 |
| GPT free, new words, seed 1 | 74 | 85 |
| GPT free, new words, seed 2 | 79 | 78 |
| GPT free, known words, seed 0 | 110 | 99 |
| GPT free, known words, seed 1 | 103 | 102 |
| GPT free, known words, seed 2 | 105 | 106 |

The rule reads only the word list, so it is unchanged; the counted correctors, made again from
the clean lines' slips, were right on the same numbers as before. Every arm stands on the same
side of the rule as before, so the pass rule's development clause gives the same answer at
every seed. Each figure is one run per seed. Taking lines out changes which line each update
draws, so each run differs from its first update on; how much of a change comes from the lines
taken out and how much from the other draws was not measured. On these slips the recorded run's
three new-words seeds already differed by 13. Training the six models took 136.9 s in all,
21.07 to 22.13 s each, on 8 threads, with a load average of 4.23 when it started and 5.96 when
it ended, on 12 cores.

## Completing the last word

Completion is the second job: given the first letters of a word, the word. For each test word,
every beginning from 2 letters to one short of the word was a case: 427 beginnings of 130
words. The rule's [prefix index](../glossary.md#prefix-index) put the word first on 281 and
among the first three on 380; a counted three-letter model on 269 and 367
([correct at 1 and at 3](../glossary.md#correct-at-k-correct-at-1-correct-at-3)). The GPT was not trained to complete.

These completion counts were not a blind read: before the settings were frozen, a stand-in read
made for the page scored both completion arms on the test words' beginnings, and the builder
saw the rule's count. Neither arm has a setting chosen on anything, and their code did not
change before the one read, which gave the same counts. Completion is not part of the pass
rule.

## What it costs

Each Tiny GPT has 107,008 parameters, 428,032 bytes as 32-bit numbers. Training the six models
of the read took 24.08 to 81.49 s each on 8 threads, and 226.7 s in all; the lab's whole
process peaked at 1,299,480,576 bytes of memory. Time to answer one word, one at a time after
5 to warm up, on 8 threads with a load average of 10.48 before and 9.96 after: the rule a
median of 0.60 ms, the counted corrector 0.60 ms, the GPT held to the list 4.86 ms and free
3.56 ms. Outpost's box waits 140 ms after typing stops before it asks (as recorded on 25
December 2026); every arm here answered well inside that on this Mac. None was timed on a
Raspberry Pi, a phone or inside Outpost.

## A prompted local chat model, on development slips only

Measured once, on 29 December 2026: `qwen3:0.6b` and `qwen3:1.7b` in the Ollama on this computer,
each asked with one fixed prompt to give the word each development slip was meant to be, one
call a slip after 5 warm-up calls, temperature 0, thinking off, the reply held to a JSON object
with one field. They are not given the library's word list. This is a **reference**, not a
candidate: it never enters the pass rule.

**These figures are from the development slips, not the authored test, and are not comparable
with the one read above.** The design asked for one more read of the authored test for this
arm; that was not done, because the lesson's test is read once. The 3 development slips that
are also words of queries the test scored (made from a development word, not a test word) were
sent in this measurement, before that was seen, and then taken out of its record unread; the
development slips now leave them out where they are made, so 441 slips are counted.

| Model | Right of 441 | Interval | The rule, same slips | Minus the rule | Median time | Within 140 ms |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3:0.6b` | 98 | 0.186 to 0.263 | 361 | −0.596 | 64 ms | 428 of 441 |
| `qwen3:1.7b` | 121 | 0.235 to 0.318 | 361 | −0.544 | 154 ms | 184 of 441 |

On these slips the rule was right more often than each model: the rule alone was right on 266
slips and `qwen3:0.6b` alone on 3; against `qwen3:1.7b`, 244 and 4. The most common reply was the
slip itself, given back unchanged: 208 of the replies of `qwen3:0.6b` and 183 of
`qwen3:1.7b`. The times are the lab's clock from sending a call to its last byte, with the load
average 4.15 to 6.78 for the first model and 6.96 to 23.71 for the second, on 12 cores; Ollama
counted a median of 57.3 ms and 135.1 ms of its own. The load average rose to 23.71 on 12 cores
while `qwen3:1.7b` ran, so its times, and its 184 within 140 ms, are a busy computer's; a quiet
one would give other times. The prompt was written once and not changed after any reply was
read, so this shows what these two models did when asked plainly, not the best a chat model
could do: another prompt, or the word list in the prompt, might do better, and that was not
measured.

## The export boundary

Nothing from this lesson is exported, and nothing is in Outpost. The design allowed an export
phase, with the owner's approval, only if the GPT held to the list was better than the rule by
the pass rule; it was worse, so the lab has no reason to export it. A counted corrector better
than the rule would be a change to Outpost's rule, not a model to export, and it was not shown
to be better. For Outpost to use any arm here it would need, as this repository records it: a
second model slot and a manifest field for a model that writes text (the GPT), and a word list
kept in step with the library, with the rule that no word only another household's passages
hold is offered (every arm). None of these is in Outpost.

## See it

On `/narrow`: **What was measured** leads with the read and its two conclusions; **The job**
draws Outpost's search route as this repository records it; **Measured before** sets the
distillation lesson's topic result beside the sums the Tiny GPT learnt; **The examples**,
**The baselines**, **Train the GPT** and **Score it once** let you do each step here; **What it
costs** sets the sizes and times beside Outpost's wait; **Read it** asks a trained run about
one word and shows the beam's three words; **A local chat model** shows the reference
measurement and lets you make one, with a button that lists the local models and one that
asks.

## Read it

- `server/modellab/narrow/rule.py`: the rule and the prefix index, written again.
- `server/modellab/narrow/counted.py`: the counted corrector and the three-letter completer.
- `server/modellab/narrow/evaluate.py`: the scores and the pass rule.
- `server/modellab/narrow/reference.py`: the prompted reference arm and its fixed prompt.

The committed records are checked offline, with no model and no network:

```bash
cd server
uv run --offline pytest tests/test_narrow_final_record.py tests/test_narrow_reference_record.py -q -n0
```

## Common misunderstandings

- **"The counted corrector is as good as the rule."** It was not shown to be better; that is
  all. 16 slips against 13 cannot tell the two apart.
- **"A small model cannot learn spelling."** This one, trained this way on these lines, was
  right less often than the rule on these slips. More data, another model or another task
  might differ; that was not measured.
- **"The chat model would do well with a better prompt."** Perhaps; one prompt was measured,
  on development slips only, and it was below the rule.
- **"Better than the rule here means better for Outpost."** The test is one word list and
  slips an agent wrote. Nothing here was measured on people's typing or inside Outpost.
