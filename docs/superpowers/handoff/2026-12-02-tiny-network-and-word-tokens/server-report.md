# Whole-word tokeniser server handoff

The native tokeniser fits on the first million code points of the training split.
Fitting reads one extra character to avoid adding half a word at that boundary.
Words group Unicode letters and numbers, plus attached combining marks. Every
other code point, including punctuation, spaces and line breaks, is a separate
piece. The most frequent pieces receive IDs first and ties use Unicode order.
The default capacity is 1,024 IDs, with a supported range of 2–8,192. ID 0 is
reserved for pieces absent from the fitted vocabulary, including whole words
over 256 UTF-8 bytes. Its decoded text is `�`. Decoding IDs of known pieces
reproduces the original text exactly.

`POST /api/tiny-laboratory/runs` accepts `recipe_tokeniser` with values `char` and
`word`. The two choices create separate runs with the same built-in source and
split rule. An omitted choice and an explicit `char` choice share the same
request identity, including for admissions recorded before the option existed.
Changing a word request to a character request with the same request ID returns
a conflict. A selected saved dataset and tokeniser keep their existing route.
Tiny responses include `tokeniser_type` from the recorded run. When an older
run lacks that recorded field, the response returns `null` for the type.

`POST /api/tokenisers` accepts `type: "word"` and optional `vocab_size`.
`POST /api/tokenisers/{id}/encode` also returns each word piece's half-open
code-point span in `spans`. Unknown pieces retain their original span.
`POST /api/tokenisers/compare` returns the word arm in its existing UTF-8 byte
span format. The native implementation is available as the `word_tokeniser`
source excerpt.

Word token shards go through the same child process and shard checks as byte-pair
shards. The child keeps each word together across input chunks and resumes at
completed piece boundaries. Runs save their exact tokeniser bytes as usual. The
saved-model, projection, target, debugger and frequency readers recognise the
word type. Bounded catalogue comparison and saved count models use the checked
word vocabulary loader.

The focused server regression run passed 119 tests covering tokenisers, Tiny,
saved comparison, frequency measurements and documentation. The final Tiny and
whole-word run passed 19 tests. It creates independent character and word runs
with matching split hashes, captures and reopens a real word-model update,
checks retry behaviour and compares the original character run before and after.

The full server run with local test connections enabled passed 3,426 tests and
skipped 17. Its one failure found a new screenshot before its README reference
was in place. After both were present, all 23 server documentation and Guides
tests passed, as did the three web guide catalogue tests. The focused legacy
identity test also passed after confirming that edited catalogue metadata could
previously change the displayed type of an older run.
