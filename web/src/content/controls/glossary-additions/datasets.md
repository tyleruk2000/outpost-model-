### Unicode normalisation (NFC)

Rewriting text so that characters which look the same are stored the same way. Normal
form C (NFC) decomposes each character and then composes it again, so an accented
letter becomes one code point whether it was typed as one or as a letter followed by a
combining accent. The lab's cleaning step `nfc` uses Python's `unicodedata.normalize`.
Source: Unicode Standard Annex #15, Unicode Normalization Forms
(https://unicode.org/reports/tr15/).

### Control character (Cc)

A character in Unicode's general category Cc, "a C0 or C1 control code": codes such as
the tab, line breaks and other invisible device controls left in some files. The lab's
cleaning step `control_characters` removes them except the tab and line breaks.
Source: Unicode Standard Annex #44, Unicode Character Database, General_Category values
(https://www.unicode.org/reports/tr44/).

### Format character (Cf, byte-order mark, zero-width space)

A character in Unicode's general category Cf, "a format control character": invisible
marks that affect layout or encoding, such as the byte-order mark (U+FEFF), the
zero-width space (U+200B) and the word joiner (U+2060). The lab's cleaning step
`invisible_characters` removes those three and keeps the zero-width joiner and
non-joiner. Source: Unicode Standard Annex #44, General_Category values
(https://www.unicode.org/reports/tr44/).

### MinHash (shingle, Jaccard similarity, near-duplicate detection)

A way to estimate how much two sets overlap without comparing them whole. Jaccard
similarity is the number of shared items divided by the number of distinct items in
both. MinHash keeps, for each of several hash functions, the smallest hash of any item;
two sets agree in each position with probability equal to their Jaccard similarity, so
the share of agreeing positions estimates it. For text the items are shingles, runs of
words in a row. The lab's `near_duplicates` step uses five-word shingles and 64 hash
functions (`server/modellab/datasets/cleaning.py`). Source: datasketch, MinHash
(https://ekzhu.com/datasketch/minhash.html).

### Web crawler (crawl, robots.txt)

A program that reads web pages and follows their links. Sites publish rules for
crawlers in a file named `/robots.txt` at the top of the site, saying which paths may
be read; the rules are not access control. The lab's Website pages source reads that
file first, obeys it and stays on one site under a path prefix
(`server/modellab/datasets/site.py`). Source: RFC 9309, Robots Exclusion Protocol
(https://www.rfc-editor.org/rfc/rfc9309.html).

### Hugging Face Hub

A website that hosts machine-learning datasets, models and demos. Each dataset is a
Git repository holding the files for its splits, often with a dataset card and a
dataset viewer. The lab searches it and reads chosen splits only when you press a
button that says so. Source: Hugging Face Hub documentation, Datasets Overview
(https://huggingface.co/docs/hub/datasets-overview).
