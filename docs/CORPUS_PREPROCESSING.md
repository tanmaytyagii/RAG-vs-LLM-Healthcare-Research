# Corpus preprocessing

Raw PMC JATS files can be supplied as .xml or .nxml in a corpus directory, alongside the original manifest. Existing PDF and TXT inputs still work. The original inputs remain read-only. The ingestion manifest lists byte SHA-256, text SHA-256, article identity, extraction mode and version, retained section IDs, excluded counts by section type, removed characters, and a whitespace/word-based token estimate. The token estimate is not model tokenization.

- **Auto** uses section-aware extraction for JATS and legacy extraction for PDF or TXT.
- **Legacy** reproduces the earlier JATS abstract/body flattening. It preserves historical PDF page handling and the character splitter.
- **Clean** removes classified material and concatenates retained blocks before character chunking.
- **Section** splits retained sections separately, adds bounded heading prefixes, and stores section ID, article ID, section type and heading in passage records.

Default exclusions are references, acknowledgments, funding and conflicts. `--exclude-section` replaces that list with explicitly named types. Methods, results, table rows and captions, supplement text and figure captions are retained where present. Footnotes and table rows can still lose relationships when long content spans the chunk budget. Neither mode reconstructs table spans or interprets external figures. Inline citation text is retained. PDF and TXT cleanup uses a conservative candidate trailing bibliography rule requiring an isolated heading and multiple numbered entries. Ambiguous text stays indexed with `structure_unverified`. Cleaned PDF fallback retains source file provenance, while exact page attribution is unavailable after concatenation.

Legacy passage IDs are derived from the source file hash, ordinal and text. Each mode produces stable IDs for the same source bytes and configuration. IDs can differ between modes because boundaries and content differ. Retained section IDs are document-tree positions. JATS files containing custom entity declarations or multiple article roots are rejected.

~~~bash
python scripts/reproduce.py --check-environment --corpus-dir /path/to/versioned-corpus
python scripts/reproduce.py --corpus-dir /path/to/versioned-corpus --preprocessing section
~~~
