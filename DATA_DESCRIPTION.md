# Data Description

This repository includes only the core inputs needed to inspect or rerun the CLAP adaptation pipeline.

## Included Files

- `articles_1-12_copy.json`: JSON article/text inputs used by `CLAP_batch_adapt.py`.
- `CLAP_texts.xlsx`: spreadsheet copy of the text/article material.
- `virtual_readers_copy.json`: JSON reader profile schema and the 18 reader profiles.
- `Readers1-18.xlsx`: spreadsheet copy of the reader profiles.

## Reader Schema

The reader design is a full factorial schema:

- `cognitive_style`: logical or experiential.
- `reading_motivation`: practical, learning, or entertainment.
- `k_reader`: prior-knowledge level, encoded as novice `0.2`, mid `0.5`, or expert `0.8`.

The full schema description is in `READER_SCHEMA.md`.

## Excluded Files

Generated result JSON files, Excel summaries, logs, blind-evaluation outputs, and exploratory method variants are intentionally excluded from this lightweight support package.
