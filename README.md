# CLAP Paper Supporting Materials

This lightweight repository contains the minimum code and input materials needed to support the CLAP method described in the paper.

The repository intentionally excludes generated experiment outputs, logs, ablation result folders, and exploratory analysis files. Those files are useful for internal development, but they make the paper support package harder to review.

## Contents

- `CLAP_batch_adapt.py`: core CLAP batch adaptation script.
- `articles_1-12_copy.json`: source text/article inputs used by the script.
- `virtual_readers_copy.json`: reader profiles in JSON form.
- `Readers1-18.xlsx`: spreadsheet version of the 18 reader profiles.
- `CLAP_texts.xlsx`: spreadsheet version of the text/article inputs.
- `READER_SCHEMA.md`: explanation of the reader schema.
- `DATA_DESCRIPTION.md`: short description of the included data files.
- `requirements.txt`: minimal Python dependencies.

## Environment

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The script calls a DeepSeek/OpenAI-compatible chat completion endpoint. Set credentials through environment variables before running it:

```bash
export DEEPSEEK_API_KEY="<set-your-key-outside-this-repository>"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
export DEEPSEEK_MODEL="deepseek-chat"
```

No API keys or local credential files are included.

## Basic Run

```bash
python CLAP_batch_adapt.py --article A01
```

By default, the script writes generated outputs to a local `results/` directory. Generated outputs are not included in this repository.

## Notes

This repository is intended as concise paper support material: method code, reader schema, and text inputs only.
