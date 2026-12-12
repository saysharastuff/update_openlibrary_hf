# OpenLibrary Dataset Uploader

A Python pipeline for turning Open Library's author, edition, and work metadata dumps into consistently structured Parquet files on Hugging Face. It archives the raw dumps separately and publishes each converted collection with a schema description.

Published output: [sayshara/openlibrary](https://huggingface.co/datasets/sayshara/openlibrary).

**Status:** the conversion and dry-run paths have automated offline regression checks. The full download-and-upload pipeline has not been revalidated against current dumps. Scheduled synchronization is currently disabled; the published dataset is a snapshot, not a live feed.

## Setup

Requires Python 3.11 or later.

```bash
python -m venv .venv
# Activate .venv using the command for your shell, then:
python -m pip install -r requirements.txt
```

For uploads, set `HF_TOKEN` to a Hugging Face token with write access to your destination dataset. Set `HF_REPO_ID` to its `owner/name`; the default is `sayshara/openlibrary`. The destination dataset must already exist. Keep tokens in environment variables or GitHub secrets, never in source files.

The pipeline uses PyArrow, Requests, and huggingface_hub. It does not require a GPU, PyTorch, txtai, or pandas.

## Safe local checks

```bash
python -m unittest discover -s tests -v
python openlibrary_pipeline.py fetch --dry-run
python openlibrary_pipeline.py convert /path/to/ol_dump_authors_latest.txt.gz --dry-run
```

- The tests create tiny synthetic dumps and block external calls. They need no credentials.
- `fetch --dry-run` only describes planned operations: no downloads, authentication, uploads, or file changes.
- `convert --dry-run` reads an existing local dump and validates Parquet conversion in temporary files, which are removed afterward. It does not authenticate or upload, but still scans the entire local dump twice.
- Use `--config authors`, `--config editions`, or `--config works` if the local filename does not identify its collection.

## Full pipeline

These commands perform real downloads and uploads. Open Library dumps are large; allow substantial disk space, memory, runtime, and network transfer.

```bash
python openlibrary_pipeline.py fetch --only ol_dump_authors_latest.txt.gz --keep
python openlibrary_pipeline.py convert ol_dump_authors_latest.txt.gz
```

Repeat with `editions` or `works` as needed. `fetch --keep` retains the raw local dump for conversion; without `--keep`, fetch deletes its local copy after upload. Conversion uses temporary files and does not retain local Parquet output.

Raw dumps are archived on the destination's `backup/raw` branch. Converted files live under `authors/`, `editions/`, or `works/` on `main`. Schema files are uploaded under `metadata/`.

## GitHub Actions

The **Offline pipeline checks** workflow runs on pushes and pull requests. It runs only the small synthetic-data suite.

For the separate **OpenLibrary to HuggingFace** workflow:

1. Add the repository secret `HF_TOKEN` with write access to the destination dataset.
2. Optionally set the repository variable `HF_REPO_ID` (default: `sayshara/openlibrary`).
3. When ready for real transfers, enable the workflow and run it manually from Actions. Its configured schedule is Mondays at 09:00 UTC.

Updating the code does not constitute an end-to-end validation. Revalidate a real upload before describing the scheduled service as operational.

## Data handling and limitations

The converter scans each gzip dump twice: once for its complete schema and once to write batches. Missing values remain null. Fields with conflicting non-null types become text, preserving values without numeric precision loss. Nested lists and objects become JSON strings. Malformed JSON and non-object records are skipped.

Every Parquet part in a collection uses the same schema. Part sizes target approximately 3 GB of uncompressed Arrow data; a batch can exceed that target. Very large records or dumps can still exceed runner resources. The workflow does not currently prune obsolete output parts when a newer dump produces fewer parts.

This project handles Open Library metadata; it does not establish permission to redistribute book texts or other associated content. See [Open Library's data information](https://openlibrary.org/developers/dumps) for the source dumps and terms.
