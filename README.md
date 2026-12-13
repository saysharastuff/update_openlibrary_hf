# Open Library on Hugging Face

Explore Open Library's catalog without starting with a full dump download and a custom parser.

This project turns Open Library's author, edition, and work records into Parquet files on Hugging Face. It makes a large, community-built catalog easier to browse, study, and use in research and software projects.

**[Explore the dataset →](https://huggingface.co/datasets/sayshara/openlibrary)**

## Why put Open Library on Hugging Face?

Open Library publishes [monthly data dumps](https://openlibrary.org/developers/dumps). They are valuable source material, but working with the raw files means handling large compressed downloads and records whose fields and types vary.

The Hugging Face version gives people a more convenient starting point:

- **Look around first.** Browse records in the dataset viewer before writing code.
- **Start small.** Stream a few records in Python without downloading the entire collection.
- **Use familiar tools.** Parquet stores data by column and works with tools such as PyArrow, DuckDB, and the Hugging Face Datasets library.
- **Know what you are using.** The snapshot includes collection schemas, source checksums, record counts, and conversion versions.

You could use it to explore publication patterns, study subjects and languages represented in the catalog, connect authors with works and editions, or prototype search, recommendation, and metadata tools. It contains catalog metadata: names, titles, identifiers, subjects, and related descriptions and details.

Open Library supplies the catalog. This repository handles conversion and publication; it preserves missing information and makes its formatting choices explicit.

## Try the data

You can use the published dataset without installing or running this repository.

For a small Python example, install the [Datasets library](https://huggingface.co/docs/datasets/installation):

```bash
python -m pip install datasets
```

Then [stream](https://huggingface.co/docs/datasets/stream) five author records:

```python
from datasets import load_dataset

authors = load_dataset(
    "sayshara/openlibrary",
    "authors",
    split="train",
    streaming=True,
)

for record in authors.take(5):
    print(record.get("name"), record.get("key"))
```

Choose `editions` or `works` instead of `authors` to explore those collections. For repeatable research, use the `revision` argument to pin the dataset to a particular Hugging Face commit.

### Verified snapshot

The **November 30, 2026** source snapshot contains **115,143,338 records in 33 Parquet files**.

| Collection | What it describes | Records | Files |
| --- | --- | ---: | ---: |
| Authors | Author entries and associated metadata | 15,635,340 | 3 |
| Editions | Particular editions of books | 57,378,709 | 22 |
| Works | Entries that bring related editions together | 42,129,289 | 8 |

The full refresh was completed locally. Source dumps passed the archive's published checksums, all uploaded parts passed schema and row-count checks, and samples were read back from every published collection.

[Read the snapshot's provenance and checksums](https://huggingface.co/datasets/sayshara/openlibrary/blob/main/metadata/refresh_manifest.json). This is a dated snapshot; weekly synchronization is currently disabled.

## How the repository works

There are two levels of operation.

**The converter handles one collection at a time.** In `openlibrary_pipeline.py`, `fetch` downloads a current Open Library dump and archives it on Hugging Face. `convert` reads a local dump twice: first to work out a consistent set of columns and types, then to write and upload Parquet files in batches.

**The snapshot refresher coordinates a complete release.** `tools/refresh_snapshot.py` uses pinned source files and checksums, archives the original gzip files, and uploads converted collections to a staging branch. It checks the uploaded files' schemas and row counts before publishing all three collections together in one commit. Obsolete Parquet parts are removed in that same commit.

On Hugging Face, the output is organized as follows:

```text
main branch
├── authors/                 Author Parquet files
├── editions/                Edition Parquet files
├── works/                   Work Parquet files
└── metadata/                Schemas and snapshot provenance

backup/raw branch            Original gzip dumps
```

### How records are represented

- Missing values remain null.
- Nested lists and objects are stored as JSON strings; parse those strings when you need their contents.
- Mixed types and integers outside the signed 64-bit range are stored as text to preserve their values.
- Every Parquet part in a collection uses the same schema.
- Malformed JSON and non-object records are skipped. The published counts describe the converted records.

These choices make the catalog easier to work with; they do not resolve gaps or inconsistencies in the source metadata.

## Work on the code

Requires Python 3.11 or later. Create and activate a virtual environment, then install the pipeline dependencies:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The **14 regression tests** use tiny synthetic dumps and block external calls. They require no credentials. The **Offline pipeline checks** GitHub workflow runs them on pushes and pull requests.

| Start here | Purpose |
| --- | --- |
| [openlibrary_pipeline.py](openlibrary_pipeline.py) | Fetching, schema inference, conversion, and uploads |
| [tools/refresh_snapshot.py](tools/refresh_snapshot.py) | Coordinating the pinned, complete snapshot release |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Offline checks for types, missing values, schemas, and dry runs |
| [requirements.txt](requirements.txt) | Pipeline dependencies; the browsing example's `datasets` library is separate |
| [.github/workflows/](.github/workflows/) | Offline checks and data-refresh workflows |

### Commands and their effects

| Command | What happens |
| --- | --- |
| `python openlibrary_pipeline.py fetch --dry-run` | Describes planned transfers; no network access or file changes |
| `python openlibrary_pipeline.py convert /path/to/dump.txt.gz --config authors --dry-run` | Validates a local file using temporary Parquet output; no login or upload |
| `python openlibrary_pipeline.py fetch --only ol_dump_authors_latest.txt.gz --keep` | Downloads and archives the raw authors dump, retaining the local copy |
| `python openlibrary_pipeline.py convert ol_dump_authors_latest.txt.gz` | Converts the local dump and uploads that collection directly to `main` |
| `python tools/refresh_snapshot.py` | Runs the pinned, complete download-and-publication process |

Conversion dry runs still read the whole local file twice. Full dumps require substantial disk space, processing time, and network transfer. Parquet parts target roughly 3 GB of uncompressed Arrow data; individual batches can exceed that target.

For the core script, uploads use `HF_TOKEN` and `HF_REPO_ID`. The destination defaults to `sayshara/openlibrary` and must already exist. `fetch` removes its local raw file after upload unless `--keep` is supplied; conversion removes its temporary Parquet output after use.

### Notes for maintainers and coding agents

For code changes, start with the offline tests. The download, conversion, and refresh commands have the data-transfer effects listed above.

The snapshot script is pinned to **November 30, 2026** and **`sayshara/openlibrary`**. It does not use `HF_REPO_ID` to choose its destination. Review its source URLs, checksums, snapshot labels, staging branch, and destination together when preparing a later release.

`REFRESH_DATA_DIR` selects its working directory, which holds progress in `refresh-state.json`. Keep that directory to resume an interrupted run; use a fresh directory for a new refresh. The script checks the original dataset commit before publication to avoid overwriting concurrent changes.

Single-collection CLI uploads leave obsolete parts in place. Use the full snapshot publication path when replacing a complete collection set. The core archive helper splits raw files larger than 5 GiB into pieces; the snapshot refresher archives complete gzip files.

The **Refresh November 2026 snapshot** GitHub workflow is manual only. It has not yet completed a full hosted data run. The older **OpenLibrary to HuggingFace** workflow is disabled; enabling it also enables its Monday 09:00 UTC schedule. Its destination can be set with the repository variable `HF_REPO_ID`, and uploads use the repository secret `HF_TOKEN`.

## Source and scope

Credit for the catalog belongs to [Open Library](https://openlibrary.org/) and its contributors. See the [source dump documentation](https://openlibrary.org/developers/dumps) and the [published dataset card](https://huggingface.co/datasets/sayshara/openlibrary) for provenance and licensing information.

This project publishes catalog metadata. Book texts and cover images are outside this pipeline.
