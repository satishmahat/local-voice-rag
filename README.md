# Neutrotex local voice assistant

A fully local assistant that answers questions from Neutrotex website content. Phase 1 builds the knowledge base. Later phases add text answers, voice, a web UI, and evaluation.

## Requirements

- Python 3.11 or newer
- Internet access for the first crawl and the first embedding-model download
- About 16 GB RAM. A GPU is used automatically when CUDA is available.

## Setup

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, the default PyTorch wheel uses the CPU. That works on a laptop without a GPU. If this machine has an NVIDIA GPU and you want embeddings to use it, install the CUDA build after the requirements:

```powershell
python -m pip install --upgrade torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

The app selects CUDA automatically when that build can see the GPU. If Windows Application Control blocks the CUDA libraries, keep the CPU build. Embedding still works, just more slowly.

Playwright is used only when a page does not expose enough text in the HTML. Install the browser when you want that fallback:

```powershell
python -m playwright install chromium
```

## Phase 1: build the knowledge base

```powershell
python -m app.ingest
```

This crawls `https://neutrotex.com/`, including blog and portfolio pages, stays on the same domain, respects `robots.txt`, waits between requests, and stops at the `max_pages` limit in `config.yaml`.

It then:

- extracts the main text, title, and URL of each page, and keeps company facts that the main-text extractor drops, such as team roles, FAQ answers, and contact details
- loads any `.txt`, `.md`, or `.pdf` files from `data/extra`
- splits the text into chunks of about 500 tokens with overlap
- embeds the chunks with `BAAI/bge-small-en-v1.5`
- stores them in a persistent ChromaDB database under `data/chroma`

Running the command again rebuilds the collection, so chunks are not duplicated.

To rebuild from the last saved crawl without visiting the site again:

```powershell
python -m app.ingest --from-cache
```

Use that after adding or changing files in `data/extra`.

## Check retrieval quality

```powershell
python scripts/check_retrieval.py "What services does Neutrotex offer?"
python scripts/check_retrieval.py "Who is the CEO of Neutrotex?"
python scripts/check_retrieval.py "How can I contact Neutrotex?"
python -m app.retrieve "Where is Neutrotex based?"
```

Each command prints the top 5 chunks with similarity score, page title, source, and text.

## Extra sources

Drop `.txt`, `.md`, or `.pdf` files into `data/extra`, then run ingest again.

LinkedIn profiles and company posts are not crawled. LinkedIn `robots.txt` disallows automated access for generic crawlers. If you have text you are allowed to use, save it as a file in `data/extra` and rebuild the knowledge base.

## Tests

```powershell
python -m unittest tests.test_phase1
```

## Settings

All paths, crawl limits, model names, chunk sizes, and retrieval settings live in `config.yaml`.

## Troubleshooting

**PowerShell blocks activation.** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate the virtual environment again.

**The embedding model download fails.** The first ingest downloads `BAAI/bge-small-en-v1.5`. Check the network connection and run `python -m app.ingest` again.

**Ingest is slow on CPU.** Embedding uses the GPU when a CUDA build of PyTorch can see it. On CPU it is slower, and that is expected. If a GPU is present but ingest logs `cpu`, install the CUDA wheel shown in Setup.

**Playwright reports a missing browser.** Run `python -m playwright install chromium`. Pages that already contain the main text do not need Playwright.

**Retrieval says the knowledge base is missing.** Run `python -m app.ingest` and wait until it prints the indexed chunk count.

**A page is missing from the results.** Confirm it is linked from the site or listed in the sitemap, then raise `scrape.max_pages` in `config.yaml` if the crawl stops early.

**Windows blocks a native library.** If import fails with "Application Control policy has blocked this file", the app uses the local ONNX embedding model instead of sentence-transformers. The first ingest downloads that model into `models/embeddings`.

**Playwright browsers were installed for this session only.** If JavaScript rendering is needed later and the browser is missing, run `python -m playwright install chromium` from the project environment.

Ollama, speech models, and the web server are part of later phases.
