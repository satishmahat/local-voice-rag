# Neutrotex local voice assistant

A fully local assistant that answers questions from Neutrotex website content. Phase 1 builds the knowledge base. Phase 2 answers text questions. Phase 3 adds speech recognition and spoken answers. Phase 4 adds the web interface. Later phases add evaluation and logging.

## Requirements

- Python 3.11 or newer
- Internet access for the first crawl and the first embedding-model download
- [Ollama](https://ollama.com/) for local text answers
- About 16 GB RAM. A GPU is used automatically when CUDA is available.

## Setup

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.voice --setup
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

## Phase 2: text questions

Install Ollama, then pull the default model:

```powershell
ollama pull qwen2.5:3b-instruct
```

If `ollama` is not on PATH, use the installed executable:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b-instruct
```

Start a chat loop:

```powershell
python -m app.chat
```

Ask a question, then a follow-up such as "Who is the CEO of Neutrotex?" and "Where did he study?". Type `/reset` to clear memory and `/quit` to exit.

Ask one or more questions without the interactive loop:

```powershell
python -m app.chat --question "Who is the CEO of Neutrotex?" --question "Where did he study?"
python -m app.chat --question "What is the capital of France?"
```

The assistant retrieves the top 4 chunks. If the best similarity score is below `retrieval.min_score`, it skips the language model and says it does not know, then suggests contacting `info@neutrotex.com`. Answers use only the retrieved company context. A larger model can be selected by changing `llm.model` in `config.yaml`, for example to `qwen2.5:7b-instruct`.

## Phase 3: voice

Install the speech packages with the requirements file, then download the Piper runtime and English voice:

```powershell
python -m pip install -r requirements.txt
python -m app.voice --setup
```

The voice is `en_US-ljspeech-medium`, trained on public-domain LJSpeech recordings. The default lessac voice is not used, because its training license is limited to research use. Piper itself is the MIT-licensed `2023.11.14-2` runtime.

Create a sample spoken question, transcribe it, and write the spoken answer:

```powershell
python -m app.voice --make-sample data/logs/sample-question.wav --sample-text "Who is the CEO of Neutrotex?"
python -m app.voice --audio data/logs/sample-question.wav --out data/logs/sample-answer.wav
```

The command prints the transcript, the answer text, each spoken sentence, and the time until the first audio chunk. Open `data/logs/sample-answer.wav` to hear the reply.

Use the microphone:

```powershell
python -m app.voice --mic --play
```

Press Enter to stop recording. To talk in a loop:

```powershell
python -m app.voice --play
```

Press Enter with an empty line to record, or type a question. Type `/quit` to exit.

Speech recognition uses faster-whisper `small.en` with Silero voice activity detection, so leading and trailing silence is trimmed. On CPU it uses int8. If CTranslate2 can see a CUDA GPU, it uses the GPU automatically. Spoken answers are generated one sentence at a time while the language model is still streaming. Markdown, URLs, and symbols are removed before synthesis, and email addresses are spoken as words.

## Phase 4: web interface

Start the server:

```powershell
python -m app.server
```

Open `http://127.0.0.1:8000/` in a browser. Type a question and press Ask, or hold **Hold to talk**, speak, and release. The page shows the conversation, a thinking indicator, and plays the spoken answer as sentences arrive.

The API is:

- `GET /health` reports whether the knowledge base and Ollama are available.
- `POST /ask` accepts JSON with `question`, optional `session_id`, `speak`, and `stream`.
- `POST /ask-voice` accepts multipart audio and returns the transcript plus streamed sentence audio.
- `POST /reingest` rebuilds the knowledge base.

The frontend calls these paths relative to the page origin. To embed the assistant on another site, allow that origin in `server.cors_origins` and set `window.NEUTROTEX_API_BASE` to the assistant server URL before `app.js` loads. The page itself does not hard-code a localhost URL.

Example text request:

```powershell
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"Who is the CEO of Neutrotex?\",\"speak\":false,\"stream\":false}"
```

## Tests

```powershell
python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3 tests.test_phase4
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

**Ollama is not reachable.** Start the Ollama app, confirm `http://127.0.0.1:11434` responds, and pull `qwen2.5:3b-instruct`.

**The first answer is slow.** Ollama loads the model on the first question. Later questions are faster while the model stays in memory. CPU generation is slower than GPU generation, and that is expected.

**A company question returns "I don't know".** Check retrieval with `python scripts/check_retrieval.py "your question"`. If the best score is below `retrieval.min_score` in `config.yaml`, the language model is skipped.

**The microphone is blocked or missing.** Allow microphone access for the terminal or Python, then run `python -m app.voice --mic` again. You can also test with a WAV file and `--audio`.

**The first transcription is slow.** The first run downloads the faster-whisper `small.en` model into `models/whisper`. Later runs reuse that local copy. On CPU, `small.en` is more accurate and slower than `base.en`, which can be selected in `config.yaml`.

**Piper cannot start.** Run `python -m app.voice --setup` and confirm `models/piper/runtime` contains `piper.exe`. If Windows Application Control blocks that executable, speech synthesis cannot run until the policy allows it.

**Spoken answers start late.** The first reply also loads Whisper when the question comes from audio, and Ollama may still be loading. Later replies are faster. CPU transcription and first-token generation are the usual bottlenecks.

**The browser cannot use the microphone.** Open the page from `http://127.0.0.1:8000/`, allow microphone access, and hold the talk button. Typed questions work without a microphone.

**The page loads but answers fail.** Check `GET /health`. If Ollama is down, start it. If the knowledge base is missing, run `python -m app.ingest`.

**A later site cannot call the API.** Add that site's origin to `server.cors_origins` in `config.yaml`, restart the server, and set `window.NEUTROTEX_API_BASE` on the embedding page.

Evaluation and logging are part of a later phase.
