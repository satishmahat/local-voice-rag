# Local company voice assistant

A fully local, English voice assistant that answers questions from a company website. It runs on the computer, uses open models, and does not call paid APIs while answering.

The included settings use Neutrotex as the sample company and `https://neutrotex.com/` as the sample website. The same project can answer from another company site after the settings are changed.

## Run it on your own computer

These steps set the assistant up from a copy of this project folder.

### 1. Install the prerequisites

- Python 3.11 or newer. On Windows, install it from [python.org](https://www.python.org/downloads/) and enable **Add python.exe to PATH**.
- [Ollama](https://ollama.com/) for the local language model.
- About 16 GB of RAM. A GPU is used automatically when CUDA is available. A CPU-only laptop works.
- Internet access for the first install, the first website crawl, and the first model downloads. After that, answering stays on the computer.

Check Python:

```powershell
python --version
```

On macOS or Linux, use `python3 --version` if `python` is not found.

### 2. Open the project folder

Copy or clone this project, then open a terminal in that folder.

```powershell
cd path\to\local-voice-model
```

### 3. Create the virtual environment and install packages

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.voice --setup
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.voice --setup
```

`python -m app.voice --setup` downloads the local Piper speech runtime and the English voice.

On Windows, the default PyTorch package uses the CPU. That is the right choice for a laptop without a GPU. If the computer has an NVIDIA GPU and embeddings should use it, install the CUDA build after the requirements:

```powershell
python -m pip install --upgrade torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

The app selects CUDA automatically when that build can see the GPU. If Windows Application Control blocks the CUDA libraries, keep the CPU build. Embedding still works, just more slowly.

Playwright is used only when a page does not expose enough text in the HTML. Install the browser when that fallback is needed:

```powershell
python -m playwright install chromium
```

### 4. Install the language model

Start Ollama, then pull the default model:

```powershell
ollama pull qwen2.5:3b-instruct
```

If `ollama` is not on PATH on Windows, use the installed executable:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b-instruct
```

A larger model can be selected later by changing `llm.model` in `config.yaml`, for example to `qwen2.5:7b-instruct`, and pulling that model.

### 5. Choose the company website

All runtime settings live in `config.yaml`. The checked-in values are the Neutrotex sample.

To use another company:

1. Set `company.name`, `company.contact_email`, and `company.fallback_contact`.
2. Set `company.contact_phones` if the site lists phone numbers.
3. Set `scrape.start_url` to the company homepage.
4. Set `scrape.allowed_hosts` to that site's domain, with and without `www` if both are used.
5. Set `scrape.sitemap_url` to the site's sitemap, usually the homepage URL plus `sitemap.xml`.
6. Set `vector_store.collection_name` to a short name for that knowledge base.
7. Update the sample questions in `eval/questions.yaml` so they match the new site.

The crawler stays on the configured domain, respects `robots.txt`, waits between requests, and stops at `scrape.max_pages`.

### 6. Build the knowledge base

```powershell
python -m app.ingest
```

This crawls the configured website, extracts page text, adds any `.txt`, `.md`, or `.pdf` files from `data/extra`, splits the text into chunks, embeds them, and stores them in `data/chroma`.

Run the same command again after changing the company settings or the extra files. The collection is rebuilt, so chunks are not duplicated.

To rebuild from the last saved crawl without visiting the site again:

```powershell
python -m app.ingest --from-cache
```

### 7. Start the assistant

```powershell
python -m app.server
```

Open `http://127.0.0.1:8000/` in a browser. Type a question and press Ask, or hold **Hold to talk**, speak, and release. The page shows the conversation, the source URLs under each answer, a thinking indicator, and plays the spoken answer as sentences arrive.

The host and port come from `server.host` and `server.port` in `config.yaml`.

### 8. Check the answers

Use questions whose answers appear on the configured website. For the included sample, try "Who is the CEO?", "How can I contact the company?", and an unrelated question such as "What is the capital of France?". An unrelated question should say it does not know and suggest the configured contact address.

Then run the evaluation script:

```powershell
python -m app.evaluate
```

## Knowledge base

The ingest command:

- extracts the main text, title, and URL of each page, and keeps company facts that the main-text extractor drops, such as team roles, FAQ answers, and contact details
- loads any `.txt`, `.md`, or `.pdf` files from `data/extra`
- splits the text into chunks of about 500 tokens with overlap
- embeds the chunks with `BAAI/bge-small-en-v1.5`
- stores them in a persistent ChromaDB database under `data/chroma`

## Check retrieval quality

```powershell
python scripts/check_retrieval.py "What services does the company offer?"
python scripts/check_retrieval.py "Who is the CEO?"
python -m app.retrieve "Where is the company based?"
```

For the included sample website, questions can name that company, for example "Who is the CEO of Neutrotex?".

Each command prints the top 5 chunks with similarity score, page title, source, and text.

## Extra sources

Drop `.txt`, `.md`, or `.pdf` files into `data/extra`, then run ingest again.

LinkedIn profiles and company posts are not crawled. LinkedIn `robots.txt` disallows automated access for generic crawlers. If you have text you are allowed to use, save it as a file in `data/extra` and rebuild the knowledge base.

## Text questions

Start a chat loop:

```powershell
python -m app.chat
```

Ask a question, then a follow-up. Type `/reset` to clear memory and `/quit` to exit.

Ask one or more questions without the interactive loop:

```powershell
python -m app.chat --question "Who is the CEO of Neutrotex?" --question "Where did he study?"
python -m app.chat --question "What is the capital of France?"
```

Those sample questions match the included Neutrotex knowledge base. Replace them with questions about the configured company.

The assistant retrieves the top 4 chunks. If the best similarity score is below `retrieval.min_score`, it skips the language model and says it does not know, then suggests contacting the address in `company.fallback_contact`. Answers use only the retrieved company context. Source URLs are printed under each answer.

## Voice

Create a sample spoken question, transcribe it, and write the spoken answer:

```powershell
python -m app.voice --make-sample data/logs/sample-question.wav --sample-text "Who is the CEO of Neutrotex?"
python -m app.voice --audio data/logs/sample-question.wav --out data/logs/sample-answer.wav
```

The command prints the transcript, the answer text, the source URLs, each spoken sentence, and the time until the first audio chunk. Open `data/logs/sample-answer.wav` to hear the reply.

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

The voice is `en_US-ljspeech-medium`, trained on public-domain LJSpeech recordings. The default lessac voice is not used, because its training license is limited to research use. Piper itself is the MIT-licensed `2023.11.14-2` runtime.

## Web interface

The API is:

- `GET /health` reports whether the knowledge base and Ollama are available.
- `GET /config` returns the configured company name and contact address.
- `POST /ask` accepts JSON with `question`, optional `session_id`, `speak`, and `stream`.
- `POST /ask-voice` accepts multipart audio and returns the transcript plus streamed sentence audio.
- `POST /reingest` rebuilds the knowledge base. Add `?from_cache=true` to rebuild from the last crawl.

The frontend calls these paths relative to the page origin. To embed the assistant on another site, allow that origin in `server.cors_origins` and set `window.ASSISTANT_API_BASE` to the assistant server URL before `app.js` loads. The page itself does not hard-code a localhost URL.

Example text request:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method POST -ContentType "application/json" -Body '{"question":"Who is the CEO of Neutrotex?","speak":false,"stream":false}'
```

## Logging and evaluation

Each answered question is appended to `data/logs/queries.jsonl`. A record includes the question, transcript when the question came from audio, answer, source URLs, and stage timings for transcription, retrieval, generation, speech synthesis, first audio, and the total.

The evaluation questions live in `eval/questions.yaml`. In-scope questions list expected keywords. Out-of-scope questions should produce an "I don't know" answer.

```powershell
python -m app.evaluate
python scripts/evaluate.py
```

The script prints each result and writes `data/logs/evaluation.json`. It exits with a non-zero status if any case fails. Update the YAML file when the assistant is pointed at another website.

## Tests

```powershell
python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3 tests.test_phase4 tests.test_phase5
```

## Settings

All paths, crawl limits, model names, chunk sizes, retrieval settings, logging, and evaluation paths live in `config.yaml`.

## Troubleshooting

**PowerShell blocks activation.** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate the virtual environment again.

**`python` is not recognized.** Install Python 3.11 or newer, enable the PATH option, and open a new terminal.

**The embedding model download fails.** The first ingest downloads `BAAI/bge-small-en-v1.5`. Check the network connection and run `python -m app.ingest` again.

**Ingest is slow on CPU.** Embedding uses the GPU when a CUDA build of PyTorch can see it. On CPU it is slower, and that is expected. If a GPU is present but ingest logs `cpu`, install the CUDA wheel shown in the setup steps.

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

**Piper cannot start.** Run `python -m app.voice --setup` and confirm `models/piper/runtime` contains `piper.exe` on Windows, or the `piper` executable on macOS and Linux. If Windows Application Control blocks that executable, speech synthesis cannot run until the policy allows it.

**Spoken answers start late.** The first reply also loads Whisper when the question comes from audio, and Ollama may still be loading. Later replies are faster. CPU transcription and first-token generation are the usual bottlenecks. On this CPU path, a spoken sample question can take a little over 3 seconds before the first audio is ready, mostly because transcription itself takes close to 2 seconds.

**The browser cannot use the microphone.** Open the page from `http://127.0.0.1:8000/`, allow microphone access, and hold the talk button. Typed questions work without a microphone.

**The page loads but answers fail.** Check `GET /health`. If Ollama is down, start it. If the knowledge base is missing, run `python -m app.ingest`.

**A later site cannot call the API.** Add that site's origin to `server.cors_origins` in `config.yaml`, restart the server, and set `window.ASSISTANT_API_BASE` on the embedding page.

**The answers still describe the sample company.** Change the company and crawl settings in `config.yaml`, then run `python -m app.ingest` so the knowledge base is rebuilt from the new website.

**An evaluation case fails after a website change.** Update `eval/questions.yaml` with questions and keywords from the new company content, then run `python -m app.evaluate` again.
