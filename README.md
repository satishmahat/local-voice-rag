# Local company voice assistant

A fully local, English voice assistant that answers questions from a company website. It runs on the computer, uses open models, and does not call paid APIs while answering.

Enter a company website in the setup page. The app crawls that site, builds a local knowledge base, and then answers by chat or voice from that content only. The checked-in sample settings still point at Neutrotex until a website is chosen in the setup page.

## Screenshots

These screenshots use the included sample website.

### Setup

![Setup page for choosing a company website](docs/screenshots/setup-overview.png)

The setup page takes a website URL, company name, and contact, then builds a local knowledge base.

![Extracted pages and extra source files](docs/screenshots/setup-pages.png)

![Setup test question answered from the indexed pages](docs/screenshots/setup-test.png)

### Assistant

![Assistant ready for a typed or spoken question](docs/screenshots/assistant.png)

![Assistant answer with source URLs](docs/screenshots/assistant-answer.png)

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

### 5. Start the assistant

```powershell
python -m app.server
```

Open `http://127.0.0.1:8000/setup` in a browser.

### 6. Enter the company website

On the setup page:

1. Enter the website URL.
2. Enter the company name.
3. Enter a contact email or phone number for questions the site does not answer.
4. Press **Build knowledge base**.

The crawler stays on that domain, respects `robots.txt`, waits between requests, and stops at `scrape.max_pages` in `config.yaml`. The page shows crawl progress, then the extracted pages. You can add a `.txt`, `.md`, or `.pdf` file if some company information is not on the website, rebuild, and try a test question.

When the preview looks right, open the assistant. Type a question and press **Send**, or hold **Hold to talk**, speak, and release. The page shows the conversation, the source URLs under each answer, a thinking indicator, and plays the spoken answer as sentences arrive.

Use **Change website** to point the assistant at another site.

The host and port come from `server.host` and `server.port` in `config.yaml`. Model names, crawl limits, and other runtime settings also stay in `config.yaml`.

### 7. Optional command-line ingest

The setup page is the normal way to choose a website. The command line still works:

```powershell
python -m app.ingest
```

This crawls the active website, extracts page text, adds extra files from `data/extra`, splits the text into chunks, embeds them, and stores them in `data/chroma`.

To rebuild from the last saved crawl without visiting the site again:

```powershell
python -m app.ingest --from-cache
```

### 8. Check the answers

Ask questions whose answers appear on the chosen website, then ask an unrelated question such as "What is the capital of France?". An unrelated question should say it does not know and suggest the contact entered during setup.

The sample evaluation file still matches the Neutrotex sample site. Update `eval/questions.yaml` before running evaluation for another website:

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
- `GET /config` returns the configured company name, contact, and website URL.
- `GET /setup/status` reports the current website and build progress.
- `POST /setup` starts a crawl from a website URL, company name, and contact.
- `GET /setup/pages` lists extracted pages.
- `POST /setup/extra` uploads an extra source file.
- `POST /setup/rebuild` rebuilds the knowledge base from the last crawl and extra files.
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
python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3 tests.test_phase4 tests.test_phase5 tests.test_setup
```

## Settings

All paths, crawl limits, model names, chunk sizes, retrieval settings, logging, and evaluation paths live in `config.yaml`.

## Troubleshooting

**PowerShell blocks activation.** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate the virtual environment again.

**`python` is not recognized.** Install Python 3.11 or newer, enable the PATH option, and open a new terminal.

**The embedding model download fails.** The first ingest downloads `BAAI/bge-small-en-v1.5`. Check the network connection and run `python -m app.ingest` again.

**Ingest is slow on CPU.** Embedding uses the GPU when a CUDA build of PyTorch can see it. On CPU it is slower, and that is expected. If a GPU is present but ingest logs `cpu`, install the CUDA wheel shown in the setup steps.

**Playwright reports a missing browser.** Run `python -m playwright install chromium`. Pages that already contain the main text do not need Playwright.

**Retrieval says the knowledge base is missing.** Open `/setup`, enter the website, and build the knowledge base. You can also run `python -m app.ingest`.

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

**The page loads but answers fail.** Check `GET /health`. If Ollama is down, start it. If the knowledge base is missing, open `/setup` and build it from the website URL.

**A later site cannot call the API.** Add that site's origin to `server.cors_origins` in `config.yaml`, restart the server, and set `window.ASSISTANT_API_BASE` on the embedding page.

**The answers still describe the sample company.** Open `/setup`, enter the new website, and build the knowledge base again.

**An evaluation case fails after a website change.** Update `eval/questions.yaml` with questions and keywords from the new company content, then run `python -m app.evaluate` again.
