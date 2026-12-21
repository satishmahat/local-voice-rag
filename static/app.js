(() => {
  const script = document.currentScript;
  const configuredBase =
    window.ASSISTANT_API_BASE ||
    window.NEUTROTEX_API_BASE ||
    (script && script.dataset ? script.dataset.apiBase : "") ||
    "";
  const apiBase = String(configuredBase).replace(/\/$/, "");

  const transcript = document.getElementById("transcript");
  const status = document.getElementById("status");
  const form = document.getElementById("text-form");
  const questionInput = document.getElementById("question");
  const askButton = document.getElementById("ask-button");
  const talkButton = document.getElementById("talk-button");

  const sessionId =
    window.crypto && window.crypto.randomUUID
      ? window.crypto.randomUUID()
      : `session-${Date.now()}`;

  let busy = false;
  let recorder = null;
  let chunks = [];
  let mediaStream = null;
  let audioContext = null;
  let playChain = Promise.resolve();

  function apiUrl(path) {
    return `${apiBase}${path}`;
  }

  function setBusy(nextBusy, label) {
    busy = nextBusy;
    askButton.disabled = nextBusy;
    questionInput.disabled = nextBusy;
    talkButton.disabled = nextBusy;
    status.hidden = !nextBusy;
    status.textContent = label || "Thinking...";
  }

  function addMessage(role, text, sources) {
    const item = document.createElement("article");
    item.className = `message ${role}`;
    item.textContent = text;
    if (sources && sources.length) {
      const sourceLine = document.createElement("span");
      sourceLine.className = "sources";
      sourceLine.appendChild(document.createTextNode("Sources: "));
      sources.forEach((source, index) => {
        if (index) {
          sourceLine.appendChild(document.createTextNode(" · "));
        }
        const link = document.createElement("a");
        link.href = source.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = source.url;
        sourceLine.appendChild(link);
      });
      item.appendChild(sourceLine);
    }
    transcript.appendChild(item);
    transcript.scrollTop = transcript.scrollHeight;
    return item;
  }

  function decodeBase64(value) {
    const binary = atob(value);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) {
      bytes[index] = binary.charCodeAt(index);
    }
    return bytes.buffer;
  }

  function playWav(buffer) {
    playChain = playChain.then(async () => {
      if (!audioContext) {
        audioContext = new AudioContext();
      }
      if (audioContext.state === "suspended") {
        await audioContext.resume();
      }
      const decoded = await audioContext.decodeAudioData(buffer.slice(0));
      await new Promise((resolve) => {
        const source = audioContext.createBufferSource();
        source.buffer = decoded;
        source.connect(audioContext.destination);
        source.onended = resolve;
        source.start();
      });
    });
    return playChain;
  }

  async function readEventStream(response, onEvent) {
    if (!response.body) {
      throw new Error("The server did not return a response stream.");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop() || "";
      for (const line of lines) {
        if (line.trim()) {
          await onEvent(JSON.parse(line));
        }
      }
    }
    if (pending.trim()) {
      await onEvent(JSON.parse(pending));
    }
  }

  async function handleAnswerStream(response, pendingAssistant) {
    let answerText = "";
    let sources = [];
    let heardAudio = false;
    await readEventStream(response, async (event) => {
      if (event.type === "transcript" && event.text) {
        addMessage("user", event.text);
      }
      if (event.type === "audio" && event.wav_base64) {
        if (!heardAudio) {
          heardAudio = true;
          status.textContent = "Speaking...";
        }
        playWav(decodeBase64(event.wav_base64));
      }
      if (event.type === "done") {
        answerText = event.answer || "";
        sources = event.sources || [];
      }
      if (event.type === "error") {
        throw new Error(event.message || "The assistant could not answer.");
      }
    });
    if (pendingAssistant) {
      pendingAssistant.remove();
    }
    addMessage("assistant", answerText || "No answer was returned.", sources);
    await playChain;
  }

  async function askText(question) {
    addMessage("user", question);
    setBusy(true, "Thinking...");
    try {
      const response = await fetch(apiUrl("/ask"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          session_id: sessionId,
          speak: true,
          stream: true,
        }),
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(detail || "The question could not be answered.");
      }
      await handleAnswerStream(response, null);
    } catch (error) {
      addMessage("assistant", error.message || "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  async function askVoice(blob) {
    setBusy(true, "Thinking...");
    try {
      const body = new FormData();
      const extension = blob.type.includes("ogg") ? "ogg" : "webm";
      body.append("audio", blob, `question.${extension}`);
      body.append("session_id", sessionId);
      const response = await fetch(apiUrl("/ask-voice"), {
        method: "POST",
        body,
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(detail || "The voice question could not be answered.");
      }
      await handleAnswerStream(response, null);
    } catch (error) {
      addMessage("assistant", error.message || "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!question || busy) {
      return;
    }
    questionInput.value = "";
    askText(question);
  });

  async function startRecording() {
    if (busy || recorder) {
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      addMessage("assistant", "This browser cannot record microphone audio.");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      addMessage("assistant", "Microphone access was denied or is unavailable.");
      return;
    }
    chunks = [];
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "";
    recorder = mimeType ? new MediaRecorder(mediaStream, { mimeType }) : new MediaRecorder(mediaStream);
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    };
    recorder.start();
    talkButton.classList.add("recording");
    talkButton.textContent = "Listening...";
  }

  function stopRecording() {
    if (!recorder) {
      return;
    }
    const active = recorder;
    recorder = null;
    talkButton.classList.remove("recording");
    talkButton.textContent = "Hold to talk";
    active.onstop = () => {
      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
      }
      const blob = new Blob(chunks, { type: active.mimeType || "audio/webm" });
      chunks = [];
      if (blob.size > 0) {
        askVoice(blob);
      }
    };
    if (active.state !== "inactive") {
      active.stop();
    }
  }

  talkButton.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    talkButton.setPointerCapture(event.pointerId);
    startRecording();
  });
  talkButton.addEventListener("pointerup", stopRecording);
  talkButton.addEventListener("pointercancel", stopRecording);
  talkButton.addEventListener("contextmenu", (event) => event.preventDefault());

  fetch(apiUrl("/health"))
    .then((response) => (response.ok ? response.json() : null))
    .then((payload) => {
      if (payload && payload.knowledge_base === false) {
        window.location.replace("/setup");
      }
    })
    .catch(() => {});

  fetch(apiUrl("/config"))
    .then((response) => (response.ok ? response.json() : null))
    .then((payload) => {
      if (!payload || !payload.name) {
        return;
      }
      const label = document.getElementById("company-name");
      const lede = document.getElementById("company-lede");
      if (label) {
        label.textContent = payload.name;
      }
      if (lede) {
        lede.textContent = `Hold the button to speak, or type a question. Answers come from ${payload.name} company information.`;
      }
      document.title = `${payload.name} Assistant`;
    })
    .catch(() => {});
})();
