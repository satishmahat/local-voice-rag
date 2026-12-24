(() => {
  const script = document.currentScript;
  const configuredBase =
    window.ASSISTANT_API_BASE ||
    (script && script.dataset ? script.dataset.apiBase : "") ||
    "";
  const apiBase = String(configuredBase).replace(/\/$/, "");

  const form = document.getElementById("setup-form");
  const urlInput = document.getElementById("site-url");
  const nameInput = document.getElementById("company-name");
  const contactInput = document.getElementById("contact");
  const setupButton = document.getElementById("setup-button");
  const setupError = document.getElementById("setup-error");
  const currentSite = document.getElementById("current-site");
  const currentSummary = document.getElementById("current-summary");
  const progressPanel = document.getElementById("progress-panel");
  const progressMessage = document.getElementById("progress-message");
  const progressDetail = document.getElementById("progress-detail");
  const progressBar = document.getElementById("progress-bar");
  const steps = Array.from(document.querySelectorAll(".step"));
  const previewPanel = document.getElementById("preview-panel");
  const pageList = document.getElementById("page-list");
  const extraForm = document.getElementById("extra-form");
  const extraFile = document.getElementById("extra-file");
  const extraList = document.getElementById("extra-list");
  const rebuildButton = document.getElementById("rebuild-button");
  const testForm = document.getElementById("test-form");
  const testQuestion = document.getElementById("test-question");
  const testAnswer = document.getElementById("test-answer");
  const setupState = document.getElementById("setup-state");

  function apiUrl(path) {
    return `${apiBase}${path}`;
  }

  function showError(message) {
    setupError.hidden = !message;
    setupError.textContent = message || "";
  }

  async function readJson(response) {
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = payload.detail || "The request failed.";
      throw new Error(typeof detail === "string" ? detail : "The request failed.");
    }
    return payload;
  }

  function renderPages(pages) {
    pageList.innerHTML = "";
    if (!pages.length) {
      pageList.textContent = "No pages have been saved yet.";
      return;
    }
    pages.forEach((page) => {
      const item = document.createElement("article");
      item.className = "page-card";
      const title = document.createElement("strong");
      title.textContent = page.title || page.url;
      const link = document.createElement("a");
      link.href = page.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = page.url;
      const preview = document.createElement("p");
      preview.textContent = page.preview || "";
      item.appendChild(title);
      item.appendChild(link);
      item.appendChild(preview);
      pageList.appendChild(item);
    });
  }

  function renderExtras(files) {
    extraList.textContent = files && files.length ? `Added files: ${files.join(", ")}` : "No extra files yet.";
  }

  function setSetupState(state, label) {
    if (!setupState) {
      return;
    }
    setupState.dataset.state = state;
    setupState.textContent = label;
  }

  function setStep(active) {
    const order = ["connect", "crawl", "verify"];
    const activeIndex = order.indexOf(active);
    steps.forEach((step) => {
      const index = order.indexOf(step.dataset.step);
      step.classList.toggle("is-active", index === activeIndex);
      step.classList.toggle("is-done", index < activeIndex);
    });
  }

  function setProgress(job) {
    if (!progressBar) {
      return;
    }
    const maxPages = Number(job.max_pages || 0);
    const fetched = Number(job.fetched || 0);
    let width = 8;
    if (job.stage === "embed" || job.stage === "store" || job.stage === "extras") {
      width = 82;
    } else if (job.status === "done") {
      width = 100;
    } else if (maxPages > 0) {
      width = Math.max(8, Math.min(78, Math.round((fetched / maxPages) * 78)));
    }
    progressBar.style.width = `${width}%`;
  }

  async function loadPages() {
    const payload = await readJson(await fetch(apiUrl("/setup/pages")));
    renderPages(payload.pages || []);
  }

  function applyStatus(status) {
    urlInput.value = urlInput.value || status.url || "";
    nameInput.value = nameInput.value || status.name || "";
    contactInput.value = contactInput.value || status.contact || "";
    if (status.knowledge_base) {
      currentSite.hidden = false;
      currentSummary.textContent = `${status.name} · ${status.url} · ${status.pages} pages · ${status.chunks} chunks`;
      previewPanel.hidden = false;
      renderExtras(status.extra_files || []);
      setStep("verify");
      setSetupState("idle", "Ready");
    } else {
      setStep("connect");
      setSetupState("idle", "Idle");
    }
    const job = status.job || {};
    if (job.status === "running") {
      progressPanel.hidden = false;
      setStep("crawl");
      setSetupState("crawling", "Crawling");
      setProgress(job);
      progressMessage.textContent = job.message || "Working...";
      const fetched = job.fetched || 0;
      const extracted = job.extracted || 0;
      progressDetail.textContent = job.current_url
        ? `${fetched} pages read, ${extracted} saved. ${job.current_url}`
        : "";
      setupButton.disabled = true;
      rebuildButton.disabled = true;
    } else {
      setupButton.disabled = false;
      rebuildButton.disabled = false;
      if (job.status === "error") {
        progressPanel.hidden = false;
        setSetupState("error", "Failed");
        progressMessage.textContent = job.message || "The build failed.";
        progressDetail.textContent = "";
      } else if (job.status === "done") {
        progressPanel.hidden = false;
        setStep("verify");
        setSetupState("idle", "Ready");
        setProgress(job);
        progressMessage.textContent = "Knowledge base ready.";
        const stats = job.stats || {};
        progressDetail.textContent = `${stats.pages || status.pages || 0} pages, ${stats.chunks || status.chunks || 0} chunks.`;
      }
    }
  }

  async function refreshStatus() {
    const status = await readJson(await fetch(apiUrl("/setup/status")));
    applyStatus(status);
    if (status.knowledge_base) {
      await loadPages();
    }
    return status;
  }

  async function pollUntilIdle() {
    while (true) {
      const status = await refreshStatus();
      if (!status.job || status.job.status !== "running") {
        if (status.job && status.job.status === "error") {
          showError(status.job.message || "The build failed.");
        }
        return status;
      }
      await new Promise((resolve) => setTimeout(resolve, 700));
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    showError("");
    setupButton.disabled = true;
    progressPanel.hidden = false;
    setStep("crawl");
    setSetupState("crawling", "Crawling");
    setProgress({ status: "running", stage: "crawl", fetched: 0, max_pages: 100 });
    progressMessage.textContent = "Starting the website crawl.";
    try {
      await readJson(
        await fetch(apiUrl("/setup"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: urlInput.value.trim(),
            name: nameInput.value.trim(),
            contact: contactInput.value.trim(),
          }),
        })
      );
      await pollUntilIdle();
    } catch (error) {
      showError(error.message || "The website could not be set up.");
      progressPanel.hidden = true;
      setupButton.disabled = false;
      setStep(currentSite.hidden ? "connect" : "verify");
      setSetupState("error", "Failed");
    }
  });

  extraForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!extraFile.files || !extraFile.files[0]) {
      return;
    }
    const body = new FormData();
    body.append("file", extraFile.files[0]);
    try {
      const payload = await readJson(
        await fetch(apiUrl("/setup/extra"), {
          method: "POST",
          body,
        })
      );
      extraFile.value = "";
      renderExtras(payload.extra_files || []);
    } catch (error) {
      showError(error.message || "The file could not be added.");
    }
  });

  rebuildButton.addEventListener("click", async () => {
    showError("");
    progressPanel.hidden = false;
    setStep("crawl");
    setSetupState("crawling", "Crawling");
    try {
      await readJson(await fetch(apiUrl("/setup/rebuild"), { method: "POST" }));
      await pollUntilIdle();
    } catch (error) {
      showError(error.message || "The knowledge base could not be rebuilt.");
      setSetupState("error", "Failed");
    }
  });

  testForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = testQuestion.value.trim();
    if (!question) {
      return;
    }
    testAnswer.hidden = false;
    testAnswer.textContent = "Thinking...";
    try {
      const payload = await readJson(
        await fetch(apiUrl("/ask"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            session_id: "setup-test",
            speak: false,
            stream: false,
          }),
        })
      );
      testAnswer.textContent = payload.answer || "No answer was returned.";
    } catch (error) {
      testAnswer.textContent = error.message || "The question could not be answered.";
    }
  });

  refreshStatus().catch((error) => {
    showError(error.message || "The setup status could not be loaded.");
  });
})();
