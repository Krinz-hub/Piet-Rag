(() => {
  const sidebar = document.getElementById("sidebar");
  const sidebarOpenBtn = document.getElementById("sidebarOpenBtn");
  const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const newChatBtn = document.getElementById("newChatBtn");
  const threadList = document.getElementById("threadList");

  const messagesScroll = document.getElementById("messagesScroll");
  const messagesEl = document.getElementById("messages");
  const welcomeCard = document.getElementById("welcomeCard");
  const chatForm = document.getElementById("chatForm");
  const queryInput = document.getElementById("queryInput");
  const sendBtn = document.getElementById("sendBtn");
  const sendIcon = document.getElementById("sendIcon");
  const stopIcon = document.getElementById("stopIcon");

  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  const sourcesPanel = document.getElementById("sourcesPanel");
  const sourcesList = document.getElementById("sourcesList");
  const sourcesSub = document.getElementById("sourcesSub");
  const sourcesCount = document.getElementById("sourcesCount");
  const sourcesToggleBtn = document.getElementById("sourcesToggleBtn");
  const closeSourcesBtn = document.getElementById("closeSourcesBtn");
  const drawerBackdrop = document.getElementById("drawerBackdrop");

  const THREADS_KEY = "piet_ai_threads_v1";
  const THEME_KEY = "piet_rag_theme";
  const API_BASE = (window.PIET_API_URL || "").replace(/\/+$/, "");

  const state = {
    threads: [],
    activeThreadId: null,
    activeSources: [],
    isStreaming: false,
    abortController: null,
    health: { index_version: "", model: "" },
  };

  function isMobile() {
    return window.innerWidth <= 920;
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (theme === "dark") {
      themeIcon.textContent = "☀️";
      themeLabel.textContent = "Light mode";
    } else {
      themeIcon.textContent = "🌙";
      themeLabel.textContent = "Dark mode";
    }
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_) {}
  }

  const savedTheme = (() => {
    try {
      return localStorage.getItem(THEME_KEY);
    } catch (_) {
      return null;
    }
  })();
  applyTheme(savedTheme === "dark" ? "dark" : "light");

  themeToggleBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  function setSidebarOpen(open) {
    if (isMobile()) {
      sidebar.classList.toggle("mobile-open", open);
      sidebarBackdrop.hidden = !open;
    } else {
      sidebar.classList.toggle("collapsed", !open);
      sidebarBackdrop.hidden = true;
    }
  }

  // On desktop start open; on mobile start closed
  setSidebarOpen(!isMobile());

  sidebarOpenBtn.addEventListener("click", () => {
    if (isMobile()) {
      setSidebarOpen(!sidebar.classList.contains("mobile-open"));
    } else {
      setSidebarOpen(sidebar.classList.contains("collapsed"));
    }
  });
  sidebarCloseBtn.addEventListener("click", () => setSidebarOpen(false));
  sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));

  function loadThreads() {
    try {
      const raw = localStorage.getItem(THREADS_KEY);
      state.threads = raw ? JSON.parse(raw) : [];
    } catch (_) {
      state.threads = [];
    }
  }

  function saveThreads() {
    try {
      localStorage.setItem(THREADS_KEY, JSON.stringify(state.threads.slice(0, 20)));
    } catch (_) {}
  }

  function getActiveThread() {
    return state.threads.find((t) => t.id === state.activeThreadId) || null;
  }

  function ensureActiveThread(firstTitle) {
    let thread = getActiveThread();
    if (!thread) {
      thread = {
        id: `t_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        title: firstTitle.slice(0, 48),
        turns: [],
      };
      state.threads.unshift(thread);
      state.activeThreadId = thread.id;
      saveThreads();
      renderThreadList();
    }
    return thread;
  }

  function renderThreadList() {
    threadList.innerHTML = "";
    for (const t of state.threads) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `thread-item${t.id === state.activeThreadId ? " active" : ""}`;

      const span = document.createElement("span");
      span.className = "thread-title";
      span.textContent = t.title || "New chat";
      btn.appendChild(span);

      const del = document.createElement("span");
      del.className = "thread-del";
      del.textContent = "✕";
      del.title = "Delete chat";
      del.addEventListener("click", (e) => {
        e.stopPropagation();
        state.threads = state.threads.filter((x) => x.id !== t.id);
        if (state.activeThreadId === t.id) {
          startNewChat();
        } else {
          saveThreads();
          renderThreadList();
        }
      });
      btn.appendChild(del);

      btn.addEventListener("click", () => {
        loadThreadIntoView(t.id);
        if (isMobile()) setSidebarOpen(false);
      });
      threadList.appendChild(btn);
    }
  }

  function loadThreadIntoView(threadId) {
    if (state.isStreaming && state.abortController) {
      state.abortController.abort();
    }
    state.activeThreadId = threadId;
    const thread = getActiveThread();
    messagesEl.querySelectorAll(".msg-row").forEach((el) => el.remove());

    if (!thread || !thread.turns.length) {
      welcomeCard.hidden = false;
      sourcesToggleBtn.hidden = true;
      closeSources();
      renderThreadList();
      return;
    }

    welcomeCard.hidden = true;
    let lastSources = [];
    for (const turn of thread.turns) {
      createUserBubble(turn.question);
      const uiTurn = createAssistantTurn(turn.question);
      uiTurn.body.classList.remove("streaming-cursor");
      renderFormattedText(uiTurn.body, turn.answer, turn.sources || [], (rank) => {
        openSources(turn.sources || [], rank, `Sources for: "${turn.question.slice(0, 60)}"`);
      });
      attachTurnActions(uiTurn, turn.answer, turn.sources || [], turn.meta || {});
      if (turn.sources && turn.sources.length) {
        lastSources = turn.sources;
      }
    }
    state.activeSources = lastSources;
    sourcesCount.textContent = String(lastSources.length);
    sourcesToggleBtn.hidden = lastSources.length === 0;
    renderSourcesList(lastSources);
    renderThreadList();
    scrollToBottom();
  }

  function startNewChat() {
    if (state.isStreaming && state.abortController) {
      state.abortController.abort();
    }
    state.activeThreadId = null;
    state.activeSources = [];
    messagesEl.querySelectorAll(".msg-row").forEach((el) => el.remove());
    welcomeCard.hidden = false;
    sourcesToggleBtn.hidden = true;
    sourcesCount.textContent = "0";
    renderSourcesList([]);
    closeSources();
    renderThreadList();
    queryInput.focus();
  }

  newChatBtn.addEventListener("click", () => {
    startNewChat();
    if (isMobile()) setSidebarOpen(false);
  });

  async function refreshHealth() {
    try {
      const res = await fetch(`${API_BASE}/health`);
      const data = await res.json();
      state.health = data;
      if (res.ok && data.status === "ok") {
        statusDot.className = "status-dot ok";
        statusText.textContent = "Online";
      } else {
        statusDot.className = "status-dot err";
        statusText.textContent = "Unavailable";
      }
    } catch (_) {
      statusDot.className = "status-dot err";
      statusText.textContent = "Offline";
    }
  }

  function openSources(sources, highlightRank = null, subtitle = null) {
    if (sources) {
      state.activeSources = sources;
      renderSourcesList(sources);
      sourcesToggleBtn.hidden = sources.length === 0;
    }
    if (subtitle) {
      sourcesSub.textContent = subtitle;
    }
    sourcesPanel.hidden = false;
    sourcesToggleBtn.setAttribute("aria-expanded", "true");
    if (isMobile()) {
      drawerBackdrop.hidden = false;
    }
    if (highlightRank !== null) {
      const card = document.getElementById(`source-card-${highlightRank}`);
      if (card) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
        card.classList.add("highlight");
        setTimeout(() => card.classList.remove("highlight"), 1600);
      }
    }
  }

  function closeSources() {
    sourcesPanel.hidden = true;
    drawerBackdrop.hidden = true;
    sourcesToggleBtn.setAttribute("aria-expanded", "false");
  }

  sourcesToggleBtn.addEventListener("click", () => {
    if (sourcesPanel.hidden) {
      openSources(state.activeSources);
    } else {
      closeSources();
    }
  });
  closeSourcesBtn.addEventListener("click", closeSources);
  drawerBackdrop.addEventListener("click", closeSources);

  function renderSourcesList(sources) {
    sourcesCount.textContent = String(sources.length);
    sourcesList.innerHTML = "";
    if (!sources.length) {
      const empty = document.createElement("p");
      empty.className = "sources-sub";
      empty.textContent = "No sources loaded for this answer.";
      sourcesList.appendChild(empty);
      return;
    }
    for (const s of sources) {
      const card = document.createElement("article");
      card.className = "source-card";
      card.id = `source-card-${s.rank}`;

      const title = document.createElement("div");
      title.className = "source-title";
      title.textContent = `[${s.rank}] ${s.title || "PIET Source"}`;
      card.appendChild(title);

      let cleanText = (s.text || s.snippet || "").trim();
      if (cleanText.startsWith("[") && cleanText.includes("\n")) {
        cleanText = cleanText.split("\n").slice(1).join("\n").trim();
      }
      const snippet = document.createElement("div");
      snippet.className = "source-snippet";
      snippet.textContent = cleanText;
      card.appendChild(snippet);

      if (s.url && /^https?:\/\//i.test(s.url)) {
        const link = document.createElement("a");
        link.className = "source-url";
        link.href = s.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = s.url;
        card.appendChild(link);
      }
      sourcesList.appendChild(card);
    }
  }

  function appendInlineRichText(parent, text, sources, onCiteClick) {
    const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g;
    let lastIdx = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      } else if (/^\[\d+\]$/.test(token)) {
        const rank = Number(token.slice(1, -1));
        const hasSource = sources && sources.some((s) => s.rank === rank);
        if (hasSource) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "cite-btn";
          btn.textContent = token;
          btn.title = `View source ${rank}`;
          btn.addEventListener("click", () => onCiteClick(rank));
          parent.appendChild(btn);
        } else {
          parent.appendChild(document.createTextNode(token));
        }
      }
      lastIdx = pattern.lastIndex;
    }
    if (lastIdx < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
  }

  function renderFormattedText(container, text, sources, onCiteClick) {
    container.innerHTML = "";
    const lines = text.split(/\r?\n/);
    let ul = null;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        ul = null;
        continue;
      }
      const bulletMatch = line.match(/^(?:[-*]|\d+\.)\s+(.*)$/);
      if (bulletMatch) {
        if (!ul) {
          ul = document.createElement("ul");
          container.appendChild(ul);
        }
        const li = document.createElement("li");
        appendInlineRichText(li, bulletMatch[1], sources, onCiteClick);
        ul.appendChild(li);
      } else {
        ul = null;
        const p = document.createElement("p");
        appendInlineRichText(p, line, sources, onCiteClick);
        container.appendChild(p);
      }
    }
  }

  function scrollToBottom() {
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
  }

  function createUserBubble(text) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  function createAssistantTurn(questionText) {
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const queueNote = document.createElement("div");
    queueNote.className = "queue-note";
    queueNote.hidden = true;

    const body = document.createElement("div");
    body.className = "streaming-cursor";
    body.textContent = "Thinking...";

    bubble.appendChild(queueNote);
    bubble.appendChild(body);
    row.appendChild(bubble);

    const actions = document.createElement("div");
    actions.className = "msg-actions";
    actions.hidden = true;

    row.appendChild(actions);
    messagesEl.appendChild(row);
    scrollToBottom();

    return { row, bubble, queueNote, body, actions, questionText };
  }

  function attachTurnActions(turn, answerText, sources, metaDone) {
    const { actions } = turn;
    actions.innerHTML = "";
    actions.hidden = false;

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "act-btn";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(answerText);
        copyBtn.textContent = "Copied";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
      } catch (_) {
        copyBtn.textContent = "Copy failed";
      }
    });
    actions.appendChild(copyBtn);

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "act-btn";
    upBtn.textContent = "👍";
    upBtn.title = "Helpful";

    const downBtn = document.createElement("button");
    downBtn.type = "button";
    downBtn.className = "act-btn";
    downBtn.textContent = "👎";
    downBtn.title = "Needs improvement";

    async function sendFeedback(rating, comment = "") {
      upBtn.disabled = true;
      downBtn.disabled = true;
      try {
        await fetch(`${API_BASE}/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: turn.questionText,
            answer: answerText,
            rating,
            comment,
            index_version: metaDone.index_version || state.health.index_version || "",
            model: metaDone.model_used || state.health.model || "",
          }),
        });
        if (rating === "up") {
          upBtn.classList.add("active");
          upBtn.textContent = "👍 Thanks!";
        } else {
          downBtn.classList.add("active");
          downBtn.textContent = "👎 Recorded";
        }
      } catch (_) {
        upBtn.disabled = false;
        downBtn.disabled = false;
      }
    }

    upBtn.addEventListener("click", () => sendFeedback("up", ""));
    downBtn.addEventListener("click", () => {
      if (turn.row.querySelector(".fb-comment-box")) return;
      const box = document.createElement("div");
      box.className = "fb-comment-box";
      const inp = document.createElement("input");
      inp.type = "text";
      inp.maxLength = 1000;
      inp.placeholder = "What was missing or wrong? (optional)";
      const sub = document.createElement("button");
      sub.type = "button";
      sub.className = "act-btn";
      sub.textContent = "Submit";
      sub.addEventListener("click", async () => {
        await sendFeedback("down", inp.value.trim());
        box.remove();
      });
      box.appendChild(inp);
      box.appendChild(sub);
      turn.row.appendChild(box);
      inp.focus();
    });

    actions.appendChild(upBtn);
    actions.appendChild(downBtn);

    if (sources.length) {
      const srcBtn = document.createElement("button");
      srcBtn.type = "button";
      srcBtn.className = "act-btn";
      srcBtn.textContent = `Sources (${sources.length})`;
      srcBtn.addEventListener("click", () => {
        openSources(sources, null, `Sources for: "${turn.questionText.slice(0, 60)}"`);
      });
      actions.appendChild(srcBtn);
    }
  }

  function setStreamingUI(streaming) {
    state.isStreaming = streaming;
    sendBtn.classList.toggle("stop", streaming);
    sendIcon.hidden = streaming;
    stopIcon.hidden = !streaming;
    sendBtn.setAttribute("aria-label", streaming ? "Stop generating" : "Send message");
  }

  async function sendQuery(rawText) {
    const query = rawText.trim();
    if (!query || state.isStreaming) return;

    welcomeCard.hidden = true;
    const thread = ensureActiveThread(query);

    // Build last 4 message turns from active thread
    const historySnapshot = [];
    for (const t of thread.turns.slice(-2)) {
      historySnapshot.push({ role: "user", content: t.question });
      historySnapshot.push({ role: "assistant", content: t.answer });
    }

    createUserBubble(query);
    queryInput.value = "";
    queryInput.style.height = "auto";

    const turn = createAssistantTurn(query);
    state.abortController = new AbortController();
    setStreamingUI(true);

    let sources = [];
    let answerSoFar = "";
    let donePayload = {};

    try {
      const resp = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, history: historySnapshot.slice(-4) }),
        signal: state.abortController.signal,
      });

      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          if (!block.trim()) continue;
          let evName = "";
          let evDataRaw = "";
          for (const line of block.split("\n")) {
            if (line.startsWith("event: ")) evName = line.slice(7).trim();
            else if (line.startsWith("data: ")) evDataRaw += line.slice(6);
          }
          if (!evName || !evDataRaw) continue;
          const payload = JSON.parse(evDataRaw);

          if (evName === "queue") {
            turn.queueNote.textContent = payload.message || `You are #${payload.position} in line...`;
            turn.queueNote.hidden = false;
          } else if (evName === "citations") {
            sources = payload.sources || [];
            state.activeSources = sources;
            renderSourcesList(sources);
            sourcesToggleBtn.hidden = sources.length === 0;
            sourcesSub.textContent = `Sources for: "${query.slice(0, 60)}"`;
          } else if (evName === "token") {
            turn.queueNote.hidden = true;
            answerSoFar += payload.text || "";
            renderFormattedText(turn.body, answerSoFar, sources, (rank) => {
              openSources(sources, rank, `Sources for: "${query.slice(0, 60)}"`);
            });
            scrollToBottom();
          } else if (evName === "done") {
            donePayload = payload;
            if (payload.answer) {
              answerSoFar = payload.answer;
            }
          }
        }
      }

      turn.body.classList.remove("streaming-cursor");
      if (!answerSoFar) {
        answerSoFar = "No response received.";
      }
      renderFormattedText(turn.body, answerSoFar, sources, (rank) => {
        openSources(sources, rank, `Sources for: "${query.slice(0, 60)}"`);
      });

      thread.turns.push({
        question: query,
        answer: answerSoFar,
        sources,
        meta: donePayload,
      });
      saveThreads();
      attachTurnActions(turn, answerSoFar, sources, donePayload);
    } catch (err) {
      turn.body.classList.remove("streaming-cursor");
      if (err.name === "AbortError") {
        turn.body.textContent = answerSoFar || "(Stopped)";
      } else {
        turn.body.textContent = `Error: ${err.message}`;
      }
    } finally {
      state.abortController = null;
      setStreamingUI(false);
      scrollToBottom();
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (state.isStreaming && state.abortController) {
      state.abortController.abort();
      return;
    }
    sendQuery(queryInput.value);
  });

  queryInput.addEventListener("input", () => {
    queryInput.style.height = "auto";
    queryInput.style.height = `${Math.min(queryInput.scrollHeight, 160)}px`;
  });

  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!state.isStreaming) {
        sendQuery(queryInput.value);
      }
    }
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.getAttribute("data-q") || chip.textContent;
      sendQuery(q);
    });
  });

  loadThreads();
  renderThreadList();
  refreshHealth();
})();
