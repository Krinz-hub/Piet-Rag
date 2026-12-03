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

  const leadToggleBtn = document.getElementById("leadToggleBtn");
  const leadCard = document.getElementById("leadCard");
  const leadCloseBtn = document.getElementById("leadCloseBtn");
  const leadForm = document.getElementById("leadForm");
  const leadName = document.getElementById("leadName");
  const leadPhone = document.getElementById("leadPhone");
  const leadEmail = document.getElementById("leadEmail");
  const leadCourse = document.getElementById("leadCourse");
  const leadCity = document.getElementById("leadCity");
  const leadSaveBtn = document.getElementById("leadSaveBtn");
  const leadStatus = document.getElementById("leadStatus");

  const THREADS_KEY = "piet_ai_threads_v1";
  const THEME_KEY = "piet_rag_theme";
  const API_BASE = (window.PIET_API_URL || "").replace(/\/+$/, "");

  const state = {
    threads: [],
    activeThreadId: null,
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
      renderThreadList();
      return;
    }

    welcomeCard.hidden = true;
    for (const turn of thread.turns) {
      createUserBubble(turn.question);
      const uiTurn = createAssistantTurn(turn.question);
      uiTurn.body.classList.remove("streaming-cursor");
      renderFormattedText(uiTurn.body, turn.answer);
      attachTurnActions(uiTurn, turn.answer, turn.meta || {}, turn.sources || [], turn.leadCaptured || null, turn.admissionPrompt || null);
    }
    renderThreadList();
    scrollToBottom();
  }

  function startNewChat() {
    if (state.isStreaming && state.abortController) {
      state.abortController.abort();
    }
    state.activeThreadId = null;
    messagesEl.querySelectorAll(".msg-row").forEach((el) => el.remove());
    welcomeCard.hidden = false;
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

  function stripInlineCitations(text) {
    return text
      .replace(/\s*\[\d+(?:\s*,\s*\d+)*\]/g, "")
      .replace(/[ \t]+([.,!?;:])/g, "$1")
      .replace(/[ \t]{2,}/g, " ");
  }

  function resolveOpenUrl(rawUrl) {
    if (!rawUrl) return "";
    if (rawUrl.startsWith("/")) return `${API_BASE}${rawUrl}`;
    if (rawUrl.startsWith("http://") || rawUrl.startsWith("https://")) return rawUrl;
    return "";
  }

  function appendInlineRichText(parent, text) {
    const pattern = /(\[[^\]]+\]\((?:https?:\/\/|\/pdfs\/)[^\s)]+\)|https?:\/\/[^\s<>()]+|\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIdx = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
      }
      const token = match[0];
      if (token.startsWith("[") && token.includes("](")) {
        const md = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
        if (md) {
          const href = resolveOpenUrl(md[2]);
          if (href) {
            const a = document.createElement("a");
            a.className = "inline-link";
            a.href = href;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = md[1];
            parent.appendChild(a);
          } else {
            parent.appendChild(document.createTextNode(md[1]));
          }
        }
      } else if (token.startsWith("http://") || token.startsWith("https://")) {
        const clean = token.replace(/[.,;:!?)]+$/, "");
        const trailing = token.slice(clean.length);
        const a = document.createElement("a");
        a.className = "inline-link";
        a.href = clean;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = clean.toLowerCase().includes(".pdf")
          ? decodeURIComponent(clean.split("/").pop().split("?")[0]).replace(/^\d+-/, "")
          : clean;
        parent.appendChild(a);
        if (trailing) {
          parent.appendChild(document.createTextNode(trailing));
        }
      } else if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      }
      lastIdx = pattern.lastIndex;
    }
    if (lastIdx < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
  }

  function renderFormattedText(container, text) {
    container.innerHTML = "";
    const lines = stripInlineCitations(text).split(/\r?\n/);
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
        appendInlineRichText(li, bulletMatch[1]);
        ul.appendChild(li);
      } else {
        ul = null;
        const p = document.createElement("p");
        appendInlineRichText(p, line);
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

  function collectOpenableLinks(sources) {
    const pdfs = [];
    const webs = [];
    const seen = new Set();

    for (const s of sources || []) {
      const candidates = Array.isArray(s.links) && s.links.length
        ? s.links
        : [
            ...(s.pdf_url ? [{ label: s.title || "Open PDF", url: s.pdf_url, is_pdf: true }] : []),
            ...(s.url ? String(s.url).split(" | ").map((u) => ({
              label: s.title || u.trim(),
              url: u.trim(),
              is_pdf: u.trim().toLowerCase().split("?")[0].endsWith(".pdf"),
            })) : []),
          ];

      for (const item of candidates) {
        const href = resolveOpenUrl(item.url);
        if (!href) continue;
        const normKey = href.toLowerCase();
        if (seen.has(normKey)) continue;
        seen.add(normKey);
        const label = (item.label || href.split("/").pop() || "Document").slice(0, 60);
        const entry = { href, label, isPdf: Boolean(item.is_pdf || normKey.includes(".pdf")) };
        if (entry.isPdf) pdfs.push(entry);
        else webs.push(entry);
      }
    }
    return [...pdfs.slice(0, 5), ...webs.slice(0, Math.max(1, 5 - pdfs.length))].slice(0, 5);
  }

  function renderTurnSources(turn, sources) {
    const prev = turn.row.querySelector(".turn-sources");
    if (prev) prev.remove();

    const links = collectOpenableLinks(sources);
    if (!links.length) return;

    const wrap = document.createElement("div");
    wrap.className = "turn-sources";

    for (const link of links) {
      const a = document.createElement("a");
      a.className = `source-pill ${link.isPdf ? "pdf" : "web"}`;
      a.href = link.href;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.title = link.isPdf ? `Open PDF: ${link.label}` : `Open source: ${link.href}`;

      const ico = document.createElement("span");
      ico.className = "pill-ico";
      ico.textContent = link.isPdf ? "📄" : "🔗";

      const txt = document.createElement("span");
      txt.className = "pill-text";
      txt.textContent = link.isPdf ? link.label : link.label;

      const ext = document.createElement("span");
      ext.className = "pill-ext";
      ext.textContent = "↗";

      a.appendChild(ico);
      a.appendChild(txt);
      a.appendChild(ext);
      wrap.appendChild(a);
    }

    turn.row.insertBefore(wrap, turn.actions);
  }

  function attachTurnActions(turn, answerText, metaDone, sources = [], leadCaptured = null, admissionPrompt = null) {
    renderTurnSources(turn, sources);
    const prevLead = turn.row.querySelector(".lead-saved-pill");
    if (prevLead) prevLead.remove();
    const prevAdm = turn.row.querySelector(".admission-cta-btn");
    if (prevAdm) prevAdm.remove();

    if (leadCaptured && leadCaptured.saved) {
      const badge = document.createElement("div");
      badge.className = "lead-saved-pill";
      const fields = Array.isArray(leadCaptured.fields) && leadCaptured.fields.length
        ? ` (${leadCaptured.fields.join(", ")})`
        : "";
      badge.textContent = `✓ Student details saved to admission Excel sheet${fields}`;
      turn.row.insertBefore(badge, turn.actions);
    } else if (admissionPrompt && leadCard) {
      const cta = document.createElement("button");
      cta.type = "button";
      cta.className = "admission-cta-btn";
      cta.textContent = admissionPrompt.course
        ? `📋 Share Admission Details (${admissionPrompt.course})`
        : "📋 Share Student Details for Admission Callback";
      cta.addEventListener("click", () => {
        leadCard.hidden = false;
        if (admissionPrompt.course && leadCourse && !leadCourse.value) {
          leadCourse.value = admissionPrompt.course;
        }
        if (leadName) leadName.focus();
      });
      turn.row.insertBefore(cta, turn.actions);
    }
    const { actions } = turn;
    actions.innerHTML = "";
    actions.hidden = false;

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "act-btn";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(stripInlineCitations(answerText));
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
  }

  function setStreamingUI(streaming) {
    state.isStreaming = streaming;
    sendBtn.classList.toggle("stop", streaming);
    sendIcon.hidden = streaming;
    stopIcon.hidden = !streaming;
    sendBtn.setAttribute("aria-label", streaming ? "Stop generating" : "Send message");
  }

  const SERVER_DOWN_MESSAGE =
    "Thanks for your query! The PIET AI server is currently down or offline. Please try again later. (404)";

  function isServerDownResponse(status, errData) {
    if ([404, 502, 504].includes(status) || (status >= 520 && status <= 530)) {
      return true;
    }
    if (status === 503 && !(errData && errData.detail)) {
      return true;
    }
    return false;
  }

  function isNetworkFailure(err) {
    if (!err || err.name === "AbortError") return false;
    if (err.isServerDown) return true;
    const msg = String(err.message || "").toLowerCase();
    return (
      err.name === "TypeError" ||
      msg.includes("failed to fetch") ||
      msg.includes("networkerror") ||
      msg.includes("network error") ||
      msg.includes("load failed") ||
      msg.includes("fetch")
    );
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

    let answerSoFar = "";
    let donePayload = {};
    let citationsPayload = [];
    let leadCapturedPayload = null;
    let admissionPromptPayload = null;

    try {
      const resp = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, history: historySnapshot.slice(-4) }),
        signal: state.abortController.signal,
      });

      if (!resp.ok) {
        const errData = await resp.json().catch(() => null);
        if (isServerDownResponse(resp.status, errData)) {
          const e = new Error(SERVER_DOWN_MESSAGE);
          e.isServerDown = true;
          throw e;
        }
        throw new Error((errData && errData.detail) || `HTTP ${resp.status}`);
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
          } else if (evName === "token") {
            turn.queueNote.hidden = true;
            answerSoFar += payload.text || "";
            renderFormattedText(turn.body, answerSoFar);
            scrollToBottom();
          } else if (evName === "citations") {
            citationsPayload = Array.isArray(payload.sources) ? payload.sources : [];
          } else if (evName === "lead_captured") {
            leadCapturedPayload = payload;
          } else if (evName === "admission_prompt") {
            admissionPromptPayload = payload;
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
      renderFormattedText(turn.body, answerSoFar);

      thread.turns.push({
        question: query,
        answer: answerSoFar,
        meta: donePayload,
        sources: citationsPayload,
        leadCaptured: leadCapturedPayload,
        admissionPrompt: admissionPromptPayload,
      });
      saveThreads();
      attachTurnActions(turn, answerSoFar, donePayload, citationsPayload, leadCapturedPayload, admissionPromptPayload);
    } catch (err) {
      turn.body.classList.remove("streaming-cursor");
      if (err.name === "AbortError") {
        turn.body.textContent = answerSoFar || "(Stopped)";
      } else if (isNetworkFailure(err)) {
        statusDot.className = "status-dot err";
        statusText.textContent = "Offline";
        renderFormattedText(turn.body, SERVER_DOWN_MESSAGE);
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

  if (leadToggleBtn && leadCard) {
    leadToggleBtn.addEventListener("click", () => {
      leadCard.hidden = !leadCard.hidden;
      if (!leadCard.hidden && leadName) leadName.focus();
    });
  }
  if (leadCloseBtn && leadCard) {
    leadCloseBtn.addEventListener("click", () => {
      leadCard.hidden = true;
    });
  }
  if (leadForm) {
    leadForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const phoneVal = (leadPhone?.value || "").trim();
      const emailVal = (leadEmail?.value || "").trim();
      if (!phoneVal && !emailVal) {
        leadStatus.textContent = "Please provide at least a phone number or email address.";
        leadStatus.className = "lead-status err";
        leadStatus.hidden = false;
        return;
      }
      leadSaveBtn.disabled = true;
      leadStatus.hidden = true;
      try {
        const activeThread = getActiveThread();
        const lastQ = activeThread && activeThread.turns.length
          ? activeThread.turns[activeThread.turns.length - 1].question
          : "";
        const resp = await fetch(`${API_BASE}/leads`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: (leadName?.value || "").trim(),
            phone: phoneVal,
            email: emailVal,
            course: (leadCourse?.value || "").trim(),
            city: (leadCity?.value || "").trim(),
            query: lastQ,
            source: "chat_form",
          }),
        });
        const data = await resp.json().catch(() => null);
        if (!resp.ok) {
          if (isServerDownResponse(resp.status, data)) {
            const e = new Error(SERVER_DOWN_MESSAGE);
            e.isServerDown = true;
            throw e;
          }
          throw new Error((data && data.detail) || `HTTP ${resp.status}`);
        }
        leadStatus.textContent = `✓ ${(data && data.message) || "Saved to Excel sheet."}`;
        leadStatus.className = "lead-status ok";
        leadStatus.hidden = false;
        leadForm.reset();
        setTimeout(() => {
          if (leadCard) leadCard.hidden = true;
          if (leadStatus) leadStatus.hidden = true;
        }, 2200);
      } catch (err) {
        leadStatus.textContent = isNetworkFailure(err) ? SERVER_DOWN_MESSAGE : `Error: ${err.message}`;
        leadStatus.className = "lead-status err";
        leadStatus.hidden = false;
      } finally {
        leadSaveBtn.disabled = false;
      }
    });
  }

  loadThreads();
  renderThreadList();
  refreshHealth();
})();
