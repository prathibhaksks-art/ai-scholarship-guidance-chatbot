(() => {
  const sessionId = localStorage.getItem("scholar_session_id") || (() => {
    const id = "sess_" + Math.random().toString(36).slice(2, 11);
    localStorage.setItem("scholar_session_id", id);
    return id;
  })();

  const chatLog = document.getElementById("chatLog");
  const chatForm = document.getElementById("chatForm");
  const chatInput = document.getElementById("chatInput");
  const suggestionsEl = document.getElementById("suggestions");
  const profileForm = document.getElementById("profileForm");
  const resetBtn = document.getElementById("resetBtn");
  const engineStatus = document.getElementById("engineStatus");
  const browseAllBtn = document.getElementById("browseAllBtn");
  const catalogDialog = document.getElementById("catalogDialog");
  const closeDialogBtn = document.getElementById("closeDialogBtn");
  const catalogFilter = document.getElementById("catalogFilter");
  const catalogList = document.getElementById("catalogList");

  let allScholarships = [];

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdownLite(raw) {
    const lines = String(raw || "").split("\n");
    let html = "";
    let inList = false;

    for (const line of lines) {
      const trimmed = line.trim();
      const formatInline = (txt) => {
        let s = escapeHtml(txt);
        s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
        s = s.replace(/\*(.+?)\*/g, "<em>$1</em>");
        s = s.replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>');
        return s;
      };

      if (trimmed.startsWith("- ")) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${formatInline(trimmed.slice(2))}</li>`;
      } else {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        if (trimmed === "") {
          html += "<div style='height:6px'></div>";
        } else {
          html += `<p>${formatInline(trimmed)}</p>`;
        }
      }
    }
    if (inList) html += "</ul>";
    return html;
  }

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "msg msg-user";
    div.textContent = text;
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function buildScholarshipCards(scholarships) {
    if (!scholarships || scholarships.length === 0) return null;
    const grid = document.createElement("div");
    grid.className = "cards-grid";

    for (const s of scholarships) {
      const card = document.createElement("div");
      card.className = "sch-card";

      const reasons = (s.reasons || []).slice(0, 2).join(" • ");
      const warnings = (s.warnings || []).join(" • ");

      card.innerHTML = `
        <div class="sch-top">
          <div class="sch-title">${escapeHtml(s.name)}</div>
          <span class="match-badge">${escapeHtml(s.match_percent ?? 90)}% match</span>
        </div>
        <div class="sch-meta">${escapeHtml(s.provider)} • ${escapeHtml((s.funding_type || "").toUpperCase())} • ${escapeHtml(s.deadline_window)}</div>
        <div class="sch-reasons">${escapeHtml(reasons || s.funding_details)}</div>
        ${warnings ? `<div class="sch-warn">⚠ ${escapeHtml(warnings)}</div>` : ""}
        <div class="sch-actions">
          <button type="button" class="details-btn">Ask details</button>
          <a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">Official site ↗</a>
        </div>
      `;

      card.querySelector(".details-btn").addEventListener("click", () => {
        sendChat(`Tell me more about ${s.name}`);
      });

      grid.appendChild(card);
    }
    return grid;
  }

  function appendBotResponse(data) {
    const div = document.createElement("div");
    div.className = "msg msg-bot";
    div.innerHTML = renderMarkdownLite(data.reply);

    const cards = buildScholarshipCards(data.scholarships);
    if (cards) div.appendChild(cards);

    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;

    syncProfileForm(data.profile || {});
    renderSuggestions(data.suggestions || []);
  }

  function renderSuggestions(items) {
    suggestionsEl.innerHTML = "";
    for (const text of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = text;
      btn.addEventListener("click", () => sendChat(text));
      suggestionsEl.appendChild(btn);
    }
  }

  function syncProfileForm(profile) {
    document.getElementById("degree").value = profile.degree || "";
    document.getElementById("field").value = profile.field || "";
    document.getElementById("country").value = profile.country || "";
    document.getElementById("nationality").value = profile.nationality || "";
    document.getElementById("gpa").value = profile.gpa ?? "";
    document.getElementById("funding_preference").value = profile.funding_preference || "";
    document.getElementById("focus_group").value = profile.focus_group || "";
  }

  async function sendChat(text) {
    const trimmed = text.trim();
    if (!trimmed) return;

    appendUserMessage(trimmed);
    chatInput.value = "";

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: trimmed }),
      });
      const data = await res.json();
      appendBotResponse(data);
    } catch (err) {
      appendBotResponse({
        reply: "Could not reach the Python backend server. Please verify `app.py` is running.",
        profile: {},
        scholarships: [],
        suggestions: [],
      });
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat(chatInput.value);
  });

  profileForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      degree: document.getElementById("degree").value,
      field: document.getElementById("field").value,
      country: document.getElementById("country").value,
      nationality: document.getElementById("nationality").value,
      gpa: document.getElementById("gpa").value,
      funding_preference: document.getElementById("funding_preference").value,
      focus_group: document.getElementById("focus_group").value,
    };

    await fetch("/api/profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, profile: payload }),
    });
    sendChat("Find scholarships matching my updated profile");
  });

  resetBtn.addEventListener("click", async () => {
    const res = await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    const data = await res.json();
    appendBotResponse(data);
  });

  document.querySelectorAll(".topic-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendChat(btn.dataset.prompt));
  });

  function renderCatalog(filterText = "") {
    const q = filterText.trim().toLowerCase();
    const filtered = allScholarships.filter((s) => {
      if (!q) return true;
      const blob = [s.name, s.provider, ...(s.degrees || []), ...(s.countries || []), ...(s.tags || [])]
        .join(" ")
        .toLowerCase();
      return blob.includes(q);
    });

    catalogList.innerHTML = "";
    for (const s of filtered) {
      const card = document.createElement("div");
      card.className = "sch-card";
      card.innerHTML = `
        <div class="sch-top">
          <div class="sch-title">${escapeHtml(s.name)}</div>
          <span class="match-badge">${escapeHtml(s.funding_type.toUpperCase())}</span>
        </div>
        <div class="sch-meta">${escapeHtml(s.provider)} • ${escapeHtml(s.degrees.join(", "))} • ${escapeHtml(s.countries.join(", "))}</div>
        <div class="sch-reasons">${escapeHtml(s.summary)}</div>
        <div class="sch-actions">
          <button type="button" class="ask-cat-btn">Ask AI about this</button>
          <a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer">Official ↗</a>
        </div>
      `;
      card.querySelector(".ask-cat-btn").addEventListener("click", () => {
        catalogDialog.close();
        sendChat(`Tell me more about ${s.name}`);
      });
      catalogList.appendChild(card);
    }
  }

  browseAllBtn.addEventListener("click", async () => {
    if (allScholarships.length === 0) {
      const res = await fetch("/api/scholarships");
      const data = await res.json();
      allScholarships = data.scholarships || [];
    }
    renderCatalog(catalogFilter.value);
    catalogDialog.showModal();
  });

  closeDialogBtn.addEventListener("click", () => catalogDialog.close());
  catalogFilter.addEventListener("input", (e) => renderCatalog(e.target.value));

  async function init() {
    try {
      const hRes = await fetch("/api/health");
      const hData = await hRes.json();
      engineStatus.textContent = hData.llm_enabled
        ? "Hybrid RAG + LLM Mode Active"
        : `Local TF-IDF + Eligibility Engine (${hData.scholarship_count} scholarships)`;
      browseAllBtn.textContent = `Browse ${hData.scholarship_count} Scholarships`;
    } catch {
      // Ignore health error
    }

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: "hello" }),
    });
    const data = await res.json();
    appendBotResponse(data);
  }

  init();
})();
