/* ============================================================
   TravelAI — frontend
   Talks to:  POST   /api/travel  { message, thread_id }
              GET    /api/config          credential status
              POST   /api/config          set session keys
              DELETE /api/config          fall back to server .env
              GET    /health
   ============================================================ */
(function () {
  "use strict";

  /* ---------------- dom ---------------- */

  var $ = function (id) { return document.getElementById(id); };

  var conversation = $("conversation");
  var messages     = $("messages");
  var hero         = $("hero");
  var input        = $("input");
  var composer     = $("composer");
  var sendBtn      = $("sendBtn");
  var builder      = $("builder");
  var toastEl      = $("toast");

  var composerWrap = document.querySelector(".composer-wrap");

  var statusBtn    = $("apiStatus");
  var statusText   = statusBtn.querySelector(".status-text");

  var setupGate    = $("setupGate");
  var gateCreds    = $("gateCreds");
  var gateSub      = $("gateSub");
  var gateSave     = $("gateSave");

  var settingsModal = $("settingsModal");
  var settingsScrim = $("settingsScrim");
  var credList      = $("credList");
  var settingsSave  = $("settingsSave");

  var underHoodBtn     = $("underHoodBtn");
  var underHoodModal   = $("underHoodModal");
  var underHoodScrim   = $("underHoodScrim");
  var underHoodBody    = $("underHoodBody");
  var underHoodRefresh = $("underHoodRefresh");

  var plannerPanel       = $("plannerPanel");
  var landingPlannerHost = $("landingPlannerHost");
  var chatPlannerHost    = $("chatPlannerHost");
  var modeFieldsBtn      = $("modeFieldsBtn");
  var modeDescribeBtn    = $("modeDescribeBtn");
  var fieldsSendBtn      = $("fieldsSendBtn");

  var inputMode = "fields";
  var lastMessageCount = 0;

  /* ---------------- state ---------------- */

  var THEME_KEY  = "travelai.theme";
  var INPUTS_KEY = "travelai.inputs";

  var threadId = null;   // LangGraph conversation thread for the current trip
  var busy = false;
  var config = null;     // last /api/config payload
  var savingConfig = false;

  var PIPELINE_STEPS = [
    { id: "flight_agent",      label: "Check flight options",        weight: 0.16 },
    { id: "hotel_agent",       label: "Search stays and rates",      weight: 0.15 },
    { id: "weather_agent",     label: "Check seasonal weather",      weight: 0.12 },
    { id: "destination_guide", label: "Read local travel guides",    weight: 0.14 },
    { id: "itinerary_agent",   label: "Build day-by-day schedule",   weight: 0.18 },
    { id: "map_stops",         label: "Extract route stops",         weight: 0.11 },
    { id: "final_agent",       label: "Format final itinerary",      weight: 0.14 }
  ];

  var ESTIMATED_MS = 55000;

  /* ---------------- utils ---------------- */

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function icon(paths, cls) {
    var svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    if (cls) svg.setAttribute("class", cls);
    var p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", paths);
    svg.appendChild(p);
    return svg;
  }

  var toastTimer;
  function toast(msg) {
    toastEl.textContent = msg;
    toastEl.hidden = false;
    requestAnimationFrame(function () { toastEl.classList.add("show"); });
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.remove("show");
      setTimeout(function () { toastEl.hidden = true; }, 250);
    }, 2800);
  }

  function scrollToEnd(smooth) {
    requestAnimationFrame(function () {
      conversation.scrollTo({ top: conversation.scrollHeight, behavior: smooth ? "smooth" : "auto" });
    });
  }

  /* ---------------- theme ---------------- */

  function initTheme() {
    var stored = null;
    try { stored = localStorage.getItem(THEME_KEY); } catch (e) {}
    var mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    document.documentElement.setAttribute("data-theme", stored || (mq && mq.matches ? "dark" : "light"));
    if (mq && mq.addEventListener) {
      mq.addEventListener("change", function (ev) {
        var currentStored = null;
        try { currentStored = localStorage.getItem(THEME_KEY); } catch (e) {}
        if (!currentStored) {
          document.documentElement.setAttribute("data-theme", ev.matches ? "dark" : "light");
        }
      });
    }
  }

  $("themeToggle").addEventListener("click", function () {
    var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
  });

  /* ============================================================
     credentials / settings
     ============================================================ */

  function isReady() {
    return !!(config && config.ready);
  }

  function setInputMode(mode) {
    inputMode = mode === "describe" ? "describe" : "fields";
    var isFields = inputMode === "fields";

    if (modeFieldsBtn) {
      modeFieldsBtn.classList.toggle("is-active", isFields);
      modeFieldsBtn.setAttribute("aria-pressed", isFields ? "true" : "false");
    }
    if (modeDescribeBtn) {
      modeDescribeBtn.classList.toggle("is-active", !isFields);
      modeDescribeBtn.setAttribute("aria-pressed", !isFields ? "true" : "false");
    }

    builder.hidden = !isFields;
    composer.hidden = isFields;

    if (!isFields && !input.value.trim() && $("fTo") && $("fTo").value.trim()) {
      input.value = composePromptFromFields();
      autosize();
    }
  }

  /* The hero, the setup gate and the composer lock are all driven by one
     question: does the server have live credentials yet? */
  function updateEmptyState() {
    var hasMessages = messages.children.length > 0;
    var ready = isReady();

    setupGate.hidden = ready || hasMessages;
    hero.classList.toggle("is-hidden", !ready || hasMessages);

    if (plannerPanel && landingPlannerHost && chatPlannerHost) {
      plannerPanel.hidden = !ready;
      if (ready) {
        if (hasMessages) {
          if (plannerPanel.parentNode !== chatPlannerHost) {
            chatPlannerHost.appendChild(plannerPanel);
          }
          if (lastMessageCount === 0) {
            setInputMode("describe");
          }
        } else {
          if (plannerPanel.parentNode !== landingPlannerHost) {
            landingPlannerHost.appendChild(plannerPanel);
          }
          if (lastMessageCount > 0) {
            setInputMode("fields");
          }
        }
      }
    }
    lastMessageCount = messages.children.length;

    composerWrap.classList.toggle("is-locked", !ready);
    input.disabled = !ready || busy;
    sendBtn.disabled = !ready || busy;
    if (fieldsSendBtn) fieldsSendBtn.disabled = !ready || busy;
  }

  function applyConfig(data) {
    config = data;

    var missing = (data && data.missing) || [];

    if (data && data.ready) {
      statusBtn.setAttribute("data-state", "ok");
      statusText.textContent = "Server connected";
      statusBtn.title = "Keys ready — open settings";
    } else {
      statusBtn.setAttribute("data-state", "setup");
      statusText.textContent = "Add your API keys to start planning";
      statusBtn.title = "Add your API keys to start planning";

      var labels = missing.map(function (name) {
        return (data.credentials[name] && data.credentials[name].label) || name;
      });

      gateSub.textContent = labels.length
        ? "Add your " + joinAnd(labels) + " below to start planning trips."
        : "Add your API keys below to start planning trips.";

      renderCreds(gateCreds);
    }

    if (!settingsModal.hidden) renderCreds(credList);

    updateEmptyState();
  }

  function joinAnd(list) {
    if (list.length <= 1) return list[0] || "";
    return list.slice(0, -1).join(", ") + " and " + list[list.length - 1];
  }

  function markUnreachable() {
    config = null;
    statusBtn.setAttribute("data-state", "down");
    statusText.textContent = "API unreachable";
    statusBtn.title = "Could not reach the server";
    updateEmptyState();
  }

  function refreshConfig() {
    return fetch("/api/config", { cache: "no-store" })
      .then(function (r) { return r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status)); })
      .then(applyConfig)
      .catch(markUnreachable);
  }

  /* Renders one row per credential into the given container, showing where
     the value comes from and letting the user override it for this session.
     Used by both the centred gate and the settings modal, so lookups are
     scoped to the container rather than done by global id. */
  function renderCreds(container) {
    container.innerHTML = "";

    if (!config || !config.credentials) {
      container.appendChild(el("p", "cred-loading", "Loading keys..."));
      return;
    }

    Object.keys(config.credentials).forEach(function (name) {
      var info = config.credentials[name];

      var row = el("div", "cred");

      var head = el("div", "cred-head");
      head.appendChild(el("label", "cred-label", info.label));

      var badgeText = info.source === "env" ? "From server .env"
                    : info.source === "session" ? "Set for this session"
                    : "Not configured";

      head.appendChild(el("span", "badge badge-" + (info.source || "missing"), badgeText));
      row.appendChild(head);

      row.appendChild(el("p", "cred-hint", info.hint));

      var field = el("div", "cred-field");
      var box = el("input", "cred-input");
      box.type = "password";
      box.placeholder = info.configured ? "•••••••• (leave blank to keep)" : info.placeholder;
      box.autocomplete = "off";
      box.spellcheck = false;
      box.setAttribute("data-cred", name);
      field.appendChild(box);

      var reveal = el("button", "icon-btn sm");
      reveal.type = "button";
      reveal.title = "Show or hide key";
      reveal.setAttribute("aria-label", "Show or hide key");
      reveal.appendChild(icon("M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z"));
      reveal.addEventListener("click", function () {
        box.type = box.type === "password" ? "text" : "password";
      });
      field.appendChild(reveal);

      row.appendChild(field);

      var err = el("p", "cred-error");
      err.setAttribute("data-error-for", name);
      err.hidden = true;
      row.appendChild(err);

      container.appendChild(row);
    });
  }

  var FIELD_BY_NAME = {
    GROQ_API_KEY: "groq_api_key",
    DATABASE_URL: "database_url"
  };

  var NAME_BY_FIELD = {
    groq_api_key: "GROQ_API_KEY",
    database_url: "DATABASE_URL"
  };

  function openSettings() {
    settingsModal.hidden = false;
    settingsScrim.hidden = false;
    renderCreds(credList);
    refreshConfig();

    var first = credList.querySelector(".cred-input");
    if (first) first.focus();
  }

  function closeSettings() {
    settingsModal.hidden = true;
    settingsScrim.hidden = true;
  }

  function setSavingConfig(state, button) {
    savingConfig = state;
    [settingsSave, gateSave].forEach(function (b) { b.disabled = state; });
    if (button) button.classList.toggle("is-busy", state);
  }

  function saveCredentials(container, button) {
    if (savingConfig) return;

    var payload = {};
    var anything = false;

    container.querySelectorAll(".cred-input").forEach(function (box) {
      var value = box.value.trim();
      if (!value) return;
      anything = true;
      payload[FIELD_BY_NAME[box.getAttribute("data-cred")]] = value;
    });

    container.querySelectorAll(".cred-error").forEach(function (n) { n.hidden = true; });

    if (!anything) {
      toast("Enter a key first.");
      var empty = container.querySelector(".cred-input");
      if (empty) empty.focus();
      return;
    }

    setSavingConfig(true, button);

    fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
      .then(function (response) {
        return response.json().then(function (data) { return { ok: response.ok, data: data }; });
      })
      .then(function (out) {
        if (!out.ok || out.data.success === false) {
          var errors = out.data.errors || {};
          var shown = 0;

          Object.keys(errors).forEach(function (field) {
            var node = container.querySelector('[data-error-for="' + NAME_BY_FIELD[field] + '"]');
            if (node) {
              node.textContent = errors[field];
              node.hidden = false;
              shown++;
            }
          });

          toast(shown ? "Check the highlighted field." : (out.data.error || "Could not save."));
          return;
        }

        applyConfig(out.data);
        toast(out.data.ready ? "Keys saved." : "Keys saved. Add the remaining key to start.");
      })
      .catch(function () {
        toast("Could not reach the server.");
      })
      .then(function () {
        setSavingConfig(false, button);
      });
  }

  function resetSettings() {
    if (savingConfig) return;
    setSavingConfig(true, settingsSave);

    fetch("/api/config", { method: "DELETE" })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        applyConfig(data);
        renderCreds(credList);
        toast("Session keys cleared.");
      })
      .catch(function () { toast("Could not reach the server."); })
      .then(function () { setSavingConfig(false, settingsSave); });
  }

  $("settingsBtn").addEventListener("click", openSettings);
  statusBtn.addEventListener("click", openSettings);
  $("settingsClose").addEventListener("click", closeSettings);
  settingsScrim.addEventListener("click", closeSettings);
  settingsSave.addEventListener("click", function () { saveCredentials(credList, settingsSave); });
  gateSave.addEventListener("click", function () { saveCredentials(gateCreds, gateSave); });
  $("settingsReset").addEventListener("click", resetSettings);

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !settingsModal.hidden) closeSettings();
    if (e.key === "Escape" && underHoodModal && !underHoodModal.hidden) closeUnderHoodModal();
  });

  /* ---------------- under the hood modal (plain language diagnostics + stats) ---------------- */

  function closeUnderHoodModal() {
    if (!underHoodModal) return;
    underHoodModal.hidden = true;
    underHoodScrim.hidden = true;
  }

  function loadUnderHoodData() {
    if (!underHoodBody) return;
    underHoodBody.innerHTML = "";
    underHoodBody.appendChild(el("p", "cred-loading", "Loading system notes..."));

    Promise.all([
      fetch("/api/monitor", { cache: "no-store" }).then(function (r) { return r.json(); }).catch(function () { return null; }),
      fetch("/api/rl/stats", { cache: "no-store" }).then(function (r) { return r.json(); }).catch(function () { return null; })
    ]).then(function (results) {
      var mon = results[0];
      var rl = results[1];
      underHoodBody.innerHTML = "";

      if (mon) {
        var rag = mon.rag || {};
        var cfg = rag.config || {};
        var counters = rag.counters || {};
        var geo = mon.geo || {};
        var base = (mon.eval_baseline || {}).hybrid_rrf || {};

        var ragSec = el("div", "detail-section");
        ragSec.appendChild(el("h4", "detail-heading", "Guide lookup and confidence check"));
        ragSec.appendChild(el("p", "cred-hint", "Local travel guides are searched first. If the best match scores below the cutoff (" + cfg.dense_threshold + "), the planner falls back to web search."));
        var ragPills = el("div", "timing-pills");
        ragPills.appendChild(el("span", "timing-pill", "Minimum match score: " + cfg.dense_threshold));
        ragPills.appendChild(el("span", "timing-pill", "Average match score: " + (rag.mean_observed_confidence != null ? rag.mean_observed_confidence : "none yet")));
        ragPills.appendChild(el("span", "timing-pill", "Searches run: " + (counters.total_queries || 0)));
        ragPills.appendChild(el("span", "timing-pill", "Offline guide hits: " + (counters.prebuilt_hits || 0)));
        ragPills.appendChild(el("span", "timing-pill", "Fetched city guides: " + (counters.ondemand_hits || 0)));
        ragPills.appendChild(el("span", "timing-pill", "Web fallbacks: " + (counters.tavily_fallbacks || 0)));
        ragSec.appendChild(ragPills);
        underHoodBody.appendChild(ragSec);

        var geoSec = el("div", "detail-section");
        geoSec.appendChild(el("h4", "detail-heading", "Map stop placement (" + (geo.max_radius_km || 50) + " km city check)"));
        var geoPills = el("div", "timing-pills");
        geoPills.appendChild(el("span", "timing-pill", "Places checked: " + (geo.lookups || 0)));
        geoPills.appendChild(el("span", "timing-pill", "OpenStreetMap matches: " + (geo.nominatim_hits || 0)));
        geoPills.appendChild(el("span", "timing-pill", "Photon matches: " + (geo.photon_hits || 0)));
        geoPills.appendChild(el("span", "timing-pill", "ArcGIS matches: " + (geo.arcgis_hits || 0)));
        geoPills.appendChild(el("span", "timing-pill", "Outside city radius skipped: " + (geo.radius_rejections || 0)));
        geoSec.appendChild(geoPills);
        underHoodBody.appendChild(geoSec);

        var baseSec = el("div", "detail-section");
        baseSec.appendChild(el("h4", "detail-heading", "Measured retrieval benchmark (" + ((mon.eval_baseline || {}).dataset || "test set") + ")"));
        var basePills = el("div", "timing-pills");
        basePills.appendChild(el("span", "timing-pill", "Top-5 recall: " + base.hit_at_5));
        basePills.appendChild(el("span", "timing-pill", "Mean rank score: " + base.mrr_at_5));
        basePills.appendChild(el("span", "timing-pill", "Median lookup time: " + base.mean_latency_ms + " ms"));
        basePills.appendChild(el("span", "timing-pill", "Off-topic queries rejected: " + base.test_neg_rejected_rate));
        baseSec.appendChild(basePills);
        underHoodBody.appendChild(baseSec);
      }

      if (rl && rl.arms) {
        var rlSec = el("div", "detail-section");
        rlSec.appendChild(el("h4", "detail-heading", "How search weighting adapts from feedback"));
        rlSec.appendChild(el("p", "cred-hint", "Each plan picks between keyword-heavy, meaning-heavy, or web-assisted guide search based on " + (rl.total_pulls || 0) + " past trips and user feedback."));
        var list = el("div", "rl-stats-list");
        var arms = rl.arms || {};
        Object.keys(arms).forEach(function (name) {
          var info = arms[name];
          var row = el("div", "rl-arm-row");
          var top = el("div", "rl-arm-top");
          top.appendChild(el("strong", null, name.replace(/_/g, " ")));
          top.appendChild(el("span", "rl-arm-metrics", info.pulls + " runs, score " + Number(info.mean_reward || 0).toFixed(2)));
          row.appendChild(top);

          var track = el("div", "rl-arm-track");
          var fill = el("div", "rl-arm-fill");
          var pct = Math.max(4, Math.min(100, Math.round((info.mean_reward || 0) * 100)));
          fill.style.width = (info.pulls ? pct : 0) + "%";
          track.appendChild(fill);
          row.appendChild(track);
          list.appendChild(row);
        });
        rlSec.appendChild(list);
        underHoodBody.appendChild(rlSec);
      }

      if (!mon && !rl) {
        underHoodBody.appendChild(el("p", "cred-loading", "Could not load system notes right now."));
      }
    });
  }

  function openUnderHoodModal() {
    if (!underHoodModal) return;
    underHoodModal.hidden = false;
    underHoodScrim.hidden = false;
    loadUnderHoodData();
  }

  if (underHoodBtn) underHoodBtn.addEventListener("click", openUnderHoodModal);
  if (underHoodRefresh) underHoodRefresh.addEventListener("click", loadUnderHoodData);
  if ($("underHoodClose")) $("underHoodClose").addEventListener("click", closeUnderHoodModal);
  if (underHoodScrim) underHoodScrim.addEventListener("click", closeUnderHoodModal);

  /* ============================================================
     message rendering
     ============================================================ */

  function renderUser(text) {
    var wrap = el("div", "msg msg-user");
    wrap.appendChild(el("div", "bubble-user", text));
    messages.appendChild(wrap);
    return wrap;
  }

  /* Agent fields are not always strings: MCP tools return content blocks
     (arrays of {type,text}) and raw tool payloads (objects). Coerce anything
     into renderable text rather than assuming .trim() exists. */
  function toText(value) {
    if (value === null || value === undefined) return "";
    if (typeof value === "string") return value;
    if (typeof value === "number" || typeof value === "boolean") return String(value);

    if (Array.isArray(value)) {
      return value.map(toText).filter(Boolean).join("\n\n");
    }

    if (typeof value === "object") {
      // LangChain / MCP content block shapes
      if (typeof value.text === "string") return value.text;
      if (typeof value.content === "string") return value.content;
      if (Array.isArray(value.content)) return toText(value.content);

      try {
        return "```json\n" + JSON.stringify(value, null, 2) + "\n```";
      } catch (e) {
        return String(value);
      }
    }

    return String(value);
  }

  function mdBlock(source, emptyText) {
    var box = el("div", "md");
    var text = toText(source).trim();

    if (!text) {
      var empty = el("div", "md-empty");
      empty.appendChild(icon("M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"));
      empty.appendChild(el("span", null, emptyText || "No data returned for this section."));
      box.appendChild(empty);
      return box;
    }

    box.innerHTML = window.MD.render(text);
    box.querySelectorAll("h1, h2, h3, h4").forEach(function (heading) {
      var match = (heading.textContent || "").trim().match(/^Day\s*(\d+)/i);
      if (match) {
        var dayNum = Math.max(1, parseInt(match[1], 10) || 1);
        var slot = ((dayNum - 1) % 6) + 1;
        heading.setAttribute("data-day", String(dayNum));
        heading.setAttribute("data-line", String(slot));
      }
    });
    return box;
  }

  function toolButton(label, pathD, handler) {
    var b = el("button", "icon-btn sm");
    b.type = "button";
    b.title = label;
    b.setAttribute("aria-label", label);
    b.appendChild(icon(pathD));
    b.addEventListener("click", handler);
    return b;
  }

  function plainTextOf(result) {
    return ["# " + (result.__query || "Trip plan"), "", toText(result.answer)].join("\n");
  }

  var destPhotoCache = {};

  function stripHtmlText(html) {
    if (!html) return "";
    var tmp = document.createElement("div");
    tmp.innerHTML = String(html);
    return (tmp.textContent || tmp.innerText || "").replace(/\s+/g, " ").trim();
  }

  function extractDestinationName(result) {
    var allStops = []
      .concat(Array.isArray(result.map_points) ? result.map_points : [])
      .concat(Array.isArray(result.pending_stops) ? result.pending_stops : []);
    for (var i = 0; i < allStops.length; i++) {
      if (allStops[i] && allStops[i].destination) {
        return String(allStops[i].destination).trim();
      }
    }
    var cites = Array.isArray(result.guide_citations) ? result.guide_citations : [];
    for (var j = 0; j < cites.length; j++) {
      var lbl = (cites[j] && (cites[j].label || cites[j].source)) || "";
      var cm = lbl.match(/Wikivoyage:\s*([^>|]+)/i);
      if (cm && cm[1]) return cm[1].trim();
    }
    var q = String(result.__query || "").trim();
    var qm = q.match(/\btrip\s+to\s+([A-Z][A-Za-z\s-]{1,28}?)(?:\s+(?:from|in|for|on|under|with|\d|,|\.)|$)/)
          || q.match(/\bto\s+([A-Z][A-Za-z\s-]{1,28}?)(?:\s+(?:from|in|for|on|under|with|\d|,|\.)|$)/);
    if (qm && qm[1]) return qm[1].trim();
    return $("fTo") ? $("fTo").value.trim() : "";
  }

  function fetchDestinationPhoto(dest) {
    if (!dest) return Promise.resolve(null);
    var key = dest.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(destPhotoCache, key)) {
      return Promise.resolve(destPhotoCache[key]);
    }
    var wpUrl = "https://en.wikipedia.org/w/api.php?action=query&format=json&origin=*&prop=pageimages&piprop=thumbnail|name&pithumbsize=960&redirects=1&titles=" + encodeURIComponent(dest);
    return fetch(wpUrl)
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) {
        var pages = data && data.query && data.query.pages;
        if (!pages) return null;
        var page = pages[Object.keys(pages)[0]];
        if (!page || !page.thumbnail || !page.thumbnail.source || !page.pageimage) return null;
        if (/\.svg$/i.test(page.pageimage)) return null;
        var imgUrl = page.thumbnail.source;
        var fileTitle = "File:" + page.pageimage;
        var commonsUrl = "https://commons.wikimedia.org/w/api.php?action=query&format=json&origin=*&prop=imageinfo&iiprop=url|extmetadata&titles=" + encodeURIComponent(fileTitle);
        return fetch(commonsUrl)
          .then(function (r2) { return r2.ok ? r2.json() : null; })
          .then(function (metaData) {
            var mPages = metaData && metaData.query && metaData.query.pages;
            if (!mPages) return null;
            var mPage = mPages[Object.keys(mPages)[0]];
            var info = mPage && mPage.imageinfo && mPage.imageinfo[0];
            var ext = info && info.extmetadata;
            var license = ext && ext.LicenseShortName && ext.LicenseShortName.value;
            if (!license) return null;
            var artist = stripHtmlText(ext && ext.Artist && ext.Artist.value) || "Wikimedia contributor";
            var licenseUrl = (ext && ext.LicenseUrl && ext.LicenseUrl.value) || "";
            var descUrl = (info && info.descriptionurl) || ("https://commons.wikimedia.org/wiki/" + encodeURIComponent(fileTitle));
            return {
              dest: page.title || dest,
              src: imgUrl,
              artist: artist,
              license: license,
              licenseUrl: /^https?:\/\//i.test(licenseUrl) ? licenseUrl : "",
              fileUrl: /^https?:\/\//i.test(descUrl) ? descUrl : ""
            };
          });
      })
      .then(function (photo) {
        destPhotoCache[key] = photo;
        return photo;
      })
      .catch(function () {
        return null;
      });
  }

  function attachDestinationPhoto(planPane, result) {
    var dest = extractDestinationName(result);
    if (!dest) return;
    fetchDestinationPhoto(dest).then(function (photo) {
      if (!photo || !photo.src || !planPane.isConnected) return;
      var fig = el("figure", "plan-photo");
      var img = document.createElement("img");
      img.className = "plan-photo-img";
      img.src = photo.src;
      img.alt = photo.dest;
      img.loading = "lazy";
      img.addEventListener("error", function () {
        if (fig.parentNode) fig.parentNode.removeChild(fig);
      });
      fig.appendChild(img);

      var cap = el("figcaption", "plan-photo-caption");
      cap.appendChild(document.createTextNode("Photo of " + photo.dest + " by " + photo.artist + ", "));
      if (photo.licenseUrl) {
        var licLink = el("a", null, photo.license);
        licLink.href = photo.licenseUrl;
        licLink.target = "_blank";
        licLink.rel = "noopener";
        cap.appendChild(licLink);
      } else {
        cap.appendChild(document.createTextNode(photo.license));
      }
      cap.appendChild(document.createTextNode(" via "));
      var srcLink = el("a", null, "Wikimedia Commons");
      srcLink.href = photo.fileUrl;
      srcLink.target = "_blank";
      srcLink.rel = "noopener";
      cap.appendChild(srcLink);
      cap.appendChild(document.createTextNode("."));
      fig.appendChild(cap);

      planPane.insertBefore(fig, planPane.firstChild);
    });
  }

  function parseTripSummaryMeta(result) {
    var q = String(result.__query || "").trim();
    var dest = extractDestinationName(result);
    var daysM = q.match(/\b(\d{1,2})\s*[- ]?\s*day/i);
    var fromM = q.match(/\bfrom\s+([A-Z][A-Za-z\s-]{1,26}?)(?:\s+(?:in|for|on|with|covering|focused|,|\.)|$)/);
    var pplM = q.match(/\bfor\s+(\d{1,2})\s*(?:traveller|traveler|person|people)/i);
    var days = daysM ? daysM[1] : ($("fDays") && $("fDays").value.trim()) || "";
    var from = fromM ? fromM[1].trim() : ($("fFrom") && $("fFrom").value.trim()) || "";
    var people = pplM ? pplM[1] : ($("fPeople") && $("fPeople").value.trim()) || "";

    var headParts = [];
    if (dest) headParts.push(dest);
    if (days) headParts.push(days + (days === "1" ? " day" : " days"));
    if (from) headParts.push("from " + from);
    if (people) headParts.push(people + (people === "1" ? " traveller" : " travellers"));

    return {
      dest: dest,
      days: days,
      from: from,
      people: people,
      label: headParts.length ? headParts.join(", ") : "Itinerary summary"
    };
  }

  function buildGpxRoute(result, points) {
    function escXml(s) {
      return String(s || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }
    var valid = (points || []).filter(function (pt) {
      return pt && typeof pt.lat === "number" && isFinite(pt.lat) &&
        typeof pt.lng === "number" && isFinite(pt.lng);
    });
    var title = parseTripSummaryMeta(result).label || "TravelAI Route";
    var lines = [
      '<?xml version="1.0" encoding="UTF-8"?>',
      '<gpx version="1.1" creator="TravelAI" xmlns="http://www.topografix.com/GPX/1/1">',
      "  <metadata><name>" + escXml(title) + "</name></metadata>"
    ];
    valid.forEach(function (pt) {
      lines.push('  <wpt lat="' + pt.lat + '" lon="' + pt.lng + '">');
      lines.push("    <name>" + escXml((pt.day ? "Day " + pt.day + ": " : "") + (pt.name || "Stop")) + "</name>");
      if (pt.category) lines.push("    <type>" + escXml(pt.category) + "</type>");
      lines.push("  </wpt>");
    });
    if (valid.length >= 2) {
      lines.push("  <trk><name>" + escXml(title) + "</name><trkseg>");
      valid.forEach(function (pt) {
        lines.push('    <trkpt lat="' + pt.lat + '" lon="' + pt.lng + '"><name>' + escXml(pt.name || "Stop") + "</name></trkpt>");
      });
      lines.push("  </trkseg></trk>");
    }
    lines.push("</gpx>");
    return lines.join("\n");
  }

  function renderResult(result) {
    var card = el("article", "card");
    var summaryMeta = parseTripSummaryMeta(result);
    var checkedStamp = result.__checkedAt || new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

    /* head */
    var head = el("div", "card-head");
    var avatar = el("div", "card-avatar");
    avatar.appendChild(icon("M17.8 19.2 16 11l3.5-3.5a2.1 2.1 0 0 0-3-3L13 8 4.8 6.2a.8.8 0 0 0-.8 1.3L8 11l-2 2-2.2-.5a.6.6 0 0 0-.6 1L5 16l2.5 1.8a.6.6 0 0 0 1-.6L8 15l2-2 3.5 4a.8.8 0 0 0 1.3-.8Z"));
    head.appendChild(avatar);

    var mapPoints = Array.isArray(result.map_points) ? result.map_points : [];
    var pendingStops = Array.isArray(result.pending_stops) ? result.pending_stops : [];
    var totalStops = mapPoints.length + pendingStops.length;
    var citations = Array.isArray(result.guide_citations) ? result.guide_citations : [];

    var metaParts = [];
    if (result.__elapsedSec) metaParts.push("Ready in " + result.__elapsedSec + "s");
    if (totalStops) metaParts.push(totalStops + " map stops");
    if (citations.length) metaParts.push(citations.length + " sources");
    metaParts.push("data from " + checkedStamp);

    var titleTag = document.querySelector(".card") ? "h2" : "h1";
    var titleBox = el("div", "card-title");
    var titleRow = el("div", "card-title-row");
    titleRow.appendChild(el(titleTag, "card-heading", summaryMeta.label));

    var editBtn = el("button", "edit-trip-btn", "Edit trip");
    editBtn.type = "button";
    editBtn.addEventListener("click", function () {
      if (summaryMeta.from && $("fFrom")) $("fFrom").value = summaryMeta.from;
      if (summaryMeta.dest && $("fTo")) $("fTo").value = summaryMeta.dest;
      if (summaryMeta.days && $("fDays")) $("fDays").value = summaryMeta.days;
      if (summaryMeta.people && $("fPeople")) $("fPeople").value = summaryMeta.people;
      setInputMode("fields");
      if (plannerPanel && plannerPanel.scrollIntoView) {
        plannerPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
      if ($("fTo")) $("fTo").focus();
    });
    titleRow.appendChild(editBtn);

    titleBox.appendChild(titleRow);
    titleBox.appendChild(el("small", null, metaParts.join(", ")));
    head.appendChild(titleBox);

    var tabUid = "card-" + Date.now() + "-" + Math.floor(Math.random() * 10000);

    var tabs = el("div", "card-tabs");
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", "Result view");

    var planTab = el("button", "card-tab is-active", "Plan");
    planTab.type = "button";
    planTab.id = tabUid + "-tab-plan";
    planTab.setAttribute("role", "tab");
    planTab.setAttribute("aria-selected", "true");
    planTab.setAttribute("aria-controls", tabUid + "-panel-plan");
    planTab.setAttribute("tabindex", "0");

    var mapTab = el("button", "card-tab");
    mapTab.type = "button";
    mapTab.id = tabUid + "-tab-map";
    mapTab.setAttribute("role", "tab");
    mapTab.setAttribute("aria-selected", "false");
    mapTab.setAttribute("aria-controls", tabUid + "-panel-map");
    mapTab.setAttribute("tabindex", "-1");
    mapTab.appendChild(el("span", null, "Map"));
    if (totalStops) {
      mapTab.appendChild(el("span", "tab-count", String(totalStops)));
    }

    var detailsTab = el("button", "card-tab");
    detailsTab.type = "button";
    detailsTab.id = tabUid + "-tab-sources";
    detailsTab.setAttribute("role", "tab");
    detailsTab.setAttribute("aria-selected", "false");
    detailsTab.setAttribute("aria-controls", tabUid + "-panel-sources");
    detailsTab.setAttribute("tabindex", "-1");
    detailsTab.appendChild(el("span", null, "Sources"));
    var warnings = Array.isArray(result.warnings) ? result.warnings.filter(Boolean) : [];
    if (warnings.length) {
      var warnBox = el("div", "step-warnings-banner");
      warnBox.setAttribute("role", "status");
      warnBox.appendChild(
        el("strong", "step-warnings-title", "Completed with " + warnings.length + " step warning" + (warnings.length > 1 ? "s" : "") + ":")
      );
      var warnList = el("ul", "step-warnings-list");
      warnings.forEach(function (w) {
        warnList.appendChild(el("li", null, String(w)));
      });
      warnBox.appendChild(warnList);
      planPane.appendChild(warnBox);
    }
    if (citations.length) {
      detailsTab.appendChild(el("span", "tab-count", String(citations.length)));
    }

    tabs.appendChild(planTab);
    tabs.appendChild(mapTab);
    tabs.appendChild(detailsTab);
    head.appendChild(tabs);

    var tools = el("div", "card-tools");

    tools.appendChild(toolButton("Copy plan", "M8 4h10a2 2 0 0 1 2 2v10M16 8H6a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V10a2 2 0 0 0-2-2Z", function () {
      var text = plainTextOf(result);
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          function () { toast("Copied itinerary."); },
          function () { toast("Could not copy itinerary."); }
        );
      } else {
        toast("Clipboard is not available.");
      }
    }));

    tools.appendChild(toolButton("Download as Markdown", "M12 3v12m0 0 4-4m-4 4-4-4M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2", function () {
      var blob = new Blob([plainTextOf(result)], { type: "text/markdown;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "travelai-plan.md";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    }));

    tools.appendChild(toolButton("Export Calendar (.ics)", "M8 2v4m8-4v4M3 10h18M5 4h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Z", function () {
      var icsText = buildIcsCalendar(result, mapPoints.concat(pendingStops));
      var blob = new Blob([icsText], { type: "text/calendar;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "travelai-itinerary.ics";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      toast("Saved calendar file (.ics).");
    }));

    tools.appendChild(toolButton("Export GPX route (.gpx)", "M4 18 9 6l6 10 5-8", function () {
      var pts = (mapHandle && mapHandle.getPoints) ? mapHandle.getPoints() : mapPoints;
      var validPts = (pts || []).filter(function (p) {
        return p && typeof p.lat === "number" && typeof p.lng === "number";
      });
      if (!validPts.length) {
        toast("Open the Map tab to finish locating stops before exporting GPX.");
        return;
      }
      var gpxText = buildGpxRoute(result, validPts);
      var blob = new Blob([gpxText], { type: "application/gpx+xml;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "travelai-route.gpx";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      toast("Saved GPX route (.gpx).");
    }));

    tools.appendChild(toolButton("Print itinerary", "M6 9V3h12v6M6 18H4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-2M6 14h12v7H6z", function () {
      window.print();
    }));

    head.appendChild(tools);
    card.appendChild(head);

    var body = el("div", "card-body");
    var planPane = el("div", "plan-pane");
    planPane.id = tabUid + "-panel-plan";
    planPane.setAttribute("role", "tabpanel");
    planPane.setAttribute("aria-labelledby", planTab.id);
    var warnings = Array.isArray(result.warnings) ? result.warnings.filter(Boolean) : [];
    if (warnings.length) {
      var warnBox = el("div", "step-warnings-banner");
      warnBox.setAttribute("role", "status");
      warnBox.appendChild(
        el("strong", "step-warnings-title", "Completed with " + warnings.length + " step warning" + (warnings.length > 1 ? "s" : "") + ":")
      );
      var warnList = el("ul", "step-warnings-list");
      warnings.forEach(function (w) {
        warnList.appendChild(el("li", null, String(w)));
      });
      warnBox.appendChild(warnList);
      planPane.appendChild(warnBox);
    }
    if (citations.length) {
      var kbyg = el("section", "know-before-go");
      kbyg.appendChild(el("h2", "kbyg-head", "Know before you go"));
      kbyg.appendChild(el("p", "kbyg-note", "Local context and place details in this plan draw on the cited travel guides below."));
      var kbygChips = el("div", "kbyg-chips");
      citations.forEach(function (c) {
        var chipLink = c.url ? document.createElement("a") : el("span");
        chipLink.className = "kbyg-chip";
        if (c.url) {
          chipLink.href = c.url;
          chipLink.target = "_blank";
          chipLink.rel = "noopener";
        }
        chipLink.appendChild(el("span", "source-id", "[" + c.id + "]"));
        chipLink.appendChild(el("span", null, c.label || c.source || "Guide source"));
        kbygChips.appendChild(chipLink);
      });
      kbyg.appendChild(kbygChips);
      planPane.appendChild(kbyg);
    }
    planPane.appendChild(mdBlock(result.answer, "No itinerary text was returned. Try adding dates or a city name and re-running."));
    attachDestinationPhoto(planPane, result);
    var disclaimer = el("p", "cred-hint", "Prices are estimates, check before booking. Data checked " + checkedStamp + ".");
    disclaimer.style.marginTop = "14px";
    planPane.appendChild(disclaimer);

    var mapPane = el("div", "map-pane");
    mapPane.id = tabUid + "-panel-map";
    mapPane.setAttribute("role", "tabpanel");
    mapPane.setAttribute("aria-labelledby", mapTab.id);
    mapPane.hidden = true;

    var detailsPane = el("div", "details-pane");
    detailsPane.id = tabUid + "-panel-sources";
    detailsPane.setAttribute("role", "tabpanel");
    detailsPane.setAttribute("aria-labelledby", detailsTab.id);
    detailsPane.hidden = true;
    buildDetailsPane(detailsPane, result, citations, checkedStamp);

    body.appendChild(planPane);
    body.appendChild(mapPane);
    body.appendChild(detailsPane);
    card.appendChild(body);

    if (result.rl && result.rl.decision_id) {
      var rlBar = el("div", "card-rl");
      var rlMain = el("div", "rl-main-row");
      var rlPrompt = el("span", "rl-question", "Was this plan useful?");
      rlMain.appendChild(rlPrompt);

      var rlActions = el("div", "rl-actions");
      var upBtn = el("button", "rl-btn", "Yes");
      upBtn.type = "button";
      var downBtn = el("button", "rl-btn", "No");
      downBtn.type = "button";

      var reasonRow = el("div", "rl-reason-row");
      reasonRow.hidden = true;
      var reasonInput = el("input", "rl-reason-input");
      reasonInput.type = "text";
      reasonInput.placeholder = "Optional: tell us why";
      reasonInput.setAttribute("aria-label", "Optional feedback reason");
      var reasonSave = el("button", "rl-btn", "Send note");
      reasonSave.type = "button";
      reasonSave.addEventListener("click", function () {
        reasonInput.disabled = true;
        reasonSave.disabled = true;
        reasonSave.textContent = "Saved";
        toast("Note recorded locally. Thank you.");
      });
      reasonRow.appendChild(reasonInput);
      reasonRow.appendChild(reasonSave);

      function sendVote(rating, chosenBtn) {
        upBtn.disabled = true;
        downBtn.disabled = true;
        chosenBtn.classList.add("is-selected");
        reasonRow.hidden = false;

        fetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decision_id: result.rl.decision_id, rating: rating })
        })
          .then(function (r) { return r.json(); })
          .then(function (data) {
            if (data && data.success) {
              toast("Feedback saved. Thank you.");
            } else {
              toast((data && data.error) || "Could not save feedback.");
            }
          })
          .catch(function () {
            toast("Could not reach the server to save feedback.");
          });
      }

      upBtn.addEventListener("click", function () { sendVote(1, upBtn); });
      downBtn.addEventListener("click", function () { sendVote(-1, downBtn); });
      rlActions.appendChild(upBtn);
      rlActions.appendChild(downBtn);
      rlMain.appendChild(rlActions);
      rlBar.appendChild(rlMain);
      rlBar.appendChild(reasonRow);
      card.appendChild(rlBar);
    }

    function geocodePendingStop(stop) {
      var qs = "q=" + encodeURIComponent(stop.name || "");
      if (stop.destination) {
        qs += "&destination=" + encodeURIComponent(stop.destination);
      }
      return fetch("/api/geocode?" + qs)
        .then(function (r) { return r.json(); })
        .then(function (payload) {
          if (!payload || !payload.success || !payload.result) return null;
          return {
            day: stop.day || 1,
            name: stop.name,
            category: stop.category || "other",
            lat: payload.result.lat,
            lng: payload.result.lng,
            display_name: payload.result.display_name,
            provider: payload.result.provider
          };
        });
    }

    var mapHandle = null;
    var activeView = "plan";
    var desktopSplitMq = window.matchMedia ? window.matchMedia("(min-width: 1024px)") : null;

    function ensureMapMounted() {
      if (!mapHandle && window.TravelMap) {
        mapHandle = window.TravelMap.render(mapPane, mapPoints, {
          pendingStops: pendingStops,
          geocodeFn: geocodePendingStop,
          onResolved: function (resolved, origStop) {
            mapPoints.push(resolved);
            var idx = pendingStops.indexOf(origStop);
            if (idx !== -1) pendingStops.splice(idx, 1);
          }
        });
      }
      if (mapHandle && mapHandle.invalidateSize) {
        requestAnimationFrame(function () {
          if (!mapPane.hidden) mapHandle.invalidateSize();
        });
        setTimeout(function () {
          if (!mapPane.hidden) mapHandle.invalidateSize();
        }, 80);
      }
    }

    function syncPanes() {
      var isDesktop = !!(desktopSplitMq && desktopSplitMq.matches);
      var isPlan = activeView === "plan";
      var isMap = activeView === "map";
      var isDetails = activeView === "details";

      planTab.classList.toggle("is-active", isPlan);
      planTab.setAttribute("aria-selected", isPlan ? "true" : "false");
      planTab.setAttribute("tabindex", isPlan ? "0" : "-1");
      mapTab.classList.toggle("is-active", isMap);
      mapTab.setAttribute("aria-selected", isMap ? "true" : "false");
      mapTab.setAttribute("tabindex", isMap ? "0" : "-1");
      detailsTab.classList.toggle("is-active", isDetails);
      detailsTab.setAttribute("aria-selected", isDetails ? "true" : "false");
      detailsTab.setAttribute("tabindex", isDetails ? "0" : "-1");

      body.classList.toggle("is-split", isDesktop && isPlan);
      body.classList.toggle("is-map-solo", isMap);

      planPane.hidden = !isPlan;
      mapPane.hidden = isDesktop ? !(isPlan || isMap) : !isMap;
      detailsPane.hidden = !isDetails;

      if (!mapPane.hidden) {
        ensureMapMounted();
      }
    }

    function showTab(view) {
      activeView = view;
      syncPanes();
    }

    var tabOrder = [
      { key: "plan", btn: planTab },
      { key: "map", btn: mapTab },
      { key: "details", btn: detailsTab }
    ];

    tabOrder.forEach(function (entry, idx) {
      entry.btn.addEventListener("click", function () { showTab(entry.key); });
      entry.btn.addEventListener("keydown", function (e) {
        var nextIdx = null;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabOrder.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabOrder.length) % tabOrder.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabOrder.length - 1;
        if (nextIdx !== null) {
          e.preventDefault();
          showTab(tabOrder[nextIdx].key);
          tabOrder[nextIdx].btn.focus();
        }
      });
    });

    if (desktopSplitMq && desktopSplitMq.addEventListener) {
      desktopSplitMq.addEventListener("change", syncPanes);
    }

    var wrap = el("div", "msg");
    wrap.appendChild(card);
    messages.appendChild(wrap);
    requestAnimationFrame(syncPanes);
    return wrap;
  }

  function buildDetailsPane(container, result, citations, checkedStamp) {
    var warnings = Array.isArray(result.warnings) ? result.warnings.filter(Boolean) : [];
    if (warnings.length) {
      var warnBox = el("div", "step-warnings-banner");
      warnBox.setAttribute("role", "status");
      warnBox.appendChild(
        el("strong", "step-warnings-title", "Completed with " + warnings.length + " step warning" + (warnings.length > 1 ? "s" : "") + ":")
      );
      var warnList = el("ul", "step-warnings-list");
      warnings.forEach(function (w) {
        warnList.appendChild(el("li", null, String(w)));
      });
      warnBox.appendChild(warnList);
      planPane.appendChild(warnBox);
    }
    if (citations.length) {
      var srcSec = el("section", "detail-section");
      srcSec.appendChild(el("h4", "detail-heading", "Guide sources (" + citations.length + ")"));
      var srcList = el("div", "source-list");
      citations.forEach(function (c) {
        var item = c.url ? document.createElement("a") : el("div");
        item.className = "source-chip";
        if (c.url) {
          item.href = c.url;
          item.target = "_blank";
          item.rel = "noopener";
        }
        item.appendChild(el("span", "source-id", "[" + c.id + "]"));
        item.appendChild(el("span", "source-label", c.label || c.source || "Guide"));
        srcList.appendChild(item);
      });
      srcSec.appendChild(srcList);
      container.appendChild(srcSec);
    }

    var timings = result.timings_ms || {};
    var timingKeys = Object.keys(timings);
    if (timingKeys.length) {
      var tSec = el("section", "detail-section");
      tSec.appendChild(el("h4", "detail-heading", "Step timings"));
      var tRow = el("div", "timing-pills");
      timingKeys.forEach(function (k) {
        tRow.appendChild(el("span", "timing-pill", k.replace("_ms", "") + ": " + timings[k] + " ms"));
      });
      tSec.appendChild(tRow);
      container.appendChild(tSec);
    }

    var sections = [
      { title: "Flight options", data: result.flight_results, empty: "No flight notes returned for this route.", estimate: true },
      { title: "Stay options", data: result.hotel_results, empty: "No accommodation notes returned for this route.", estimate: true },
      { title: "Weather outlook", data: result.weather_results, empty: "No seasonal weather summary returned.", estimate: false }
    ];

    sections.forEach(function (s) {
      var sec = el("section", "detail-section");
      sec.appendChild(el("h4", "detail-heading", s.title));
      sec.appendChild(mdBlock(s.data, s.empty));
      if (s.estimate) {
        var est = el("p", "cred-hint", "Prices are estimates, check before booking.");
        est.style.marginTop = "8px";
        sec.appendChild(est);
      }
      container.appendChild(sec);
    });

    var note = el("p", "cred-hint", "Data checked " + (checkedStamp || "just now") + ". Flight fares, hotel rates, and route distances are planning estimates.");
    note.style.marginTop = "12px";
    container.appendChild(note);
  }

  function buildIcsCalendar(result, allStops) {
    function pad2(n) { return n < 10 ? "0" + n : String(n); }
    function fmtDate(d) {
      return d.getUTCFullYear() + pad2(d.getUTCMonth() + 1) + pad2(d.getUTCDate());
    }
    function escIcs(s) {
      return String(s || "").replace(/\\/g, "\\\\").replace(/,/g, "\\,").replace(/;/g, "\\;").replace(/\n/g, "\\n");
    }

    var startBase = new Date();
    startBase.setUTCDate(startBase.getUTCDate() + 1);
    var byDay = {};
    (allStops || []).forEach(function (st) {
      var d = Math.max(1, Number(st.day) || 1);
      if (!byDay[d]) byDay[d] = [];
      byDay[d].push(st);
    });

    var days = Object.keys(byDay).map(Number).sort(function (a, b) { return a - b; });
    if (!days.length) days = [1];

    var lines = [
      "BEGIN:VCALENDAR",
      "VERSION:2.0",
      "PRODID:-//TravelAI//Itinerary Export//EN"
    ];
    days.forEach(function (dayNum) {
      var evStart = new Date(startBase.getTime() + (dayNum - 1) * 86400000);
      var evEnd = new Date(evStart.getTime() + 86400000);
      var stops = byDay[dayNum] || [];
      var summary = "TravelAI Day " + dayNum + (stops.length ? ": " + stops.slice(0, 3).map(function (s) { return s.name; }).join(", ") : "");
      var desc = stops.length
        ? stops.map(function (s, i) { return (i + 1) + ". " + s.name + (s.category ? " (" + s.category + ")" : ""); }).join("\n")
        : (result.__query || "TravelAI Trip Plan");

      lines.push("BEGIN:VEVENT");
      lines.push("UID:travelai-day-" + dayNum + "-" + Date.now() + "@travelai");
      lines.push("DTSTART;VALUE=DATE:" + fmtDate(evStart));
      lines.push("DTEND;VALUE=DATE:" + fmtDate(evEnd));
      lines.push("SUMMARY:" + escIcs(summary));
      lines.push("DESCRIPTION:" + escIcs(desc));
      lines.push("END:VEVENT");
    });
    lines.push("END:VCALENDAR");
    return lines.join("\r\n");
  }

  function renderError(message, kind, retryPrompt) {
    var card = el("article", "card error-card");
    var body = el("div", "error-body");
    body.appendChild(icon("M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z", "error-ico"));

    var copy = {
      server: {
        title: "Could not finish this itinerary",
        detail: "The server ran into a problem building your plan. Try simplifying the destination or dates, then run it again."
      },
      network: {
        title: "Lost connection to the server",
        detail: "The request dropped or timed out while the server was busy. Wait a few seconds and retry, or check Settings."
      },
      render: {
        title: "Could not display this response",
        detail: "The server returned data in an unexpected format. Retry the request or start a new trip."
      },
      cancelled: {
        title: "Planning stopped",
        detail: "You cancelled this request. Edit your fields or click Retry request whenever you are ready."
      },
      setup: {
        title: "Add your API keys to start planning",
        detail: "Open Settings and enter a valid model key before running another trip."
      }
    }[kind || "server"];

    var textBox = el("div", "error-content");
    textBox.appendChild(el("strong", null, copy.title));
    textBox.appendChild(el("p", null, copy.detail));
    if (message) textBox.appendChild(el("code", null, message));

    var actions = el("div", "error-actions");
    if (kind === "setup") {
      var open = el("button", "btn btn-primary btn-sm", "Open settings");
      open.type = "button";
      open.addEventListener("click", openSettings);
      actions.appendChild(open);
    } else if (retryPrompt) {
      var retry = el("button", "btn btn-soft btn-sm", "Retry request");
      retry.type = "button";
      retry.addEventListener("click", function () { send(retryPrompt); });
      actions.appendChild(retry);
    }
    if (actions.children.length) textBox.appendChild(actions);

    body.appendChild(textBox);
    card.appendChild(body);

    var wrap = el("div", "msg");
    wrap.appendChild(card);
    messages.appendChild(wrap);
    return wrap;
  }

  /* ---------------- pipeline (loading checklist + result skeleton) ---------------- */

  function renderPipeline(onStop) {
    var card = el("article", "card progress-card");

    var head = el("div", "progress-head");
    var headLeft = el("div", "progress-title-group");
    var label = el("span", "progress-label", PIPELINE_STEPS[0].label);
    label.setAttribute("aria-live", "polite");
    var etaNote = el("span", "progress-hint", "Plans usually take about a minute.");
    headLeft.appendChild(label);
    headLeft.appendChild(etaNote);

    var meta = el("span", "progress-meta");
    var stepCounter = el("b", null, "0 of 7 steps");
    stepCounter.setAttribute("aria-live", "polite");
    meta.appendChild(stepCounter);
    meta.appendChild(el("span", "progress-sep", ", "));
    var timer = el("span", null, "0s");
    meta.appendChild(timer);

    if (typeof onStop === "function") {
      var stopBtn = el("button", "btn btn-ghost btn-xs progress-stop-btn", "Stop");
      stopBtn.type = "button";
      stopBtn.addEventListener("click", function () {
        stopBtn.disabled = true;
        stopBtn.textContent = "Stopping...";
        onStop();
      });
      meta.appendChild(stopBtn);
    }

    head.appendChild(headLeft);
    head.appendChild(meta);
    card.appendChild(head);

    var body = el("div", "pipeline-grid");

    var list = el("ol", "pipeline-list");
    var stepRows = [];
    var stepState = {};
    var doneCount = 0;

    PIPELINE_STEPS.forEach(function (step, idx) {
      var li = el("li", "pipeline-step");
      var state = idx === 0 ? "active" : "pending";
      stepState[step.id] = state;
      li.setAttribute("data-state", state);

      var mark = el("span", "step-mark");
      mark.setAttribute("aria-hidden", "true");
      var text = el("span", "step-label", step.label);
      var tag = el("span", "step-status", state === "active" ? "In progress" : "Pending");

      li.appendChild(mark);
      li.appendChild(text);
      li.appendChild(tag);
      list.appendChild(li);
      stepRows.push({ id: step.id, li: li, tag: tag, label: step.label, weight: step.weight });
    });

    var skeleton = el("div", "pipeline-skeleton");
    skeleton.setAttribute("aria-hidden", "true");
    skeleton.innerHTML =
      '<div class="skel-col">' +
      '  <div class="skel-line skel-h"></div>' +
      '  <div class="skel-line"></div>' +
      '  <div class="skel-line skel-mid"></div>' +
      '  <div class="skel-table"></div>' +
      '  <div class="skel-line skel-h"></div>' +
      '  <div class="skel-line skel-short"></div>' +
      '</div>' +
      '<div class="skel-map"></div>';

    body.appendChild(list);
    body.appendChild(skeleton);
    card.appendChild(body);

    var wrap = el("div", "msg");
    wrap.appendChild(card);
    messages.appendChild(wrap);

    var started = Date.now();
    var streamOverride = false;
    var activeIdx = 0;

    function applyRowState(row, nextState, warnText) {
      stepState[row.id] = nextState;
      row.li.setAttribute("data-state", nextState);
      if (nextState === "warn") {
        row.tag.textContent = "Warning";
        if (warnText) row.li.title = String(warnText);
      } else {
        row.tag.textContent = nextState === "done" ? "Done" : nextState === "active" ? "In progress" : "Pending";
      }
    }

    function isStepSettled(id) {
      return stepState[id] === "done" || stepState[id] === "warn";
    }

    function updateCounter() {
      doneCount = stepRows.filter(function (r) { return isStepSettled(r.id); }).length;
      stepCounter.textContent = doneCount + " of " + stepRows.length + " steps";
    }

    function tick() {
      var elapsed = Date.now() - started;
      timer.textContent = Math.floor(elapsed / 1000) + "s";

      if (streamOverride) return;

      var ratio = Math.min(elapsed / ESTIMATED_MS, 0.97);
      var acc = 0;
      var index = PIPELINE_STEPS.length - 1;
      for (var i = 0; i < PIPELINE_STEPS.length; i++) {
        acc += PIPELINE_STEPS[i].weight;
        if (ratio < acc) { index = i; break; }
      }

      if (index !== activeIdx) {
        activeIdx = index;
        stepRows.forEach(function (row, idx) {
          if (isStepSettled(row.id)) return;
          applyRowState(row, idx < index ? "done" : idx === index ? "active" : "pending");
        });
        label.textContent = PIPELINE_STEPS[index].label;
        updateCounter();
      }
    }

    tick();
    var interval = setInterval(tick, 250);

    return {
      node: wrap,
      setStatus: function (msg) {
        streamOverride = true;
        label.textContent = msg;
      },
      markNode: function (nodeName, nodeWarnings) {
        streamOverride = true;
        var hasWarn = Array.isArray(nodeWarnings) && nodeWarnings.length > 0;
        var matchedIdx = -1;
        for (var i = 0; i < stepRows.length; i++) {
          if (stepRows[i].id === nodeName) {
            matchedIdx = i;
            applyRowState(stepRows[i], hasWarn ? "warn" : "done", hasWarn ? nodeWarnings[0] : "");
            break;
          }
        }
        var nextActive = null;
        for (var j = 0; j < stepRows.length; j++) {
          if (!isStepSettled(stepRows[j].id)) {
            if (!nextActive) {
              nextActive = stepRows[j];
              applyRowState(stepRows[j], "active");
            }
          }
        }
        if (matchedIdx !== -1 && nextActive) {
          label.textContent = hasWarn
            ? stepRows[matchedIdx].label + " (warning) \u2192 " + nextActive.label
            : nextActive.label;
        }
        updateCounter();
      },
      finish: function () {
        clearInterval(interval);
        stepRows.forEach(function (row) {
          if (stepState[row.id] !== "warn") applyRowState(row, "done");
        });
        updateCounter();
      }
    };
  }

  /* ---------------- sending ---------------- */

  function setBusy(state) {
    busy = state;
    sendBtn.classList.toggle("is-busy", state);
    if (fieldsSendBtn) fieldsSendBtn.classList.toggle("is-busy", state);
    updateEmptyState();
  }

  function send(text) {
    if (busy) return;

    var message;
    if (text != null) {
      message = String(text).trim();
    } else if (inputMode === "fields") {
      if (!validateFields()) return;
      saveInputsToStorage();
      message = composePromptFromFields();
    } else {
      message = String(input.value || "").trim();
      if (!message && $("fTo") && $("fTo").value.trim()) {
        if (!validateFields()) return;
        message = composePromptFromFields();
      }
      if (!message) {
        toast("Describe your trip or switch to Use fields.");
        input.focus();
        return;
      }
    }

    if (!isReady()) {
      toast("Add your API keys to start planning.");
      updateEmptyState();
      return;
    }

    input.value = "";
    autosize();
    setBusy(true);

    var startedAt = Date.now();
    renderUser(message);
    updateEmptyState();
    var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    var userCancelled = false;
    var pipeline = renderPipeline(controller ? function () {
      userCancelled = true;
      controller.abort();
    } : null);
    scrollToEnd(true);

    var wokeTimer = setTimeout(function () {
      pipeline.setStatus("Waking up the server (first load can take ~50s)...");
    }, 4500);

    function readSseStream(response) {
      if (!response.body || !response.body.getReader) {
        return response.json().then(function (d) { return d; });
      }
      var reader = response.body.getReader();
      var decoder = new TextDecoder();
      var buffer = "";
      var finalPayload = null;

      function pump() {
        return reader.read().then(function (res) {
          if (res.done) {
            if (!finalPayload) {
              throw new Error("Stream closed without a final result.");
            }
            return finalPayload;
          }
          buffer += decoder.decode(res.value, { stream: true });
          var lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (var i = 0; i < lines.length; i++) {
            var line = lines[i].trim();
            if (line.indexOf("data:") !== 0) continue;
            var jsonStr = line.slice(5).trim();
            if (!jsonStr) continue;
            var evt = JSON.parse(jsonStr);
            if (evt.type === "node") {
              pipeline.markNode(evt.node, evt.warnings);
            } else if (evt.type === "error") {
              var streamErr = new Error(evt.error || "Request failed");
              if (evt.status === 428) streamErr.__kind = "setup";
              throw streamErr;
            } else if (evt.type === "result") {
              finalPayload = evt;
            }
          }
          return pump();
        });
      }
      return pump();
    }

    var fetchOpts = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: message, thread_id: threadId })
    };
    if (controller) fetchOpts.signal = controller.signal;

    fetch("/api/travel/stream", fetchOpts)
      .catch(function (e) {
        if (userCancelled || (e && e.name === "AbortError")) {
          e.__kind = "cancelled";
        } else {
          e.__kind = "network";
        }
        throw e;
      })
      .then(function (response) {
        clearTimeout(wokeTimer);
        var contentType = response.headers.get("content-type") || "";
        if (!response.ok || contentType.indexOf("text/event-stream") === -1) {
          return response.json()
            .catch(function () { throw new Error("Server returned HTTP " + response.status); })
            .then(function (data) {
              if (!response.ok || data.success === false) {
                var err = new Error(data.error || ("Request failed with HTTP " + response.status));
                if (response.status === 428) err.__kind = "setup";
                throw err;
              }
              return data;
            });
        }
        return readSseStream(response);
      })
      .then(function (data) {
        pipeline.finish();
        pipeline.node.remove();

        data.__query = message;
        data.__elapsedSec = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
        threadId = data.thread_id || threadId;

        // A rendering bug here must not be reported as an agent failure.
        try {
          renderResult(data);
        } catch (e) {
          console.error("renderResult failed", e, data);
          renderError(e.message || String(e), "render", message);
        }

        scrollToEnd(true);
      })
      .catch(function (err) {
        clearTimeout(wokeTimer);
        pipeline.finish();
        if (pipeline.node.parentNode) pipeline.node.remove();
        var kind = (userCancelled || (err && err.name === "AbortError")) ? "cancelled" : (err.__kind || "server");
        var detailMsg = kind === "cancelled" ? "" : (err.message || String(err));
        renderError(detailMsg, kind, message);
        scrollToEnd(true);
        if (kind !== "cancelled") refreshConfig();
      })
      .then(function () {
        setBusy(false);
        if (!composer.hidden && isReady()) input.focus();
      });
  }

  /* ---------------- trips ---------------- */

  function startNewTrip() {
    if (busy) { toast("Wait for the current plan to finish."); return; }
    threadId = null;
    messages.innerHTML = "";
    setInputMode("fields");
    updateEmptyState();
    conversation.scrollTop = 0;
    window.scrollTo(0, 0);
    if (isReady() && $("fTo") && window.innerWidth > 900) $("fTo").focus({ preventScroll: true });
  }

  $("newTripBtn").addEventListener("click", startNewTrip);

  /* ---------------- composer ---------------- */

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 200) + "px";
  }

  input.addEventListener("input", autosize);

  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });

  composer.addEventListener("submit", function (e) {
    e.preventDefault();
    send();
  });

  document.querySelectorAll(".suggestion").forEach(function (btn) {
    btn.addEventListener("click", function () {
      if ($("fFrom")) $("fFrom").value = btn.getAttribute("data-from") || "";
      if ($("fTo")) $("fTo").value = btn.getAttribute("data-to") || "";
      if ($("fDays")) $("fDays").value = btn.getAttribute("data-days") || "";
      if ($("fPeople")) $("fPeople").value = btn.getAttribute("data-people") || "";
      if ($("fCurrency")) $("fCurrency").value = btn.getAttribute("data-currency") || "USD";
      if ($("fBudget")) $("fBudget").value = btn.getAttribute("data-budget") || "";

      var want = (btn.getAttribute("data-interests") || "").split(",").filter(Boolean);
      document.querySelectorAll("#interestChips .chip").forEach(function (c) {
        c.classList.toggle("on", want.indexOf(c.getAttribute("data-value")) !== -1);
      });

      clearFieldError();
      saveInputsToStorage();
      var promptText = btn.getAttribute("data-prompt") || composePromptFromFields();
      input.value = promptText;
      autosize();
      setInputMode("fields");
      toast("Example filled — review the fields or click Plan my trip.");
      if (fieldsSendBtn && window.innerWidth > 900) fieldsSendBtn.focus();
    });
  });

  /* ---------------- mode toggle, validation & trip builder ---------------- */

  var fieldsError = $("fieldsError");

  function todayIsoDate() {
    var now = new Date();
    var y = now.getFullYear();
    var m = String(now.getMonth() + 1).padStart(2, "0");
    var d = String(now.getDate()).padStart(2, "0");
    return y + "-" + m + "-" + d;
  }

  function clearFieldError() {
    if (fieldsError) {
      fieldsError.textContent = "";
      fieldsError.hidden = true;
    }
    builder.querySelectorAll(".is-invalid").forEach(function (elNode) {
      elNode.classList.remove("is-invalid");
      elNode.removeAttribute("aria-invalid");
    });
  }

  function showFieldError(elNode, msg) {
    clearFieldError();
    if (elNode) {
      elNode.classList.add("is-invalid");
      elNode.setAttribute("aria-invalid", "true");
      elNode.focus();
    }
    if (fieldsError) {
      fieldsError.textContent = msg;
      fieldsError.hidden = false;
    }
  }

  function validateFields() {
    clearFieldError();
    var toEl = $("fTo");
    var toVal = toEl ? toEl.value.trim() : "";
    if (!toVal) {
      showFieldError(toEl, "Enter a destination in the To field before planning.");
      return false;
    }

    var dateEl = $("fDate");
    if (dateEl && dateEl.value && dateEl.value < todayIsoDate()) {
      showFieldError(dateEl, "Choose today or a future departure date.");
      return false;
    }

    var daysEl = $("fDays");
    if (daysEl && daysEl.value.trim()) {
      var dNum = Number(daysEl.value.trim());
      if (!isFinite(dNum) || dNum < 1 || dNum > 60) {
        showFieldError(daysEl, "Days must be between 1 and 60.");
        return false;
      }
    }

    var pplEl = $("fPeople");
    if (pplEl && pplEl.value.trim()) {
      var pNum = Number(pplEl.value.trim());
      if (!isFinite(pNum) || pNum < 1 || pNum > 20) {
        showFieldError(pplEl, "People must be between 1 and 20.");
        return false;
      }
    }
    return true;
  }

  function saveInputsToStorage() {
    try {
      var interests = [];
      document.querySelectorAll("#interestChips .chip.on").forEach(function (c) {
        interests.push(c.getAttribute("data-value"));
      });
      localStorage.setItem(INPUTS_KEY, JSON.stringify({
        from: $("fFrom") ? $("fFrom").value : "",
        to: $("fTo") ? $("fTo").value : "",
        date: $("fDate") ? $("fDate").value : "",
        days: $("fDays") ? $("fDays").value : "",
        people: $("fPeople") ? $("fPeople").value : "",
        currency: $("fCurrency") ? $("fCurrency").value : "USD",
        budget: $("fBudget") ? $("fBudget").value : "",
        interests: interests
      }));
    } catch (e) {}
  }

  function loadInputsFromStorage() {
    if ($("fDate")) $("fDate").min = todayIsoDate();
    try {
      var raw = localStorage.getItem(INPUTS_KEY);
      if (!raw) return;
      var saved = JSON.parse(raw);
      if (!saved || typeof saved !== "object") return;
      if ($("fFrom") && saved.from) $("fFrom").value = saved.from;
      if ($("fTo") && saved.to) $("fTo").value = saved.to;
      if ($("fDate") && saved.date && saved.date >= todayIsoDate()) $("fDate").value = saved.date;
      if ($("fDays") && saved.days) $("fDays").value = saved.days;
      if ($("fPeople") && saved.people) $("fPeople").value = saved.people;
      if ($("fCurrency") && saved.currency) $("fCurrency").value = saved.currency;
      if ($("fBudget") && saved.budget) $("fBudget").value = saved.budget;
      if (Array.isArray(saved.interests)) {
        document.querySelectorAll("#interestChips .chip").forEach(function (c) {
          c.classList.toggle("on", saved.interests.indexOf(c.getAttribute("data-value")) !== -1);
        });
      }
    } catch (e) {}
  }

  function composePromptFromFields() {
    var from     = $("fFrom").value.trim();
    var to       = $("fTo").value.trim();
    var date     = $("fDate").value;
    var days     = $("fDays").value.trim();
    var people   = $("fPeople").value.trim();
    var currency = $("fCurrency") ? $("fCurrency").value : "USD";
    var budget   = $("fBudget").value.trim();

    var interests = [];
    document.querySelectorAll("#interestChips .chip.on").forEach(function (c) {
      interests.push(c.getAttribute("data-value"));
    });

    if (!to) return "";

    var parts = ["Plan a"];
    if (days) parts.push(days + " day");
    parts.push("trip to " + to);
    if (from) parts.push("from " + from);

    if (date) {
      var d = new Date(date + "T00:00:00");
      if (!isNaN(d)) {
        parts.push("departing " + d.toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" }));
      }
    }

    if (people) parts.push("for " + people + (people === "1" ? " traveller" : " travellers"));
    if (budget) {
      var hasCurrency = /[A-Z]{3}|\$|€|£|₹|¥/.test(budget);
      parts.push("with a budget of " + (hasCurrency ? budget : (currency + " " + budget)));
    }
    if (interests.length) parts.push("focused on " + interests.join(", "));

    return parts.join(" ") + ". Find flights, hotels, the weather outlook and a day-by-day itinerary.";
  }

  if (modeFieldsBtn) {
    modeFieldsBtn.addEventListener("click", function () {
      setInputMode("fields");
      if ($("fTo") && window.innerWidth > 900) $("fTo").focus({ preventScroll: true });
    });
  }

  if (modeDescribeBtn) {
    modeDescribeBtn.addEventListener("click", function () {
      setInputMode("describe");
      if (isReady()) input.focus();
    });
  }

  if (fieldsSendBtn) {
    fieldsSendBtn.addEventListener("click", function () {
      send();
    });
  }

  builder.querySelectorAll("input, select").forEach(function (fieldEl) {
    fieldEl.addEventListener("input", function () {
      clearFieldError();
      saveInputsToStorage();
    });
    fieldEl.addEventListener("change", saveInputsToStorage);
    fieldEl.addEventListener("keydown", function (e) {
      if (e.key === "Enter") {
        e.preventDefault();
        send();
      }
    });
  });

  document.querySelectorAll("#interestChips .chip").forEach(function (chip) {
    chip.addEventListener("click", function () {
      chip.classList.toggle("on");
      saveInputsToStorage();
    });
  });

  $("builderClear").addEventListener("click", function () {
    ["fFrom", "fTo", "fDate", "fDays", "fPeople", "fBudget"].forEach(function (id) { $(id).value = ""; });
    if ($("fCurrency")) $("fCurrency").value = "USD";
    document.querySelectorAll("#interestChips .chip").forEach(function (c) { c.classList.remove("on"); });
    clearFieldError();
    try { localStorage.removeItem(INPUTS_KEY); } catch (e) {}
  });

  /* ---------------- boot ---------------- */

  initTheme();
  loadInputsFromStorage();
  setInputMode("fields");
  updateEmptyState();
  refreshConfig();
  setInterval(refreshConfig, 60000);
  autosize();
})();
