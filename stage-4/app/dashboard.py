"""Self-hosted operations dashboard HTML/CSS/JS for Exposure Stage 4."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Exposure Operations Dashboard</title>
  <style>
    :root {
      --bg: #f4f6f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --border: #dce3ec;
      --text: #0f172a;
      --muted: #475569;
      --primary: #1d4ed8;
      --primary-hover: #1e40af;
      --danger-bg: #fef2f2;
      --danger-border: #fecaca;
      --danger-text: #991b1b;
      --warn-bg: #fffbeb;
      --warn-border: #fde68a;
      --warn-text: #92400e;
      --open-bg: #eff6ff;
      --open-border: #bfdbfe;
      --open-text: #1e40af;
      --ok-bg: #ecfdf5;
      --ok-text: #065f46;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .shell {
      max-width: 1120px;
      margin: 0 auto;
      padding: 20px 16px 40px;
    }
    .header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }
    .title-wrap h1 {
      margin: 0;
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .title-wrap p {
      margin: 2px 0 0;
      font-size: 0.875rem;
      color: var(--muted);
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
    }
    .status-pill.live {
      background: var(--ok-bg);
      border-color: #a7f3d0;
      color: var(--ok-text);
    }
    .status-pill.error {
      background: var(--danger-bg);
      border-color: var(--danger-border);
      color: var(--danger-text);
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      box-shadow: var(--shadow);
      padding: 16px;
      margin-bottom: 16px;
    }
    .controls {
      display: grid;
      grid-template-columns: minmax(180px, 1.4fr) auto minmax(130px, 160px) minmax(90px, 110px) minmax(90px, 110px) auto;
      gap: 10px;
      align-items: end;
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .field label {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--muted);
    }
    input[type="text"], select {
      width: 100%;
      height: 38px;
      padding: 0 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 0.9rem;
      color: var(--text);
      background: var(--surface);
    }
    input[type="text"]:focus, select:focus {
      outline: 2px solid #93c5fd;
      border-color: var(--primary);
    }
    button {
      height: 38px;
      padding: 0 16px;
      border-radius: 7px;
      border: 1px solid var(--border);
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      background: var(--surface);
      color: var(--text);
    }
    button.primary {
      background: var(--primary);
      border-color: var(--primary);
      color: #ffffff;
    }
    button.primary:hover {
      background: var(--primary-hover);
    }
    button:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }
    .banner {
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 16px;
      font-size: 0.9rem;
      font-weight: 500;
    }
    .banner.error {
      background: var(--danger-bg);
      border: 1px solid var(--danger-border);
      color: var(--danger-text);
    }
    .banner.info {
      background: var(--surface);
      border: 1px dashed var(--border);
      color: var(--muted);
      text-align: center;
      padding: 24px 16px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      box-shadow: var(--shadow);
      padding: 14px 16px;
    }
    .kpi-label {
      font-size: 0.76rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .kpi-value {
      font-size: 1.5rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--text);
    }
    .panel-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 12px;
    }
    .panel-head h2 {
      margin: 0;
      font-size: 1.05rem;
      font-weight: 700;
    }
    .panel-meta {
      font-size: 0.82rem;
      color: var(--muted);
    }
    .exp-header {
      display: grid;
      grid-template-columns: minmax(130px, 1.2fr) minmax(120px, 1.1fr) minmax(90px, 0.85fr) minmax(90px, 0.9fr) 68px 88px 96px;
      gap: 10px;
      padding: 8px 12px;
      border-bottom: 1px solid var(--border);
      background: var(--surface-alt);
      border-radius: 7px 7px 0 0;
      font-size: 0.76rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }
    .exp-list {
      display: flex;
      flex-direction: column;
    }
    .exp-row {
      display: grid;
      grid-template-columns: minmax(130px, 1.2fr) minmax(120px, 1.1fr) minmax(90px, 0.85fr) minmax(90px, 0.9fr) 68px 88px 96px;
      gap: 10px;
      align-items: center;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      font-size: 0.88rem;
    }
    .exp-row:last-child {
      border-bottom: none;
    }
    .mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.84rem;
      word-break: break-word;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      border: 1px solid transparent;
      width: fit-content;
    }
    .badge-exploited {
      background: var(--danger-bg);
      border-color: var(--danger-border);
      color: var(--danger-text);
    }
    .badge-overdue {
      background: var(--warn-bg);
      border-color: var(--warn-border);
      color: var(--warn-text);
    }
      .badge-open {
      background: var(--open-bg);
      border-color: var(--open-border);
      color: var(--open-text);
    }
    .badge-accepted {
      background: var(--ok-bg);
      border-color: #a7f3d0;
      color: var(--ok-text);
    }
    .muted-cell {
      color: var(--muted);
    }
    @media (max-width: 860px) {
      .controls {
        grid-template-columns: 1fr 1fr;
      }
      .controls .field:first-child {
        grid-column: 1 / -1;
      }
      .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      .kpi-grid .kpi-card:last-child {
        grid-column: 1 / -1;
      }
    }
    @media (max-width: 640px) {
      .controls {
        grid-template-columns: 1fr;
      }
      .exp-header {
        display: none;
      }
      .exp-row {
        grid-template-columns: 1fr 1fr;
        gap: 8px;
        padding: 12px;
        border: 1px solid var(--border);
        border-radius: 8px;
        margin-bottom: 8px;
        background: var(--surface-alt);
      }
      .exp-row:last-child {
        border-bottom: 1px solid var(--border);
      }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="header">
      <div class="title-wrap">
        <h1>Exposure Fleet Operations</h1>
        <p>Live and bitemporal fleet risk summary, dependency reachability, accepted risk, and open exposures.</p>
      </div>
      <div id="conn-pill" class="status-pill">Locked</div>
    </header>

    <section class="card">
      <div class="controls">
        <div class="field">
          <label for="token-input">Ops Bearer Token</label>
          <input id="token-input" data-testid="dashboard-token" type="text" autocomplete="off" placeholder="Enter ops token" />
        </div>
        <button id="open-btn" class="primary" data-testid="dashboard-open" type="button">Open Fleet</button>
        <div class="field">
          <label for="ecosystem-select">Ecosystem Filter</label>
          <select id="ecosystem-select" data-testid="exposures-ecosystem">
            <option value="">All ecosystems</option>
            <option value="plain">plain</option>
            <option value="wren">wren</option>
            <option value="heron">heron</option>
            <option value="crane">crane</option>
          </select>
        </div>
        <div class="field">
          <label for="as-of-input">As Of Day</label>
          <input id="as-of-input" data-testid="dashboard-as-of" type="text" autocomplete="off" placeholder="Live" />
        </div>
        <div class="field">
          <label for="known-input">Known Day</label>
          <input id="known-input" data-testid="dashboard-known" type="text" autocomplete="off" placeholder="Now" />
        </div>
        <button id="refresh-btn" data-testid="dashboard-refresh" type="button">Refresh</button>
      </div>
    </section>

    <div id="error-banner" class="banner error" data-testid="dashboard-error" role="alert" hidden></div>
    <div id="loading-banner" class="banner info" hidden>Loading fleet state...</div>
    <div id="locked-prompt" class="banner info">Enter the operations bearer token and select Open Fleet to load summary metrics and exposures.</div>

    <section id="fleet-section" hidden>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Current Day</div>
          <div class="kpi-value" data-testid="summary-day">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Open Exposures</div>
          <div class="kpi-value" data-testid="summary-open-exposures">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Overdue</div>
          <div class="kpi-value" data-testid="summary-overdue">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Exploited Open</div>
          <div class="kpi-value" data-testid="summary-exploited-open">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Total Risk</div>
          <div class="kpi-value" data-testid="summary-risk">0</div>
        </div>
      </div>

      <section class="card">
        <div class="panel-head">
          <h2>Open Exposures</h2>
          <span id="exposures-meta" class="panel-meta"></span>
        </div>
        <div id="exposures-header" class="exp-header">
          <div>Exposure</div>
          <div>Package</div>
          <div>Version</div>
          <div>Via</div>
          <div>Fix By</div>
          <div>Accepted</div>
          <div>State</div>
        </div>
        <div id="exposures-list" class="exp-list" data-testid="exposures"></div>
        <div id="empty-state" class="banner info" hidden>No open exposures match the selected ecosystem filter.</div>
      </section>
    </section>
  </main>

  <script>
    (function () {
      var tokenInput = document.querySelector('[data-testid="dashboard-token"]');
      var openBtn = document.querySelector('[data-testid="dashboard-open"]');
      var refreshBtn = document.querySelector('[data-testid="dashboard-refresh"]');
      var ecoSelect = document.querySelector('[data-testid="exposures-ecosystem"]');
      var asOfInput = document.querySelector('[data-testid="dashboard-as-of"]');
      var knownInput = document.querySelector('[data-testid="dashboard-known"]');
      var errorBanner = document.querySelector('[data-testid="dashboard-error"]');
      var loadingBanner = document.getElementById("loading-banner");
      var lockedPrompt = document.getElementById("locked-prompt");
      var fleetSection = document.getElementById("fleet-section");
      var exposuresList = document.querySelector('[data-testid="exposures"]');
      var exposuresHeader = document.getElementById("exposures-header");
      var emptyState = document.getElementById("empty-state");
      var exposuresMeta = document.getElementById("exposures-meta");
      var connPill = document.getElementById("conn-pill");

      var summaryEls = {
        day: document.querySelector('[data-testid="summary-day"]'),
        open_exposures: document.querySelector('[data-testid="summary-open-exposures"]'),
        overdue: document.querySelector('[data-testid="summary-overdue"]'),
        exploited_open: document.querySelector('[data-testid="summary-exploited-open"]'),
        risk: document.querySelector('[data-testid="summary-risk"]')
      };

      var activeToken = null;
      var requestSeq = 0;

      function setStatus(mode, text) {
        connPill.className = "status-pill" + (mode ? " " + mode : "");
        connPill.textContent = text;
      }

      function clearFleet() {
        fleetSection.hidden = true;
        exposuresList.innerHTML = "";
        emptyState.hidden = true;
        exposuresHeader.hidden = true;
        exposuresMeta.textContent = "";
      }

      function showError(message) {
        activeToken = null;
        clearFleet();
        loadingBanner.hidden = true;
        lockedPrompt.hidden = true;
        errorBanner.textContent = message;
        errorBanner.hidden = false;
        setStatus("error", "Auth Failed");
      }

      function renderSummary(summary) {
        summaryEls.day.textContent = String(summary.day);
        summaryEls.open_exposures.textContent = String(summary.open_exposures);
        summaryEls.overdue.textContent = String(summary.overdue);
        summaryEls.exploited_open.textContent = String(summary.exploited_open);
        summaryEls.risk.textContent = String(summary.risk);
      }

      function renderExposures(payload) {
        var rows = Array.isArray(payload.exposures) ? payload.exposures.slice(0, 50) : [];
        exposuresList.innerHTML = "";

        if (rows.length === 0) {
          exposuresHeader.hidden = true;
          emptyState.hidden = false;
          exposuresMeta.textContent = "0 open exposures";
          return;
        }

        exposuresHeader.hidden = false;
        emptyState.hidden = true;
        exposuresMeta.textContent = payload.has_more
          ? "Showing first " + rows.length + " (more available)"
          : "Showing " + rows.length + " exposure" + (rows.length === 1 ? "" : "s");

        for (var i = 0; i < rows.length; i++) {
          var exp = rows[i];
          var key = exp.deployment_id + "/" + exp.advisory_id;
          var stateText = exp.exploited ? "exploited" : (exp.overdue ? "overdue" : "open");

          var rowEl = document.createElement("div");
          rowEl.className = "exp-row";
          rowEl.setAttribute("data-testid", "exposure-" + key);

          var idEl = document.createElement("div");
          idEl.className = "mono";
          idEl.textContent = key;

          var pkgEl = document.createElement("div");
          pkgEl.className = "mono";
          pkgEl.setAttribute("data-testid", "exposure-" + key + "-package");
          pkgEl.textContent = exp.ecosystem + " " + exp.package;

          var verEl = document.createElement("div");
          verEl.className = "mono";
          verEl.setAttribute("data-testid", "exposure-" + key + "-version");
          verEl.textContent = exp.version;

          var viaEl = document.createElement("div");
          viaEl.className = "mono";
          viaEl.setAttribute("data-testid", "exposure-" + key + "-via");
          viaEl.textContent = Array.isArray(exp.via) && exp.via.length > 0 ? exp.via.join(", ") : "—";

          var dueEl = document.createElement("div");
          dueEl.className = "mono";
          dueEl.setAttribute("data-testid", "exposure-" + key + "-due");
          dueEl.textContent = String(exp.fix_by);

          var accEl = document.createElement("div");
          accEl.setAttribute("data-testid", "exposure-" + key + "-accepted");
          if (exp.accepted_until !== null && exp.accepted_until !== undefined) {
            var accBadge = document.createElement("span");
            accBadge.className = "badge badge-accepted";
            accBadge.textContent = "d" + String(exp.accepted_until);
            accEl.appendChild(accBadge);
          } else {
            accEl.className = "mono muted-cell";
            accEl.textContent = "—";
          }

          var stateEl = document.createElement("span");
          stateEl.className = "badge badge-" + stateText;
          stateEl.setAttribute("data-testid", "exposure-" + key + "-state");
          stateEl.textContent = stateText;

          rowEl.appendChild(idEl);
          rowEl.appendChild(pkgEl);
          rowEl.appendChild(verEl);
          rowEl.appendChild(viaEl);
          rowEl.appendChild(dueEl);
          rowEl.appendChild(accEl);
          rowEl.appendChild(stateEl);
          exposuresList.appendChild(rowEl);
        }
      }

      async function fetchJson(url, token) {
        var resp = await fetch(url, {
          method: "GET",
          headers: { Authorization: "Bearer " + token }
        });
        var data = null;
        try {
          data = await resp.json();
        } catch (_err) {
          data = null;
        }
        return { ok: resp.ok, status: resp.status, data: data };
      }

      function buildSummaryUrl() {
        var asOf = asOfInput.value.trim();
        var known = knownInput.value.trim();
        var params = new URLSearchParams();
        if (asOf) {
          params.set("as_of", asOf);
        }
        if (known) {
          params.set("known", known);
        }
        var qs = params.toString();
        return qs ? ("/summary?" + qs) : "/summary";
      }

      function buildExposuresUrl() {
        var params = new URLSearchParams({ limit: "50" });
        var eco = ecoSelect.value;
        if (eco) {
          params.set("ecosystem", eco);
        }
        var asOf = asOfInput.value.trim();
        if (asOf) {
          params.set("as_of", asOf);
        }
        var known = knownInput.value.trim();
        if (known) {
          params.set("known", known);
        }
        return "/exposures?" + params.toString();
      }

      async function loadFleet(token, hideBeforeLoad) {
        var seq = ++requestSeq;
        if (!token) {
          showError("Operations token is required.");
          return;
        }
        errorBanner.hidden = true;
        lockedPrompt.hidden = true;
        if (hideBeforeLoad) {
          clearFleet();
          loadingBanner.hidden = false;
        }
        setStatus("", "Loading...");

        try {
          var summaryRes = await fetchJson(buildSummaryUrl(), token);
          if (seq !== requestSeq) {
            return;
          }
          if (!summaryRes.ok || !summaryRes.data) {
            var msg = (summaryRes.data && summaryRes.data.error && summaryRes.data.error.message)
              ? summaryRes.data.error.message
              : "Invalid or unauthorized operations token (HTTP " + summaryRes.status + ").";
            showError(msg);
            return;
          }

          var expRes = await fetchJson(buildExposuresUrl(), token);
          if (seq !== requestSeq) {
            return;
          }
          if (!expRes.ok || !expRes.data) {
            var emsg = (expRes.data && expRes.data.error && expRes.data.error.message)
              ? expRes.data.error.message
              : "Failed to load exposures (HTTP " + expRes.status + ").";
            showError(emsg);
            return;
          }

          activeToken = token;
          loadingBanner.hidden = true;
          errorBanner.hidden = true;
          renderSummary(summaryRes.data);
          renderExposures(expRes.data);
          fleetSection.hidden = false;
          var asOfVal = asOfInput.value.trim();
          var knownVal = knownInput.value.trim();
          var statusText = asOfVal
            ? ("As of d" + asOfVal + (knownVal ? (" (known d" + knownVal + ")") : ""))
            : "Live";
          setStatus("live", statusText);
        } catch (_netErr) {
          if (seq !== requestSeq) {
            return;
          }
          showError("Unable to reach the Exposure service.");
        }
      }

      async function reloadExposuresOnly() {
        if (!activeToken) {
          return;
        }
        var seq = ++requestSeq;
        try {
          var expRes = await fetchJson(buildExposuresUrl(), activeToken);
          if (seq !== requestSeq) {
            return;
          }
          if (!expRes.ok || !expRes.data) {
            var emsg = (expRes.data && expRes.data.error && expRes.data.error.message)
              ? expRes.data.error.message
              : "Failed to load exposures (HTTP " + expRes.status + ").";
            showError(emsg);
            return;
          }
          renderExposures(expRes.data);
        } catch (_netErr) {
          if (seq !== requestSeq) {
            return;
          }
          showError("Unable to reach the Exposure service.");
        }
      }

      openBtn.addEventListener("click", function () {
        loadFleet(tokenInput.value, true);
      });

      tokenInput.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          ev.preventDefault();
          loadFleet(tokenInput.value, true);
        }
      });

      asOfInput.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          ev.preventDefault();
          var token = activeToken !== null ? activeToken : tokenInput.value;
          loadFleet(token, activeToken === null);
        }
      });

      knownInput.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          ev.preventDefault();
          var token = activeToken !== null ? activeToken : tokenInput.value;
          loadFleet(token, activeToken === null);
        }
      });

      refreshBtn.addEventListener("click", function () {
        var token = activeToken !== null ? activeToken : tokenInput.value;
        loadFleet(token, activeToken === null);
      });

      ecoSelect.addEventListener("change", function () {
        if (activeToken !== null) {
          reloadExposuresOnly();
        }
      });
    })();
  </script>
</body>
</html>
"""
