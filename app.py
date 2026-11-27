import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rag_evaluator

HOST = "127.0.0.1"
PORT = 8000

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Offline RAG Evaluator Dashboard</title>
  <style>
    :root {
      --bg: #0b0f19;
      --panel: #111827;
      --panel-alt: #161f33;
      --border: #243047;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --good: #34d399;
      --warn: #fbbf24;
      --bad: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 1120px;
      margin: 0 auto;
      padding: 28px 20px 48px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 24px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }
    h1 {
      margin: 0;
      font-size: 1.65rem;
      letter-spacing: -0.02em;
    }
    .subtitle {
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 0.92rem;
    }
    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .badge.good {
      background: rgba(52, 211, 153, 0.14);
      color: var(--good);
      border-color: rgba(52, 211, 153, 0.3);
    }
    .badge.warn {
      background: rgba(251, 191, 36, 0.14);
      color: var(--warn);
      border-color: rgba(251, 191, 36, 0.3);
    }
    .badge.bad {
      background: rgba(248, 113, 113, 0.14);
      color: var(--bad);
      border-color: rgba(248, 113, 113, 0.3);
    }
    button {
      background: var(--accent);
      color: #06121e;
      border: none;
      border-radius: 8px;
      padding: 10px 16px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    button:hover { background: var(--accent-hover); }
    button.secondary {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
    }
    button.secondary:hover { background: #1e293b; }
    .grid-kpi {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .kpi-label {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .kpi-value {
      margin-top: 6px;
      font-size: 1.4rem;
      font-weight: 700;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      margin-bottom: 24px;
    }
    .panel h2 {
      margin: 0 0 14px;
      font-size: 1.15rem;
    }
    .form-grid {
      display: grid;
      grid-template-columns: 2fr 1fr 1.5fr auto;
      gap: 12px;
      align-items: end;
    }
    @media (max-width: 820px) {
      .form-grid { grid-template-columns: 1fr; }
    }
    label {
      display: block;
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 6px;
    }
    input {
      width: 100%;
      padding: 10px 12px;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.92rem;
    }
    input:focus {
      outline: none;
      border-color: var(--accent);
    }
    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .presets button {
      padding: 6px 10px;
      font-size: 0.8rem;
    }
    .query-result {
      margin-top: 18px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      display: none;
    }
    .answer-box {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      margin: 10px 0 14px;
    }
    .doc-list {
      display: grid;
      gap: 8px;
      margin-bottom: 14px;
    }
    .doc-item {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 0.88rem;
    }
    .doc-id {
      color: var(--accent);
      font-weight: 600;
      margin-right: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }
    th, td {
      text-align: left;
      padding: 10px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .table-wrap { overflow-x: auto; }
    .error-msg {
      color: var(--bad);
      margin-top: 10px;
      font-size: 0.88rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Offline RAG Evaluator <span class="badge">100% Stdlib</span></h1>
        <p class="subtitle">Local TF-IDF retrieval, extractive QA, refusal detection, and deterministic scoring.</p>
      </div>
      <button id="run-suite-btn" type="button">Run Sample Suite</button>
    </header>

    <section class="grid-kpi" id="summary-kpis">
      <div class="kpi"><div class="kpi-label">Hit Rate at K</div><div class="kpi-value" id="kpi-hit">-</div></div>
      <div class="kpi"><div class="kpi-label">MRR</div><div class="kpi-value" id="kpi-mrr">-</div></div>
      <div class="kpi"><div class="kpi-label">Groundedness</div><div class="kpi-value" id="kpi-ground">-</div></div>
      <div class="kpi"><div class="kpi-label">Correctness</div><div class="kpi-value" id="kpi-correct">-</div></div>
      <div class="kpi"><div class="kpi-label">Refusal Rate</div><div class="kpi-value" id="kpi-refusal">-</div></div>
      <div class="kpi"><div class="kpi-label">Average Cost</div><div class="kpi-value" id="kpi-cost">-</div></div>
      <div class="kpi"><div class="kpi-label">Average Delay</div><div class="kpi-value" id="kpi-delay">-</div></div>
    </section>

    <section class="panel">
      <h2>Interactive Query Tester</h2>
      <form id="query-form" class="form-grid">
        <div>
          <label for="q-input">Question</label>
          <input id="q-input" type="text" placeholder="Ask about mitochondria, photosynthesis, Python lists, or binary search..." required />
        </div>
        <div>
          <label for="rel-input">Relevant Doc IDs (comma-separated)</label>
          <input id="rel-input" type="text" placeholder="e.g. doc1" />
        </div>
        <div>
          <label for="ref-input">Reference Answer (optional)</label>
          <input id="ref-input" type="text" placeholder="Optional ground-truth answer" />
        </div>
        <button type="submit">Evaluate Query</button>
      </form>
      <div class="presets">
        <button type="button" class="secondary" onclick="fillPreset('What do mitochondria produce during cellular respiration?', 'doc1', 'Mitochondria produce ATP energy through cellular respiration.')">Preset: Mitochondria</button>
        <button type="button" class="secondary" onclick="fillPreset('Where does photosynthesis occur?', 'doc2', 'Photosynthesis occurs in chloroplasts.')">Preset: Photosynthesis</button>
        <button type="button" class="secondary" onclick="fillPreset('Who won the 2026 FIFA World Cup?', 'doc99', '')">Preset: Unanswerable</button>
      </div>
      <div id="query-error" class="error-msg"></div>
      <div id="query-result" class="query-result"></div>
    </section>

    <section class="panel">
      <h2>Sample Evaluation Suite Results</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Question</th>
              <th>Hit@K</th>
              <th>MRR</th>
              <th>Grounded</th>
              <th>Correct</th>
              <th>Refusal</th>
              <th>Cost</th>
              <th>Delay (s)</th>
              <th>Judge Reason</th>
            </tr>
          </thead>
          <tbody id="suite-body">
            <tr><td colspan="9">Loading evaluation suite...</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    function escapeHtml(val) {
      return String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function fmtNum(val, digits = 4) {
      if (val === null || val === undefined) return "N/A";
      if (typeof val === "number") return val.toFixed(digits);
      return escapeHtml(val);
    }

    function fillPreset(question, relevantIds, referenceAnswer) {
      document.getElementById("q-input").value = question;
      document.getElementById("rel-input").value = relevantIds;
      document.getElementById("ref-input").value = referenceAnswer;
    }

    async function loadSuite() {
      const res = await fetch("/api/evaluate");
      const data = await res.json();
      const s = data.summary || {};

      document.getElementById("kpi-hit").textContent = fmtNum(s["Hit Rate at K"]);
      document.getElementById("kpi-mrr").textContent = fmtNum(s["MRR"]);
      document.getElementById("kpi-ground").textContent = fmtNum(s["Groundedness"]);
      document.getElementById("kpi-correct").textContent = fmtNum(s["Correctness"]);
      document.getElementById("kpi-refusal").textContent = fmtNum(s["Refusal Rate"]);
      document.getElementById("kpi-cost").textContent = fmtNum(s["Average Cost"], 1);
      document.getElementById("kpi-delay").textContent =
        s["Average Delay (seconds)"] != null ? `${s["Average Delay (seconds)"].toFixed(6)}s` : "N/A";

      const tbody = document.getElementById("suite-body");
      tbody.innerHTML = (data.results || []).map((row) => `
        <tr>
          <td>${escapeHtml(row.question)}</td>
          <td>${escapeHtml(row.hit_rate_at_k)}</td>
          <td>${fmtNum(row.mrr)}</td>
          <td>${fmtNum(row.groundedness)}</td>
          <td>${fmtNum(row.correctness)}</td>
          <td><span class="badge ${row.refusal ? "warn" : "good"}">${row.refusal ? "Yes (1)" : "No (0)"}</span></td>
          <td>${fmtNum(row.cost, 1)}</td>
          <td>${fmtNum(row.delay_seconds, 6)}</td>
          <td>${escapeHtml(row.judge_reason)}</td>
        </tr>
      `).join("");
    }

    document.getElementById("run-suite-btn").addEventListener("click", loadSuite);

    document.getElementById("query-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = document.getElementById("query-error");
      const resEl = document.getElementById("query-result");
      errEl.textContent = "";

      const question = document.getElementById("q-input").value.trim();
      const relevantRaw = document.getElementById("rel-input").value.trim();
      const referenceRaw = document.getElementById("ref-input").value.trim();
      const relevant_doc_ids = relevantRaw
        ? relevantRaw.split(",").map((s) => s.trim()).filter(Boolean)
        : [];
      const reference_answer = referenceRaw || null;

      try {
        const resp = await fetch("/api/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, relevant_doc_ids, reference_answer }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          errEl.textContent = data.error || "Query evaluation failed.";
          resEl.style.display = "none";
          return;
        }

        const docsHtml = (data.retrieved_docs || []).map((d) => `
          <div class="doc-item"><span class="doc-id">${escapeHtml(d.id)}</span>${escapeHtml(d.text)}</div>
        `).join("");

        resEl.innerHTML = `
          <div>
            <strong>Generated Answer</strong>
            <span class="badge ${data.refusal ? "warn" : "good"}" style="margin-left:8px;">
              ${data.refusal ? "Refusal Detected" : "Answered"}
            </span>
          </div>
          <div class="answer-box">${escapeHtml(data.answer)}</div>
          <div style="margin-bottom:8px;"><strong>Retrieved Documents</strong></div>
          <div class="doc-list">${docsHtml}</div>
          <div class="grid-kpi" style="margin-bottom:8px;">
            <div class="kpi"><div class="kpi-label">Hit Rate</div><div class="kpi-value">${escapeHtml(data.hit_rate_at_k)}</div></div>
            <div class="kpi"><div class="kpi-label">MRR</div><div class="kpi-value">${fmtNum(data.mrr)}</div></div>
            <div class="kpi"><div class="kpi-label">Groundedness</div><div class="kpi-value">${fmtNum(data.groundedness)}</div></div>
            <div class="kpi"><div class="kpi-label">Correctness</div><div class="kpi-value">${fmtNum(data.correctness)}</div></div>
            <div class="kpi"><div class="kpi-label">Refusal</div><div class="kpi-value">${escapeHtml(data.refusal)}</div></div>
            <div class="kpi"><div class="kpi-label">Cost</div><div class="kpi-value">${fmtNum(data.cost, 1)}</div></div>
            <div class="kpi"><div class="kpi-label">Delay (s)</div><div class="kpi-value">${fmtNum(data.delay_seconds, 6)}</div></div>
          </div>
          <div class="subtitle">Judge Reason: ${escapeHtml(data.judge_reason)}</div>
        `;
        resEl.style.display = "block";
      } catch (err) {
        errEl.textContent = "Request error: " + err.message;
      }
    });

    loadSuite();
  </script>
</body>
</html>
"""


class ReuseAddrThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with SO_REUSEADDR enabled."""

    allow_reuse_address = True


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the offline RAG dashboard and JSON APIs."""

    def _send_bytes(self, status_code, content_type, payload):
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status_code, data):
        body = json.dumps(data).encode("utf-8")
        self._send_bytes(status_code, "application/json; charset=utf-8", body)

    def _send_html(self, status_code, html):
        body = html.encode("utf-8")
        self._send_bytes(status_code, "text/html; charset=utf-8", body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_html(200, DASHBOARD_HTML)
        elif path == "/api/evaluate":
            self._send_json(200, rag_evaluator.run_sample_evaluation(k=2))
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/query":
            self._send_json(404, {"error": "Not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        question = str(payload.get("question", "")).strip()
        if not question:
            self._send_json(400, {"error": "Field 'question' is required"})
            return

        relevant_doc_ids = payload.get("relevant_doc_ids") or []
        if not isinstance(relevant_doc_ids, list):
            self._send_json(400, {"error": "Field 'relevant_doc_ids' must be a list"})
            return

        ref_raw = payload.get("reference_answer")
        reference_answer = ref_raw.strip() if isinstance(ref_raw, str) and ref_raw.strip() else None

        k = payload.get("k", 2)
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            k = 2

        eval_result = rag_evaluator.evaluate_question(
            question=question,
            knowledge_base=rag_evaluator.SAMPLE_KNOWLEDGE_BASE,
            relevant_doc_ids=relevant_doc_ids,
            reference_answer=reference_answer,
            k=k,
        )
        rag_output = rag_evaluator.local_rag_pipeline(
            question=question,
            knowledge_base=rag_evaluator.SAMPLE_KNOWLEDGE_BASE,
            k=k,
        )

        response_data = {
            **eval_result,
            "retrieved_docs": rag_output["retrieved_docs"],
            "answer": rag_output["answer"],
        }
        self._send_json(200, response_data)

    def log_message(self, format, *args):
        """Suppress noisy default stderr logging during requests."""
        return


def create_server(host=HOST, port=PORT):
    """Create and return a configured ReuseAddrThreadingHTTPServer instance."""
    return ReuseAddrThreadingHTTPServer((host, port), DashboardHandler)


if __name__ == "__main__":
    server = create_server(HOST, PORT)
    print(f"Serving Offline RAG Evaluator Dashboard at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
