"use strict";

// The page talks to the public API only. Every piece of text from a response or from the user
// reaches the page through textContent or createTextNode, never as markup.

const EXAMPLES = [
  {
    label: "Deploy a microservice",
    question:
      "What's the process for deploying a new microservice and what compliance checks are needed?",
  },
  {
    label: "Troubleshoot API performance",
    question:
      "How do I troubleshoot API performance issues while following our security policies?",
  },
  {
    label: "Approvals for a data workflow",
    question:
      "What business approvals are required for implementing a new data processing workflow?",
  },
  {
    label: "Ticket retention (policy conflict)",
    question: "How long are support tickets with personal data kept after they are closed?",
  },
  { label: "Weather in Paris (out of scope)", question: "What's the weather in Paris?" },
];

const STATUS_LABELS = {
  answered: "answered",
  no_evidence: "no evidence found",
  error: "failed",
  timeout: "timed out",
  unavailable: "not available",
};

const ESCALATION_REASONS = {
  low_confidence: "low confidence",
  no_evidence: "no evidence found",
  policy_conflict: "official sources disagree",
};

const LEVEL_LABELS = { high: "High", medium: "Medium", low: "Low" };

const SELF_ASSESSMENT_LABELS = {
  full: "sources fully support the answer",
  partial: "sources support it only in part",
  none: "sources do not support it",
};

const FLAG_LABELS = {
  incorrect: "Incorrect",
  not_relevant: "Not relevant",
};

const page = {
  queryId: null,
  markers: new Set(),
  sourceFlags: [], // {marker, flag, input} for every per-source toggle
  feedbackSent: false,
  asking: false,
};

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------------------

/** Create an element. `attrs.text` sets its text; `attrs.className` its class; the rest are attributes. */
function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (name === "text") node.textContent = value;
    else if (name === "className") node.className = value;
    else node.setAttribute(name, value === true ? "" : String(value));
  }
  for (const child of children) {
    if (child === undefined || child === null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function clear(node) {
  node.replaceChildren();
}

function seconds(ms) {
  return `${(ms / 1000).toFixed(1)} s`;
}

function score(value) {
  return typeof value === "number" ? value.toFixed(2) : "n/a";
}

function badge(text, kind) {
  return h("span", { className: `badge badge-${kind}`, text });
}

function table(caption, headers, rows) {
  const head = h("tr", {}, ...headers.map((title) => h("th", { scope: "col", text: title })));
  const body = rows.map((cells) =>
    h(
      "tr",
      {},
      ...cells.map((cell) => {
        const td = h("td");
        td.append(cell instanceof Node ? cell : document.createTextNode(String(cell ?? "")));
        return td;
      }),
    ),
  );
  return h(
    "div",
    { className: "table-wrap" },
    h("table", {}, h("caption", { className: "visually-hidden", text: caption }), h("thead", {}, head), h("tbody", {}, ...body)),
  );
}

function keyValues(pairs) {
  const list = h("dl", { className: "pairs" });
  for (const [key, value] of pairs) {
    list.append(h("dt", { text: key }), h("dd", { text: value }));
  }
  return list;
}

// ---------------------------------------------------------------------------------------
// The API
// ---------------------------------------------------------------------------------------

class ApiRequestError extends Error {
  constructor(message, { status = 0, code = "", details = [], queryId = null } = {}) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
    this.queryId = queryId;
  }

  /** The error as lines of plain text for the page. */
  lines() {
    const head = this.code ? `${this.message} (${this.code})` : this.message;
    const lines = [head];
    for (const detail of this.details) {
      lines.push(detail.field ? `${detail.field}: ${detail.message}` : detail.message);
    }
    if (this.queryId) lines.push(`Query id: ${this.queryId}`);
    return lines;
  }
}

/** Call the API and return the parsed JSON; a failure becomes an ApiRequestError. */
async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiRequestError("The server could not be reached. Is it still running?");
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    // an empty or non-JSON body: handled below
  }
  if (!response.ok) {
    const error = (body && body.error) || {};
    throw new ApiRequestError(error.message || `The request failed (HTTP ${response.status}).`, {
      status: response.status,
      code: error.code || "",
      details: Array.isArray(error.details) ? error.details : [],
      queryId: error.query_id || null,
    });
  }
  return body;
}

function postJson(path, payload) {
  return api(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
}

// ---------------------------------------------------------------------------------------
// Status line
// ---------------------------------------------------------------------------------------

function showStatus(text, kind = "info") {
  const status = $("status");
  clear(status);
  status.setAttribute("role", kind === "error" ? "alert" : "status");
  status.className = text ? `status status-${kind}` : "";
  if (kind === "loading") status.append(h("span", { className: "spinner", "aria-hidden": "true" }));
  if (text) status.append(h("span", { text }));
}

function showError(error) {
  const status = $("status");
  clear(status);
  status.setAttribute("role", "alert");
  status.className = "status status-error";
  const lines = error instanceof ApiRequestError ? error.lines() : [String(error.message || error)];
  lines.forEach((line, index) => status.append(h("p", { className: index === 0 ? "strong" : "", text: line })));
}

// ---------------------------------------------------------------------------------------
// Answer text: bullet lists, bold and [n] markers; everything else stays plain text
// ---------------------------------------------------------------------------------------

function markerLink(number) {
  return h("a", { className: "marker-link", href: `#cite-${number}`, text: `[${number}]` });
}

/** Append `text` to `parent`, turning **bold** and known [n] markers into elements. */
function appendInline(parent, text, allowBold = true) {
  const pattern = /\*\*(.+?)\*\*|\[(\d+)\]/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > last) parent.append(document.createTextNode(text.slice(last, match.index)));
    if (match[1] !== undefined && allowBold) {
      const strong = h("strong");
      appendInline(strong, match[1], false);
      parent.append(strong);
    } else if (match[2] !== undefined && page.markers.has(Number(match[2]))) {
      parent.append(markerLink(Number(match[2])));
    } else {
      parent.append(document.createTextNode(match[0]));
    }
    last = match.index + match[0].length;
  }
  if (last < text.length) parent.append(document.createTextNode(text.slice(last)));
}

function renderMarkdown(container, text) {
  clear(container);
  let paragraph = [];
  let list = null;
  let listType = null;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const p = h("p");
    appendInline(p, paragraph.join(" "));
    container.append(p);
    paragraph = [];
  };

  for (const raw of text.split(/\r?\n/)) {
    const bullet = /^\s*(?:([-*•])|(\d+[.)]))\s+(.*)$/.exec(raw);
    if (bullet) {
      flushParagraph();
      const type = bullet[1] ? "ul" : "ol";
      if (!list || listType !== type) {
        list = h(type);
        listType = type;
        container.append(list);
      }
      const item = h("li");
      appendInline(item, bullet[3]);
      list.append(item);
      continue;
    }
    list = null;
    const heading = /^#{1,6}\s+(.*)$/.exec(raw);
    if (heading) {
      flushParagraph();
      const p = h("p", { className: "strong" });
      appendInline(p, heading[1], false);
      container.append(p);
    } else if (!raw.trim()) {
      flushParagraph();
    } else {
      paragraph.push(raw.trim());
    }
  }
  flushParagraph();
}

function markerList(markers) {
  const span = h("span", { className: "markers" });
  markers.forEach((marker, index) => {
    if (index) span.append(", ");
    span.append(page.markers.has(marker) ? markerLink(marker) : `[${marker}]`);
  });
  if (!markers.length) span.append("none");
  return span;
}

// ---------------------------------------------------------------------------------------
// Result sections
// ---------------------------------------------------------------------------------------

function renderAnswer(data) {
  const box = $("answer");
  renderMarkdown(box, data.answer);
  const meta = h("p", { className: "hint" }, `Answered in ${seconds(data.total_ms)}. Query id: ${data.query_id}.`);
  box.append(meta);
  if (data.classification_fallback) {
    box.append(
      h("p", {
        className: "notice",
        text: "The question could not be classified, so every domain was asked.",
      }),
    );
  }
  if (!data.in_scope) {
    box.append(
      h("p", { className: "hint", text: "This question is outside what the knowledge bases cover." }),
    );
  }
}

function renderEscalation(data) {
  const section = $("escalation-section");
  const box = $("escalation");
  clear(box);
  const escalation = data.escalation;
  section.hidden = !escalation || !escalation.required;
  if (section.hidden) return;
  const list = h("ul", { className: "plain" });
  for (const item of escalation.items) {
    const ticket = item.ticket_id ? `Ticket ${item.ticket_id}` : "Ticket could not be recorded";
    const li = h(
      "li",
      {},
      h("strong", { text: ticket }),
      ` for the ${item.suggested_contact}`,
      h("br"),
      `${item.domain}: ${ESCALATION_REASONS[item.reason] || item.reason}`,
      item.confidence === null || item.confidence === undefined ? "" : ` (confidence ${score(item.confidence)})`,
      h("br"),
      h("span", { className: "hint", text: `Part of the question: ${item.sub_query}` }),
    );
    list.append(li);
  }
  box.append(list);
}

function renderConflicts(data) {
  const section = $("conflicts-section");
  const box = $("conflicts");
  clear(box);
  section.hidden = !data.conflicts.length;
  for (const conflict of data.conflicts) {
    const sides = h("p");
    if (conflict.resolved) {
      sides.append("Winner: ", markerList(conflict.winner_markers), ". Other side: ", markerList(conflict.other_markers), ".");
    } else {
      sides.append("Sources that disagree: ", markerList(conflict.other_markers), ".");
    }
    box.append(
      h(
        "article",
        { className: "conflict" },
        h(
          "h3",
          {},
          conflict.topic,
          " ",
          badge(conflict.resolved ? "resolved" : "unresolved", conflict.resolved ? "ok" : "warn"),
          conflict.policy_conflict ? badge("official policies disagree", "warn") : null,
        ),
        sides,
        h("p", { className: "hint", text: conflict.reason }),
      ),
    );
  }
}

function renderConfidence(data) {
  const box = $("confidence");
  clear(box);
  const confidence = data.confidence;
  if (!confidence || confidence.level === null || confidence.level === undefined) {
    box.append(h("p", { text: "No confidence: no domain was asked." }));
    return;
  }
  box.append(
    h(
      "p",
      {},
      "Overall: ",
      badge(LEVEL_LABELS[confidence.level] || confidence.level, `level-${confidence.level}`),
      ` score ${score(confidence.score)}`,
    ),
  );
  const rows = Object.entries(confidence.per_domain).map(([domain, c]) => {
    const own = c.self_assessment ? SELF_ASSESSMENT_LABELS[c.self_assessment] || c.self_assessment : "n/a";
    const reasons = h("ul", { className: "plain small" }, ...c.reasons.map((reason) => h("li", { text: reason })));
    return [
      domain,
      badge(LEVEL_LABELS[c.level] || c.level, `level-${c.level}`),
      score(c.score),
      own,
      c.capped ? "yes, the agent's judgement lowered the level" : "no",
      reasons,
    ];
  });
  box.append(
    table(
      "Confidence per domain",
      ["Domain", "Level", "Score", "The agent's own judgement", "Capped", "Reasons"],
      rows,
    ),
  );
}

function renderDomains(data) {
  const box = $("domains");
  clear(box);
  const rows = data.domains.map((d) => [
    d.domain,
    badge(STATUS_LABELS[d.status] || d.status, `status-${d.status}`),
    d.latency_ms === null || d.latency_ms === undefined ? "n/a" : seconds(d.latency_ms),
    d.citations_used,
    d.sub_query,
  ]);
  if (!rows.length) {
    box.append(h("p", { text: "No domain was asked." }));
    return;
  }
  box.append(table("Domains asked", ["Domain", "Status", "Time", "Sources used", "Sub-question"], rows));
}

// ---------------------------------------------------------------------------------------
// Citations and their text
// ---------------------------------------------------------------------------------------

function renderCitations(data) {
  const list = $("citations");
  clear(list);
  page.sourceFlags = [];
  if (!data.citations.length) {
    list.append(h("li", { className: "hint", text: "This answer cites no sources." }));
    return;
  }
  for (const citation of data.citations) {
    list.append(citationItem(citation));
  }
}

function citationItem(citation) {
  const marker = citation.marker;
  const chunkBox = h("div", { className: "chunk", id: `chunk-${marker}`, hidden: true });
  const toggle = h("button", {
    type: "button",
    className: "link-button",
    "aria-expanded": "false",
    "aria-controls": `chunk-${marker}`,
    text: "Show source text",
  });
  let loaded = false;
  toggle.addEventListener("click", async () => {
    const open = toggle.getAttribute("aria-expanded") === "true";
    if (open) {
      chunkBox.hidden = true;
      toggle.setAttribute("aria-expanded", "false");
      toggle.textContent = "Show source text";
      return;
    }
    chunkBox.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    toggle.textContent = "Hide source text";
    if (!loaded) loaded = await loadChunk(citation.chunk_id, chunkBox);
  });

  const flags = h("fieldset", { className: "source-flags", hidden: true });
  flags.append(h("legend", { text: `What is wrong with source [${marker}]?` }));
  for (const flag of ["incorrect", "not_relevant"]) {
    const id = `flag-${marker}-${flag}`;
    const input = h("input", { type: "checkbox", id });
    page.sourceFlags.push({ marker, flag, input });
    flags.append(h("span", { className: "flag-option" }, input, h("label", { for: id, text: FLAG_LABELS[flag] })));
  }

  return h(
    "li",
    { id: `cite-${marker}`, className: "citation" },
    h(
      "div",
      { className: "citation-head" },
      h("span", { className: "marker", text: `[${marker}]` }),
      h("strong", { text: citation.title }),
    ),
    h(
      "div",
      { className: "meta" },
      `${citation.doc_id} version ${citation.version}`,
      badge(citation.domain, "domain"),
      citation.section ? `Section: ${citation.section}` : null,
    ),
    toggle,
    chunkBox,
    flags,
  );
}

async function loadChunk(chunkId, box) {
  clear(box);
  box.append(h("p", { className: "hint", text: "Loading the source text..." }));
  try {
    const chunk = await api(`/chunks/${encodeURIComponent(chunkId)}`);
    clear(box);
    if (chunk.document_status !== "active") {
      box.append(
        h("p", { className: "notice", text: `This document is ${chunk.document_status}; the text is shown as it was cited.` }),
      );
    }
    box.append(h("pre", { className: "chunk-text", text: chunk.content }));
    return true;
  } catch (error) {
    clear(box);
    const lines = error instanceof ApiRequestError ? error.lines() : [String(error.message || error)];
    box.append(h("p", { className: "error-text", role: "alert", text: lines.join(" ") }));
    return false;
  }
}

// ---------------------------------------------------------------------------------------
// Internals (only present when "Show internals" was on)
// ---------------------------------------------------------------------------------------

function renderInternals(data) {
  const section = $("internals-section");
  const box = $("internals");
  clear(box);
  const debug = data.debug;
  section.hidden = !debug;
  if (!debug) return;

  if (debug.pipeline) {
    box.append(h("h3", { text: "Pipeline" }));
    const flags = Object.entries(debug.pipeline.flags || {}).map(([k, v]) => [k, String(v)]);
    box.append(keyValues([["preset", debug.pipeline.preset], ...flags]));
  }
  if (debug.classification) box.append(...classificationBlock(debug.classification));
  if (debug.traces) box.append(...traceBlocks(debug));
  if (debug.usage) box.append(...usageBlock(debug.usage));
}

function classificationBlock(result) {
  const verdict = result.classification || {};
  const params = result.params || {};
  const rows = (verdict.sub_queries || []).map((sq) => {
    const p = params[sq.domain];
    return [sq.domain, sq.question, sq.clarity, p ? `k ${p.k}, fetch ${p.fetch_k}, attempts ${p.max_attempts}` : "n/a"];
  });
  const nodes = [
    h("h3", { text: "Classification" }),
    keyValues([
      ["in scope", String(verdict.in_scope)],
      ["complexity", verdict.complexity || "n/a"],
      ["reasoning", verdict.reasoning || ""],
      ["classifier failed", String(Boolean(result.classification_fallback))],
    ]),
  ];
  if (rows.length) {
    nodes.push(table("Sub-questions", ["Domain", "Sub-question", "Clarity", "Search parameters"], rows));
  }
  return nodes;
}

function traceBlocks(debug) {
  const nodes = [h("h3", { text: "What each agent searched" })];
  for (const [domain, trace] of Object.entries(debug.traces)) {
    const kept = new Set(trace.relevant_ids || []);
    const summary = `${domain}: ${trace.retrieved.length} retrieved, ${kept.size} kept`;
    const details = h("details", { className: "trace" }, h("summary", { text: summary }));
    details.append(
      keyValues([
        ["queries", (trace.queries || []).join(" | ") || "none"],
        ["query transform", trace.transform || "none"],
        ["retry", trace.retry || "none"],
        ["generation", trace.generation || "separate"],
        ["skipped optional steps", (trace.degraded || []).join(", ") || "none"],
        ["error", (debug.errors || {})[domain] || "none"],
      ]),
    );
    if (trace.retrieved.length) {
      const rows = trace.retrieved.map((hit) => [
        hit.rank,
        hit.doc_id,
        hit.similarity === null || hit.similarity === undefined ? "n/a" : score(hit.similarity),
        hit.dense_rank ?? "-",
        hit.keyword_rank ?? "-",
        kept.has(hit.chunk_id) ? "kept" : "dropped",
      ]);
      details.append(table(`Chunks retrieved for ${domain}`, ["Rank", "Document", "Similarity", "Dense rank", "Keyword rank", "Grader"], rows));
    }
    nodes.push(details);
  }
  return nodes;
}

function usageBlock(usage) {
  const models = Object.keys(usage.by_model || {});
  const rows = models.map((model) => {
    const tokens = usage.by_model[model];
    return [model, (usage.models || {})[model] ?? "n/a", tokens.input_tokens, tokens.output_tokens, tokens.reasoning_tokens];
  });
  const nodes = [h("h3", { text: "Token usage by model" })];
  if (rows.length) nodes.push(table("Token usage by model", ["Model", "Calls", "Input tokens", "Output tokens", "of which reasoning"], rows));
  else nodes.push(h("p", { className: "hint", text: "No model call reported its tokens." }));
  nodes.push(
    h("p", {
      className: "hint",
      text: `Calls answered by a fallback model: ${usage.fallback_calls}. Total: ${usage.input_tokens ?? "n/a"} in, ${usage.output_tokens ?? "n/a"} out.`,
    }),
  );
  return nodes;
}

// ---------------------------------------------------------------------------------------
// Feedback
// ---------------------------------------------------------------------------------------

function resetFeedback(data) {
  page.feedbackSent = false;
  $("feedback-result").textContent = "";
  $("feedback-form").hidden = true;
  $("feedback-comment").value = "";
  $("flag-missing").checked = false;
  $("flag-not-answered").checked = false;
  for (const id of ["feedback-yes", "feedback-no"]) {
    $(id).setAttribute("aria-pressed", "false");
    $(id).disabled = false;
  }
  $("feedback-send").disabled = false;
  showSourceFlags(false);
  // A question no agent answered has nothing to give feedback on (the API says so as well).
  $("feedback-section").hidden = !(data.in_scope && data.domains.length > 0);
}

function showSourceFlags(visible) {
  for (const fieldset of document.querySelectorAll(".source-flags")) fieldset.hidden = !visible;
}

function lockFeedback() {
  page.feedbackSent = true;
  for (const id of ["feedback-yes", "feedback-no", "feedback-send"]) $(id).disabled = true;
  for (const input of [$("flag-missing"), $("flag-not-answered"), $("feedback-comment")]) input.disabled = true;
  for (const { input } of page.sourceFlags) input.disabled = true;
}

function describeFeedbackResult(result) {
  const parts = [
    result.status === "updated"
      ? "Thanks. This replaces your earlier feedback for this answer."
      : "Thanks, your feedback is recorded.",
  ];
  const weights = Object.entries(result.weights)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([domain, weight]) => `${domain} ${weight.toFixed(2)}`);
  if (weights.length) parts.push(`Reliability weights now: ${weights.join(", ")}.`);
  const documents = (result.document_weights || []).map(
    (d) => `${d.doc_id} v${d.version} ${d.weight.toFixed(2)}`,
  );
  if (documents.length) parts.push(`Documents trusted less now: ${documents.join(", ")}.`);
  return parts.join(" ");
}

async function sendFeedback(payload) {
  const output = $("feedback-result");
  output.className = "";
  output.textContent = "Sending...";
  try {
    const result = await postJson("/feedback", payload);
    output.textContent = describeFeedbackResult(result);
    lockFeedback();
  } catch (error) {
    output.className = "error-text";
    output.textContent = (error instanceof ApiRequestError ? error.lines() : [String(error.message || error)]).join(" ");
  }
}

function onFeedbackYes() {
  if (page.feedbackSent) return;
  $("feedback-yes").setAttribute("aria-pressed", "true");
  $("feedback-no").setAttribute("aria-pressed", "false");
  $("feedback-form").hidden = true;
  showSourceFlags(false);
  sendFeedback({ query_id: page.queryId, rating: "up" });
}

function onFeedbackNo() {
  if (page.feedbackSent) return;
  $("feedback-no").setAttribute("aria-pressed", "true");
  $("feedback-yes").setAttribute("aria-pressed", "false");
  $("feedback-form").hidden = false;
  showSourceFlags(true);
  $("flag-missing").focus();
}

function onFeedbackSubmit(event) {
  event.preventDefault();
  if (page.feedbackSent) return;
  const flags = page.sourceFlags
    .filter(({ input }) => input.checked)
    .map(({ marker, flag }) => ({ flag, marker }));
  if ($("flag-missing").checked) flags.push({ flag: "missing_information" });
  if ($("flag-not-answered").checked) flags.push({ flag: "did_not_answer" });
  const payload = { query_id: page.queryId, rating: "down", flags };
  const comment = $("feedback-comment").value.trim();
  if (comment) payload.comment = comment;
  sendFeedback(payload);
}

// ---------------------------------------------------------------------------------------
// Asking
// ---------------------------------------------------------------------------------------

function renderResult(data) {
  page.queryId = data.query_id;
  page.markers = new Set(data.citations.map((c) => c.marker));
  renderAnswer(data);
  renderEscalation(data);
  renderConflicts(data);
  renderConfidence(data);
  renderCitations(data);
  renderDomains(data);
  renderInternals(data);
  resetFeedback(data);
  $("result").hidden = false;
  const title = $("answer-title");
  title.setAttribute("tabindex", "-1");
  title.focus();
}

async function ask(question) {
  if (page.asking) return;
  page.asking = true;
  $("ask-button").disabled = true;
  $("result").hidden = true;
  showStatus("Asking the agents. This usually takes 10 to 40 seconds.", "loading");
  const payload = { query: question, debug: $("debug").checked };
  if ($("preset").value) payload.preset = $("preset").value;
  try {
    const data = await postJson("/query", payload);
    showStatus("");
    renderResult(data);
  } catch (error) {
    showError(error);
  } finally {
    page.asking = false;
    $("ask-button").disabled = false;
  }
}

function onAskSubmit(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question) ask(question);
}

function renderExamples() {
  const box = $("examples");
  for (const example of EXAMPLES) {
    const button = h("button", { type: "button", className: "example", text: example.label, title: example.question });
    button.addEventListener("click", () => {
      $("question").value = example.question;
      ask(example.question);
    });
    box.append(button);
  }
}

// ---------------------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------------------

async function loadPresets() {
  const select = $("preset");
  const summary = $("preset-summary");
  try {
    const data = await api("/presets");
    const byName = new Map(data.presets.map((preset) => [preset.name, preset]));
    for (const preset of data.presets) {
      const label = preset.name === data.default ? `${preset.name} (default)` : preset.name;
      select.append(h("option", { value: preset.name, text: label }));
    }
    select.value = data.default;
    const show = () => {
      const preset = byName.get(select.value);
      summary.textContent = preset ? preset.summary : "";
    };
    select.addEventListener("change", show);
    show();
  } catch (error) {
    select.append(h("option", { value: "", text: "server default" }));
    summary.textContent = "The preset list could not be loaded; the server's default is used.";
  }
}

function init() {
  renderExamples();
  loadPresets();
  $("ask-form").addEventListener("submit", onAskSubmit);
  $("question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      $("ask-form").requestSubmit();
    }
  });
  $("feedback-yes").addEventListener("click", onFeedbackYes);
  $("feedback-no").addEventListener("click", onFeedbackNo);
  $("feedback-form").addEventListener("submit", onFeedbackSubmit);
}

init();
