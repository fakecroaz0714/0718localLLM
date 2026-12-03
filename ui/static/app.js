'use strict';
const $ = id => document.getElementById(id);
const state = { docs: [], selected: new Set(), busy: false, online: false, editing: null };
const welcome = $('welcome').cloneNode(true);
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function notice(message = '') { $('notice').textContent = message; $('notice').hidden = !message; }
async function api(path, options = {}) {
  let response;
  try { response = await fetch(path, { ...options, signal: AbortSignal.timeout(30000) }); }
  catch { throw new Error('The local server is unavailable. Check the terminal, then refresh.'); }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed. Please retry.');
  return data;
}
function jsonPost(path, body) { return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); }
function sync() {
  $('send').disabled = state.busy || (!['code', 'edit', 'app'].includes($('task').value) && !state.selected.size) || ($('task').value !== 'app' && (!state.online || !$('model').value));
  const codeTask = ['code', 'edit', 'app'].includes($('task').value);
  $('task-hint').textContent = $('task').value === 'app' ? 'Enter Open Safari, Open Chrome with a URL, or Open followed by a listed app. Launch requires clicking the prepared button.' : $('task').value === 'edit' ? 'Load a saved file below, then describe your edit in the question box. AI editing supports small files; manual editing supports larger files.' : codeTask ? 'Code drafting uses the selected local model. Documents and two-model workflows are not used; code is not run automatically.' : 'Study tasks use retrieved excerpts. Outputs may not cover the entire document.';
  $('file').disabled = state.busy;
  $('clear').disabled = state.busy;
  for (const id of ['model', 'large-model', 'mode', 'retrieval', 'verify', 'refresh', 'task', 'saved-output', 'save-output', 'new-output', 'run-calculation', 'output-revision', 'output-title', 'output-text', 'connection-url', 'wa-phone', 'wa-message', 'wa-prepare', 'connections-refresh']) $(id).disabled = state.busy;
  for (const button of document.querySelectorAll('.connection-action')) button.disabled = state.busy || button.dataset.available !== 'true';
  $('selection-hint').textContent = codeTask ? 'File/code task · no document retrieval' : state.selected.size ? `${state.selected.size} source${state.selected.size === 1 ? '' : 's'} selected` : 'Upload and select a PDF to begin';
  $('doc-count').textContent = String(state.docs.length);
}
async function refresh() {
  const health = await api('/api/health');
  state.online = health.ollama;
  $('health').textContent = health.ollama ? 'Ollama connected · local' : 'Ollama is offline';
  $('health-dot').classList.toggle('ready', health.ollama);
  const previous = $('model').value;
  $('model').replaceChildren();
  for (const name of health.models) { const option = el('option', name); option.value = name; $('model').append(option); }
  if (!health.models.length) { const option = el('option', 'No local models available'); option.value = ''; $('model').append(option); }
  if (health.models.includes(previous)) $('model').value = previous;
  else if (health.default_model) $('model').value = health.default_model;
  const priorLarge = $('large-model').value;
  $('large-model').replaceChildren();
  const empty = el('option', 'Select an installed 8B model'); empty.value = ''; $('large-model').append(empty);
  for (const name of health.models) { const option = el('option', name); option.value = name; $('large-model').append(option); }
  if (health.models.includes(priorLarge)) $('large-model').value = priorLarge;
  const data = await api('/api/documents');
  state.docs = data.documents;
  state.selected = new Set([...state.selected].filter(id => state.docs.some(d => d.id === id)));
  await refreshArtifacts();
  await refreshConnections();
  renderDocuments(); sync();
}
function renderDocuments() {
  $('documents').replaceChildren();
  if (!state.docs.length) $('documents').append(el('p', 'No documents yet.', 'muted small'));
  for (const doc of state.docs) {
    const row = el('div', undefined, 'document');
    const box = document.createElement('input'); box.type = 'checkbox'; box.checked = state.selected.has(doc.id);
    box.disabled = state.busy; box.id = `doc-${doc.id}`;
    box.addEventListener('change', () => { box.checked ? state.selected.add(doc.id) : state.selected.delete(doc.id); sync(); });
    const label = el('label'); label.htmlFor = box.id;
    label.append(el('span', doc.name, 'document-name'), el('span', `${doc.pages} pages · ${doc.chunks} passages`, 'document-meta'));
    const remove = el('button', '×', 'delete'); remove.type = 'button'; remove.disabled = state.busy; remove.setAttribute('aria-label', `Remove ${doc.name}`);
    remove.addEventListener('click', async () => {
      if (!confirm(`Remove “${doc.name}” from this workspace?`)) return;
      await runTask(async () => { const task = await jsonPost('/api/delete', { document_id: doc.id }); await poll(task.job_id); await refresh(); });
    });
    row.append(box, label, remove); $('documents').append(row);
  }
}
async function poll(id) {
  const started = Date.now();
  for (;;) {
    const job = await api(`/api/jobs/${id}`);
    if (job.status === 'done') return job.result;
    if (job.status === 'error') throw new Error(job.error);
    const seconds = Math.round((Date.now() - started) / 1000);
    $('activity').textContent = `${job.status === 'queued' ? 'Queued' : 'Working locally'} · ${seconds}s · model loading and generation may take a few minutes`;
    if (seconds > 600) throw new Error('Task is taking longer than expected. It may still be running; check the terminal before retrying.');
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}
async function runTask(action) {
  if (state.busy) return;
  state.busy = true; notice(); sync(); renderDocuments();
  try { await action(); }
  catch (error) { notice(error.message); }
  finally { state.busy = false; $('activity').textContent = 'Your documents stay in this local workspace.'; sync(); renderDocuments(); }
}

function renderAnswer(container, result) {
  if (result.app_plan) {
    const plan = result.app_plan;
    container.append(el('p', result.answer));
    if (plan.url) container.append(el('p', 'URL: ' + plan.url, 'muted small'));
    const button = el('button', 'Open ' + plan.label, 'text-button'); button.type = 'button';
    const status = el('p', 'Not launched yet.', 'muted small');
    button.addEventListener('click', () => runTask(async () => {
      const opened = await jsonPost('/api/connections/launch', { app_id: plan.app_id, url: plan.url });
      status.textContent = opened.notice;
    }));
    container.append(button, status); return;
  }
  if (result.task_type) container.append(el('p', 'Task: ' + result.task_type, 'answer-meta'));
  if (result.code_status) container.append(el('p', result.code_status, 'notice'));
  if (result.artifact && !(result.comparison || result.draft)) {
    const artifact = result.artifact;
    const row = el('div', undefined, 'artifact-actions');
    for (const format of ['pdf', 'text']) {
      const link = el('a', 'Download ' + format.toUpperCase());
      link.href = '/api/artifacts/' + artifact.id + '/' + format + '?revision=' + artifact.revision;
      link.download = 'AEG-RAG-output.' + (format === 'text' ? 'txt' : 'pdf'); row.append(link);
    }
    const edit = el('button', 'Edit saved file', 'text-button'); edit.type = 'button';
    edit.addEventListener('click', () => loadArtifact(artifact.id, artifact.revision).catch(error => notice(error.message)));
    row.append(edit); container.append(row);
  }
  if (result.retrieval_performance) {
    const perf = result.retrieval_performance;
    const details = el('details');
    details.append(el('summary', 'Retrieval performance'));
    details.append(el('p', (perf.index_cache_hit ? 'Reused cached indexes' : 'Built indexes') +
      ' · ' + perf.indexed_chunks + ' passages · index setup ' + perf.index_setup_seconds +
      's · retrieval total ' + perf.total_retrieval_seconds + 's'));
    container.append(details);
  }
  if (result.model_mode === 'compare' || result.model_mode === 'review' || result.escalation?.performed) {
    if (result.escalation?.performed) container.append(el('p', 'Automatic escalation: ' + result.escalation.reason, 'answer-meta'));
    container.append(el('p', 'Sequential workflow · ' + result.total_elapsed_seconds + 's total', 'answer-meta'));
    if (result.review_notice) container.append(el('p', result.review_notice, 'muted small'));
    const outputs = result.model_mode === 'compare' ? result.comparison : [result.draft, result.reviewed_answer];
    outputs.forEach((output, index) => {
      if (!output) return;
      const panel = el('section', undefined, 'model-output');
      panel.append(el('h3', result.model_mode === 'compare' ? 'Answer ' + (index + 1) : (index ? 'Reviewed answer' : 'Original draft')));
      renderAnswer(panel, output); container.append(panel);
    });
    if (result.advanced_error) container.append(el('p', 'Advanced stage failed: ' + result.advanced_error, 'notice'));
    return;
  }
  if (result.escalation?.notice) container.append(el('p', result.escalation.notice, 'notice'));
  if (result.model_routing) container.append(el('p', 'Model selection: ' + result.model_routing.selected_model + ' · ' + result.model_routing.reason, 'answer-meta'));
  container.append(el('div', 'AEG-RAG · GROUNDED RESPONSE', 'answer-label'), el('div', result.answer, 'answer'));
  const status = result.verification ? 'Claim checks: ' + result.verification.status.replaceAll('_', ' ') : 'Claim verification not performed';
  container.append(el('div', result.model_name + ' · ' + result.routing.strategy + ' · ' + result.elapsed_seconds + 's · ' + status, 'answer-meta'));
  if (result.is_truncated) container.append(el('p', 'This answer reached the token limit and may be incomplete.', 'notice'));
  if (result.verification_error) container.append(el('p', result.verification_error, 'notice'));
  for (const warning of result.citation_warnings || []) container.append(el('p', warning, 'notice'));
  const grid = el('div', undefined, 'evidence-grid');
  for (const source of result.evidence || []) {
    const details = el('details');
    details.append(el('summary', '[' + source.source_id + '] ' + source.filename + ' · page ' + source.page));
    details.append(el('p', source.text));
    if (/^[a-f0-9]{64}$/.test(source.document_id || '')) {
      const link = el('a', 'Open source PDF ↗');
      link.href = '/api/pdf/' + source.document_id + '#page=' + (Number(source.page) || 1);
      link.target = '_blank'; link.rel = 'noopener'; details.append(link);
    }
    grid.append(details);
  }
  container.append(grid);
  if (result.citation_audit?.status === 'unavailable') container.append(el('p', result.citation_audit.notice, 'notice'));
  if (result.citation_audit?.claims?.length) {
    const audit = result.citation_audit;
    const section = el('details'); section.append(el('summary', 'Citation audit · ' + audit.claims.length + ' claim(s) need inspection'));
    section.append(el('p', audit.notice));
    for (const item of audit.claims) {
      const row = el('div', undefined, 'claim');
      row.append(el('div', item.status.replaceAll('_', ' '), 'verdict'), el('div', item.claim_text));
      row.append(el('p', 'Original citation(s): ' + (item.original_citations.join(', ') || 'none') +
        ' · Original verdict: ' + item.original_verdict));
      if (item.limited) row.append(el('p', 'Only a bounded subset of alternative passages was checked.'));
      for (const alternative of item.alternatives) {
        const detail = el('details');
        detail.append(el('summary', '[' + alternative.source_id + '] ' + alternative.filename + ' · page ' + alternative.page + ' · model support ' + alternative.confidence));
        detail.append(el('p', alternative.passage));
        if (/^[a-f0-9]{64}$/.test(alternative.document_id || '')) {
          const link = el('a', 'Inspect source PDF ↗');
          link.href = '/api/pdf/' + alternative.document_id + '#page=' + alternative.page;
          link.target = '_blank'; link.rel = 'noopener'; detail.append(link);
        }
        row.append(detail);
      }
      section.append(row);
    }
    container.append(section);
  }
  if (result.verification) {
    const report = result.verification;
    const checks = el('details');
    checks.append(el('summary', 'Inspect ' + report.verifiable_claim_count + ' verifiable claims · ' + report.excluded_claim_count + ' excluded candidates'));
    if (!(report.claims || []).length) checks.append(el('p', 'No verifiable claims were extracted. This is not a supported-answer verdict.'));
    for (const item of report.claims || []) {
      const row = el('div', undefined, 'claim');
      row.append(el('div', item.verification.verdict.replaceAll('_', ' '), 'verdict'), el('div', item.claim.text));
      if (item.verification.reason) row.append(el('p', item.verification.reason));
      checks.append(row);
    }
    container.append(checks);
  }
  const exportButton = el('button', 'Download answer', 'text-button'); exportButton.type = 'button';
  exportButton.addEventListener('click', () => {
    const sources = (result.evidence || []).map(s => '[' + s.source_id + '] ' + s.filename + ', page ' + s.page).join('\n');
    const blob = new Blob([result.answer + '\n\nSources\n' + sources + '\n\n' + status], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob); const link = document.createElement('a');
    link.href = url; link.download = 'AEG-RAG-answer.txt'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  container.append(exportButton);
}
$('file').addEventListener('change', () => runTask(async () => {
  const file = $('file').files[0]; if (!file) return;
  if (!file.name.toLowerCase().endsWith('.pdf') || file.size > 20 * 1024 * 1024 || !file.size) throw new Error('Choose a non-empty PDF smaller than 20 MB.');
  $('upload-status').textContent = 'Reading and indexing your PDF…';
  try {
    const task = await api('/api/documents?name=' + encodeURIComponent(file.name), { method: 'POST', headers: { 'Content-Type': 'application/pdf' }, body: file });
    const result = await poll(task.job_id); state.selected.add(result.document.id); await refresh();
    $('upload-status').textContent = result.duplicate ? 'This PDF is already indexed.' : 'Ready · ' + result.document.chunks + ' passages indexed';
    if (result.scanned_pages?.length) $('upload-status').textContent += ' · Some scanned pages need OCR.';
  } catch (error) { $('upload-status').textContent = 'Upload did not finish.'; throw error; }
  finally { $('file').value = ''; }
}));
$('ask-form').addEventListener('submit', event => {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!question || (!['code', 'edit', 'app'].includes($('task').value) && !state.selected.size) || ($('task').value !== 'app' && !state.online)) return;
  runTask(async () => {
    if ($('task').value === 'edit' && !state.editing) throw new Error('Load a saved output before asking for an edit.');
    $('welcome')?.remove();
    const message = el('article', undefined, 'message'); message.append(el('div', question, 'question'));
    $('conversation').append(message); $('conversation').scrollTop = $('conversation').scrollHeight;
    try {
      const task = await jsonPost('/api/tasks', { task: $('task').value, artifact_id: state.editing?.id || null, expected_revision: state.editing?.revision || null, question, document_ids: [...state.selected], verify: $('verify').checked, model: $('model').value, retrieval: $('retrieval').value, mode: $('mode').value, large_model: $('large-model').value || null });
      const result = await poll(task.job_id); renderAnswer(message, result); await refreshArtifacts(); $('question').value = '';
    } catch (error) { message.append(el('p', error.message, 'notice')); throw error; }
    finally { $('conversation').scrollTop = $('conversation').scrollHeight; }
  });
});
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) { event.preventDefault(); $('ask-form').requestSubmit(); }
});
$('clear').addEventListener('click', () => { if (!state.busy) $('conversation').replaceChildren(welcome.cloneNode(true)); });
$('refresh').addEventListener('click', () => refresh().catch(error => notice(error.message)));
refresh().catch(error => { notice(error.message); sync(); });

async function refreshArtifacts() {
  const data = await api('/api/artifacts');
  const previous = $('saved-output').value;
  $('saved-output').replaceChildren();
  const empty = el('option', 'Choose a saved output'); empty.value = ''; $('saved-output').append(empty);
  for (const item of data.artifacts) {
    const option = el('option', item.title + ' · revision ' + item.revision); option.value = item.id;
    $('saved-output').append(option);
  }
  if (data.artifacts.some(item => item.id === previous)) $('saved-output').value = previous;
}
async function loadArtifact(id, revision) {
  const item = await api('/api/artifacts/' + id + (revision ? '?revision=' + revision : ''));
  state.editing = item;
  $('output-title').value = item.title; $('output-text').value = item.content;
  $('output-editor').open = true; $('saved-output').value = item.id;
  const latest = await api('/api/artifacts/' + id);
  $('output-revision').replaceChildren();
  for (let number = latest.revision; number >= Math.max(1, latest.revision - 99); number--) {
    const option = el('option', 'Revision ' + number); option.value = String(number); $('output-revision').append(option);
  }
  $('output-revision').value = String(item.revision);
  $('tool-output').textContent = item.metadata.edited_not_reverified ? 'Edited file: claim verification must be repeated before treating this revision as verified.' : 'Loaded saved revision. Edits will create a new revision.';
}
$('saved-output').addEventListener('change', () => {
  if ($('saved-output').value) loadArtifact($('saved-output').value).catch(error => notice(error.message));
});
$('output-revision').addEventListener('change', () => {
  if (state.editing) loadArtifact(state.editing.id, Number($('output-revision').value)).catch(error => notice(error.message));
});
$('save-output').addEventListener('click', () => runTask(async () => {
  const item = await jsonPost('/api/artifacts', { title: $('output-title').value, content: $('output-text').value,
    artifact_id: state.editing?.id || null, expected_revision: state.editing?.revision || null });
  await refreshArtifacts(); await loadArtifact(item.id); $('tool-output').textContent = 'Saved revision ' + item.revision + '. Edited content has not been verified.';
}));
$('new-output').addEventListener('click', () => {
  state.editing = null; $('output-title').value = ''; $('output-text').value = '';
  $('output-revision').replaceChildren(); $('tool-output').textContent = ''; $('output-editor').open = true;
});
$('run-calculation').addEventListener('click', () => runTask(async () => {
  const result = await jsonPost('/api/calculate', { source: $('output-text').value });
  $('tool-output').textContent = result.output + '\n' + result.notice;
}));
$('task').addEventListener('change', sync);

async function refreshConnections() {
  const data = await api('/api/connections');
  $('connection-apps').replaceChildren();
  for (const app of data.apps) {
    const row = el('div', undefined, 'connection-app');
    row.append(el('strong', app.label), el('p', (app.installed ? 'Installed' : 'Not found') + ' · ' + app.description, 'muted small'));
    const button = el('button', 'Open ' + app.label, 'text-button connection-action'); button.type = 'button';
    button.dataset.available = String(app.launch_available); button.disabled = !app.launch_available || state.busy;
    button.addEventListener('click', () => runTask(async () => {
      const url = app.open_url ? $('connection-url').value.trim() : null;
      const result = await jsonPost('/api/connections/launch', { app_id: app.id, url });
      $('connection-status').textContent = result.notice;
    }));
    row.append(button); $('connection-apps').append(row);
  }
}
$('connections-refresh').addEventListener('click', () => runTask(refreshConnections));
$('wa-prepare').addEventListener('click', () => runTask(async () => {
  $('wa-draft').replaceChildren();
  const result = await jsonPost('/api/connections/whatsapp/draft', { phone: $('wa-phone').value, message: $('wa-message').value });
  $('wa-draft').append(el('p', 'Recipient: +' + result.phone), el('pre', result.message), el('p', result.notice, 'muted small'));
  const link = el('a', 'Open prepared draft in WhatsApp ↗'); link.href = result.url; link.target = '_blank'; link.rel = 'noopener noreferrer';
  $('wa-draft').append(link);
  $('connection-status').textContent = 'Draft prepared locally. No message has been sent.';
}));
for (const id of ['wa-phone', 'wa-message']) $(id).addEventListener('input', () => {
  $('wa-draft').replaceChildren(); $('connection-status').textContent = 'Message or number changed. Prepare a new draft before opening WhatsApp.';
});
