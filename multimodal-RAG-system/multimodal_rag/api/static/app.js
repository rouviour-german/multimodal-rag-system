// ============================================================
// MULTIMODAL RAG — Frontend Application
// ============================================================

const API = '/api/v1';
let lastLatency = null;

// ---- Initialization ----
document.addEventListener('DOMContentLoaded', () => {
  initTextarea();
  initUploadZone();
  checkHealth();
  setInterval(checkHealth, 15000);
});

// ---- View Switching ----
function switchView(view) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

  document.getElementById(`view-${view}`).classList.add('active');
  document.querySelector(`[data-view="${view}"]`).classList.add('active');

  if (view === 'dashboard') refreshDashboard();
}

// ---- Auto-resize Textarea ----
function initTextarea() {
  const ta = document.getElementById('queryInput');
  ta.addEventListener('input', () => {
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 120) + 'px';
  });
  ta.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitQuery();
    }
  });
}

// ---- Health Check ----
async function checkHealth() {
  try {
    const res = await fetch('/health');
    const data = await res.json();
    const dot = document.querySelector('.status-dot');
    const text = document.getElementById('statusText');
    dot.className = 'status-dot online';
    text.textContent = `${data.indexed_chunks} chunks indexed`;
  } catch {
    const dot = document.querySelector('.status-dot');
    const text = document.getElementById('statusText');
    dot.className = 'status-dot offline';
    text.textContent = 'Disconnected';
  }
}

// ---- Query ----
async function submitQuery() {
  const input = document.getElementById('queryInput');
  const text = input.value.trim();
  if (!text) return;

  const topK = parseInt(document.getElementById('queryTopK').value) || 10;
  const rerankK = parseInt(document.getElementById('rerankTopK').value) || 5;
  const filterVal = document.getElementById('modalityFilter').value;
  const modalityFilter = filterVal ? [filterVal] : null;

  // UI state
  document.getElementById('querySubmit').disabled = true;
  document.getElementById('emptyState').classList.add('hidden');
  document.getElementById('answerCard').classList.add('hidden');
  document.getElementById('chunksSection').classList.add('hidden');
  showLoading(true);

  try {
    const res = await fetch(`${API}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        top_k: topK,
        rerank_top_k: rerankK,
        modality_filter: modalityFilter,
        use_vlm: false,
      }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Query failed');
    }

    const data = await res.json();
    lastLatency = data.latency_ms;
    renderAnswer(data);
    renderChunks(data.chunks);
    toast('Query completed', 'success');

  } catch (err) {
    toast(err.message, 'error');
  } finally {
    document.getElementById('querySubmit').disabled = false;
    showLoading(false);
  }
}

function renderAnswer(data) {
  const card = document.getElementById('answerCard');
  const badge = card.querySelector('.answer-badge');
  const meta = document.getElementById('answerMeta');
  const textEl = document.getElementById('answerText');
  const strip = document.getElementById('citationsStrip');

  // Badge
  if (data.is_grounded) {
    badge.className = 'answer-badge';
    badge.querySelector('span').textContent = 'Grounded Answer';
  } else {
    badge.className = 'answer-badge ungrounded';
    badge.querySelector('span').textContent = 'Low Confidence';
  }

  // Meta
  meta.textContent = `${data.confidence.toFixed(0)}% confidence · ${data.latency_ms.toFixed(0)}ms · ${data.citations.length} citations`;

  // Answer text with highlighted citations
  let answerHtml = escapeHtml(data.answer);
  // Replace [chunk_id] with styled citation refs
  answerHtml = answerHtml.replace(/\[([a-f0-9]{16})\]/g, (match, id) => {
    const cite = data.citations.find(c => c.chunk_id === id);
    const label = cite ? `p.${cite.page_number}` : id.slice(0, 8);
    return `<span class="cite-ref" title="${id}">${label}</span>`;
  });
  textEl.innerHTML = answerHtml;

  // Citations strip
  strip.innerHTML = '';
  data.citations.forEach((c, i) => {
    const chip = document.createElement('div');
    chip.className = 'citation-chip';
    const modClass = c.modality || 'text';
    const icon = modalityIcon(modClass);
    chip.innerHTML = `
      <span class="chip-badge ${modClass}">${icon}</span>
      <span>Page ${c.page_number}</span>
      <span style="color:var(--text-tertiary)">${(c.excerpt || '').slice(0, 40)}${(c.excerpt || '').length > 40 ? '...' : ''}</span>
    `;
    strip.appendChild(chip);
  });

  card.classList.remove('hidden');
}

function renderChunks(chunks) {
  if (!chunks || chunks.length === 0) return;

  const section = document.getElementById('chunksSection');
  const grid = document.getElementById('chunksGrid');
  grid.innerHTML = '';

  chunks.forEach((chunk, i) => {
    const card = document.createElement('div');
    card.className = 'chunk-card';
    card.style.animationDelay = `${i * 50}ms`;

    card.innerHTML = `
      <div class="chunk-card-header">
        <span class="chunk-modality ${chunk.modality}">${chunk.modality}</span>
        <span class="chunk-score">${chunk.score.toFixed(4)}</span>
      </div>
      <div class="chunk-text">${escapeHtml(chunk.content_text || '[visual content]')}</div>
      <div class="chunk-meta">
        <span>Page ${chunk.page_number}</span>
        <span>${chunk.chunk_id.slice(0, 12)}...</span>
      </div>
    `;
    grid.appendChild(card);
  });

  section.classList.remove('hidden');
}

// ---- Upload / Ingest ----
function initUploadZone() {
  const zone = document.getElementById('uploadZone');
  const input = document.getElementById('fileInput');

  zone.addEventListener('click', () => input.click());

  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });

  zone.addEventListener('dragleave', () => {
    zone.classList.remove('drag-over');
  });

  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length) uploadFiles(files);
  });

  input.addEventListener('change', () => {
    if (input.files.length) uploadFiles(input.files);
    input.value = '';
  });
}

async function uploadFiles(files) {
  const log = document.getElementById('ingestLog');

  for (const file of files) {
    const entryId = `ingest-${Date.now()}`;
    addIngestEntry(log, entryId, file.name, 'loading', 'Processing...');

    try {
      const form = new FormData();
      form.append('file', file);

      const res = await fetch(`${API}/ingest/upload`, {
        method: 'POST',
        body: form,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Upload failed');
      }

      const data = await res.json();
      const modalities = Object.entries(data.modality_counts)
        .map(([k, v]) => `${v} ${k}`)
        .join(', ');

      updateIngestEntry(entryId, 'success',
        `${data.num_chunks} chunks indexed (${modalities})`);
      toast(`${file.name} ingested successfully`, 'success');

    } catch (err) {
      updateIngestEntry(entryId, 'error', err.message);
      toast(`Failed to ingest ${file.name}`, 'error');
    }
  }

  checkHealth();
}

async function ingestPath() {
  const input = document.getElementById('pathInput');
  const path = input.value.trim();
  if (!path) return;

  const log = document.getElementById('ingestLog');
  const entryId = `ingest-${Date.now()}`;
  const name = path.split(/[/\\]/).pop();
  addIngestEntry(log, entryId, name, 'loading', 'Processing...');

  try {
    const res = await fetch(`${API}/ingest/path`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Ingest failed');
    }

    const data = await res.json();
    const modalities = Object.entries(data.modality_counts)
      .map(([k, v]) => `${v} ${k}`)
      .join(', ');

    updateIngestEntry(entryId, 'success',
      `${data.num_chunks} chunks indexed (${modalities})`);
    toast(`${name} ingested successfully`, 'success');
    input.value = '';

  } catch (err) {
    updateIngestEntry(entryId, 'error', err.message);
    toast(`Failed to ingest`, 'error');
  }

  checkHealth();
}

function addIngestEntry(log, id, name, status, detail) {
  const entry = document.createElement('div');
  entry.className = `ingest-entry ${status}`;
  entry.id = id;
  entry.innerHTML = `
    <div class="ingest-entry-icon ${status}">
      ${status === 'loading' ? '<div class="loader-ring" style="width:20px;height:20px;border-width:2px;"></div>' : ''}
      ${status === 'success' ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>' : ''}
      ${status === 'error' ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>' : ''}
    </div>
    <div class="ingest-entry-details">
      <div class="ingest-entry-name">${escapeHtml(name)}</div>
      <div class="ingest-entry-meta">${escapeHtml(detail)}</div>
    </div>
  `;
  log.prepend(entry);
}

function updateIngestEntry(id, status, detail) {
  const entry = document.getElementById(id);
  if (!entry) return;
  entry.className = `ingest-entry ${status}`;
  const icon = entry.querySelector('.ingest-entry-icon');
  icon.className = `ingest-entry-icon ${status}`;
  icon.innerHTML = status === 'success'
    ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
    : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>';
  entry.querySelector('.ingest-entry-meta').textContent = detail;
}

// ---- Explore ----
async function searchChunks() {
  const input = document.getElementById('exploreInput');
  const text = input.value.trim();
  if (!text) return;

  const results = document.getElementById('exploreResults');
  results.innerHTML = '<div class="empty-state-sm"><div class="loader-ring" style="width:24px;height:24px;border-width:2px;margin:0 auto;"></div></div>';

  try {
    const res = await fetch(`${API}/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, top_k: 20 }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail);
    }

    const chunks = await res.json();

    if (chunks.length === 0) {
      results.innerHTML = '<div class="empty-state-sm"><p>No results found</p></div>';
      return;
    }

    results.innerHTML = `<div class="chunks-grid"></div>`;
    const grid = results.querySelector('.chunks-grid');

    chunks.forEach((chunk, i) => {
      const card = document.createElement('div');
      card.className = 'chunk-card';
      card.style.animationDelay = `${i * 30}ms`;
      card.innerHTML = `
        <div class="chunk-card-header">
          <span class="chunk-modality ${chunk.modality}">${chunk.modality}</span>
          <span class="chunk-score">${chunk.score.toFixed(4)}</span>
        </div>
        <div class="chunk-text">${escapeHtml(chunk.content_text || '[visual content]')}</div>
        <div class="chunk-meta">
          <span>Page ${chunk.page_number}</span>
          <span>${chunk.chunk_id.slice(0, 12)}...</span>
          <span>${chunk.document_path.split(/[/\\]/).pop()}</span>
        </div>
      `;
      grid.appendChild(card);
    });

  } catch (err) {
    results.innerHTML = `<div class="empty-state-sm"><p>${escapeHtml(err.message)}</p></div>`;
  }
}

// ---- Dashboard ----
async function refreshDashboard() {
  try {
    const [healthRes, statsRes] = await Promise.all([
      fetch('/health'),
      fetch(`${API}/stats`),
    ]);

    const health = await healthRes.json();
    const stats = await statsRes.json();

    document.getElementById('statTotalChunks').textContent = stats.total_chunks;
    document.getElementById('statBm25Chunks').textContent = stats.bm25_chunks;
    document.getElementById('statHealth').textContent = health.status === 'ok' ? 'Healthy' : 'Error';
    document.getElementById('statLatency').textContent = lastLatency ? `${lastLatency.toFixed(0)}` : '--';

  } catch {
    document.getElementById('statHealth').textContent = 'Offline';
  }
}

// ---- Utilities ----
function showLoading(show) {
  document.getElementById('loadingOverlay').classList.toggle('hidden', !show);
}

function escapeHtml(str) {
  if (!str) return '';
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function modalityIcon(mod) {
  const icons = {
    text: 'T',
    image: 'I',
    table: 'B',
    chart: 'C',
    diagram: 'D',
    formula: 'F',
  };
  return icons[mod] || '?';
}

function toast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.textContent = message;
  container.appendChild(t);
  setTimeout(() => {
    t.style.opacity = '0';
    t.style.transform = 'translateX(20px)';
    t.style.transition = 'all 0.3s ease';
    setTimeout(() => t.remove(), 300);
  }, 4000);
}
