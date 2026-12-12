const imageInput = document.querySelector('#image');
const queryInput = document.querySelector('#query');
const runButton = document.querySelector('#run');
const statusNode = document.querySelector('#status');
const preview = document.querySelector('#preview');
const planNode = document.querySelector('#plan');
const outputsNode = document.querySelector('#outputs');
const traceNode = document.querySelector('#trace');
let imageUrl = null;

imageInput.addEventListener('change', () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = URL.createObjectURL(file);
  preview.replaceChildren();
  const img = document.createElement('img');
  img.src = imageUrl;
  img.alt = 'Selected image preview';
  preview.append(img);
});

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
}

function renderPlan(plan) {
  planNode.innerHTML = plan.map(node => `<div class="card"><div class="row"><strong>${escapeHtml(node.task)}</strong><span class="pill">${escapeHtml(node.model)}</span></div><div class="subtle">${node.depends_on.length ? `after ${node.depends_on.map(escapeHtml).join(', ')}` : 'image + query'}</div></div>`).join('');
}

function renderOutputs(plan, outputs) {
  const cards = [];
  for (const node of plan) {
    const result = outputs[node.id];
    if (!result) continue;
    if (result.status !== 'ok') {
      cards.push(`<div class="card"><div class="row"><strong>${escapeHtml(node.task)}</strong><span class="pill error">${escapeHtml(result.status)}</span></div><p class="output">${escapeHtml(result.error || 'No output')}</p></div>`);
      continue;
    }
    const value = result.output;
    if (node.task === 'regions') {
      for (const [index, item] of value.entries()) {
        cards.push(`<div class="card"><div class="row"><strong>${escapeHtml(item.label)} · region ${index + 1}</strong><span class="pill">${Number(item.score).toFixed(3)}</span></div><p class="subtle">Box: ${item.box.map(v => Math.round(v)).join(', ')}</p><img class="mask" alt="SAM 3 predicted mask" src="data:image/png;base64,${item.mask_png_base64}"></div>`);
      }
      if (!value.length) cards.push(`<div class="card"><strong>regions</strong><p class="subtle">No matching region found.</p></div>`);
    } else if (node.task === 'depth') {
      cards.push(`<div class="card"><strong>Relative inverse depth</strong><p class="subtle">Relative ordering only; not metric distance.</p><img class="mask" alt="Relative depth map" src="data:image/png;base64,${value.depth_png_base64}"></div>`);
    } else if (node.task === 'ocr') {
      cards.push(`<div class="card"><strong>OCR${value.region ? ` · ${escapeHtml(value.region)}` : ''}</strong><p class="output">${escapeHtml(value.text || '(no text returned)')}</p></div>`);
    } else {
      cards.push(`<div class="card"><strong>${escapeHtml(node.task === 'synthesis' ? 'Answer' : 'Visual answer')}</strong><p class="output">${escapeHtml(value.answer || '')}</p></div>`);
    }
  }
  outputsNode.innerHTML = cards.length ? cards.join('') : '<p class="subtle">No outputs returned.</p>';
}

function renderTrace(trace) {
  traceNode.innerHTML = trace.map(row => `<div class="trace-row"><span>${escapeHtml(row.task)} · ${escapeHtml(row.status)}</span><span>${Number(row.duration_ms).toFixed(1)} ms</span></div>`).join('');
}

runButton.addEventListener('click', async () => {
  const file = imageInput.files?.[0];
  const query = queryInput.value.trim();
  if (!file || !query) {
    statusNode.textContent = 'Choose an image and enter a prompt.';
    return;
  }
  const form = new FormData();
  form.append('image', file);
  form.append('query', query);
  runButton.disabled = true;
  statusNode.textContent = 'Planning and running local models… first use may download weights.';
  try {
    const response = await fetch('/run', {method:'POST', body:form});
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
    renderPlan(body.plan);
    renderOutputs(body.plan, body.outputs);
    renderTrace(body.trace);
    const errors = body.trace.filter(item => item.status === 'error').length;
    statusNode.textContent = errors ? `Finished with ${errors} task error(s).` : 'Finished locally.';
  } catch (error) {
    statusNode.textContent = `Request failed: ${error.message}`;
  } finally {
    runButton.disabled = false;
  }
});
