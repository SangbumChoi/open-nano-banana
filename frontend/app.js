const imageInput = document.querySelector('#image');
const queryInput = document.querySelector('#query');
const runButton = document.querySelector('#run');
const profileInput = document.querySelector('#profile');
const statusNode = document.querySelector('#status');
const preview = document.querySelector('#preview');
const planNode = document.querySelector('#plan');
const outputsNode = document.querySelector('#outputs');
const traceNode = document.querySelector('#trace');
let imageUrl = null;
let lastResult = null;
let lastImageFile = null;

imageInput.addEventListener('change', () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  lastResult = null; lastImageFile = null;
  outputsNode.replaceChildren(); planNode.replaceChildren(); traceNode.replaceChildren();
  statusNode.textContent = 'Image ready. Run a prompt for new outputs.';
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
        cards.push(`<div class="card"><div class="row"><strong>${escapeHtml(item.label)} · region ${index + 1}</strong><span class="pill">${item.score == null ? "VLM mask · unscored" : Number(item.score).toFixed(3)}</span></div><p class="subtle">Box: ${item.box.map(v => Math.round(v)).join(', ')}</p><img class="mask" alt="Predicted region mask" src="data:image/png;base64,${item.mask_png_base64}"><button type="button" class="export-layer" data-node="${escapeHtml(node.id)}" data-region="${index}">Download transparent PNG</button></div>`);
      }
      if (!value.length) cards.push(`<div class="card"><strong>regions</strong><p class="subtle">No matching region found.</p></div>`);
    } else if (node.task === 'depth') {
      cards.push(`<div class="card"><strong>Relative depth</strong><p class="subtle">Relative ordering only; not metric distance.</p><img class="mask" alt="Relative depth map" src="data:image/png;base64,${value.depth_png_base64}"></div>`);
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
  form.append('profile', profileInput.value);
  runButton.disabled = true;
  imageInput.disabled = true;
  profileInput.disabled = true;
  queryInput.disabled = true;
  outputsNode.replaceChildren();
  traceNode.replaceChildren();
  statusNode.textContent = 'Planning and running local models… first use may download weights.';
  try {
    const response = await fetch('/run', {method:'POST', body:form});
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
    lastResult = body; lastImageFile = file;
    renderPlan(body.plan);
    renderOutputs(body.plan, body.outputs);
    renderTrace(body.trace);
    const errors = body.trace.filter(item => item.status === 'error').length;
    statusNode.textContent = errors ? `Finished with ${errors} task error(s).` : 'Finished locally.';
  } catch (error) {
    statusNode.textContent = `Request failed: ${error.message}`;
  } finally {
    runButton.disabled = false;
    imageInput.disabled = false;
    profileInput.disabled = false;
    queryInput.disabled = false;
  }
});

async function showProfile() {
  try {
    const profiles = await (await fetch('/profiles')).json();
    const selected = profiles[profileInput.value];
    document.querySelector('#activeProfile').textContent = profileInput.value === 'samtok'
      ? `${selected.model} · ${selected.codec} · local 4bit VLM${selected.available ? '' : ' · weights not prepared yet'}`
      : `${selected.model} · SAM 3 · DA3 Small · ${selected.runtime_checkpoint}`;
  } catch {
    document.querySelector('#activeProfile').textContent = 'Local API unavailable.';
  }
}
profileInput.addEventListener('change', () => {
  lastResult = null; lastImageFile = null;
  planNode.replaceChildren(); outputsNode.replaceChildren(); traceNode.replaceChildren();
  statusNode.textContent = 'Profile changed. Run a prompt for new model outputs.';
  showProfile();
});
showProfile();

outputsNode.addEventListener('click', async event => {
  const button = event.target.closest('.export-layer');
  if (!button || !lastResult || !lastImageFile) return;
  button.disabled = true;
  let source;
  try {
    const row = lastResult.outputs[button.dataset.node].output[Number(button.dataset.region)];
    source = await createImageBitmap(lastImageFile);
    const mask = new Image();
    mask.src = 'data:image/png;base64,' + row.mask_png_base64;
    await mask.decode();
    const [width, height] = row.size;
    if (mask.naturalWidth !== width || mask.naturalHeight !== height) throw new Error('Mask dimensions do not match the source.');
    const canvas = document.createElement('canvas'); canvas.width = width; canvas.height = height;
    const context = canvas.getContext('2d', {willReadFrequently:true});
    context.drawImage(source, 0, 0, width, height);
    const pixels = context.getImageData(0, 0, width, height);
    context.clearRect(0, 0, width, height); context.drawImage(mask, 0, 0);
    const alpha = context.getImageData(0, 0, width, height);
    for (let i = 0; i < pixels.data.length; i += 4) pixels.data[i + 3] = Math.round(pixels.data[i + 3] * alpha.data[i] / 255);
    context.putImageData(pixels, 0, 0);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('The browser could not encode the layer.');
    const url = URL.createObjectURL(blob), link = document.createElement('a');
    link.href = url;
    link.download = (row.label.replace(/[^\p{L}\p{N}_-]+/gu, '-').slice(0, 60) || 'object') + '-layer.png';
    link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    statusNode.textContent = 'Exported the original object pixels with mask transparency.';
  } catch (error) { statusNode.textContent = 'Layer export failed: ' + error.message; }
  finally { source?.close(); button.disabled = false; }
});
