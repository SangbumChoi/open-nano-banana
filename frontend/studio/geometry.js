const $ = id => document.getElementById(id)
const video = $('video'), canvas = $('frame'), ctx = canvas.getContext('2d')
const view = $('view'), blend = $('blend'), seek = $('seek')
let data, index = 0, selection, currentIds = '', callback
function fail() {
  video.pause()
  $('status').textContent = 'Cannot load this comparison. Check the Studio assets and H.264 playback support.'
  for (const el of document.querySelectorAll('button, input, select')) el.disabled = true
}
function layer(num, opacity = 1) {
  const {x,y,w,h} = data.panes[num]
  ctx.globalAlpha = opacity
  ctx.drawImage(video,x,y,w,h,0,0,w,h)
  ctx.globalAlpha = 1
}
function inspect(row) {
  const key = row.items.map(o => o.id + ':' + o.kind).join(',')
  if (key !== currentIds) {
    currentIds = key
    $('objects').replaceChildren(...row.items.map(item => {
      const b = document.createElement('button')
      b.dataset.id = item.id
      b.textContent = '#' + item.id
      b.style.setProperty('--color', item.kind === 'observed' ? '#c2f57e' : '#55deff')
      b.onclick = () => {
        selection = selection === item.id ? undefined : item.id
        draw()
      }
      return b
    }))
  }
  for (const b of $('objects').children) b.setAttribute('aria-pressed', String(+b.dataset.id === selection))
  const o = row.items.find(o => o.id === selection)
  if (!o) {
    $('details').textContent = selection === undefined ? 'Select an ID to inspect its depth and direction.' : '#' + selection + ' is absent in this frame.'
    return
  }
  const g = o.geometry
  $('details').textContent = '#' + selection + ' · ' + o.kind + (g ?
    ' · Depth ' + g[0].toFixed(2) + ' · XYZ (' + g.slice(2,5).map(v => v.toFixed(2)).join(', ') + ')' :
    ' · No reliable geometry')
  const [x,y,w,h] = o.box
  const panes = view.value === 'all' ? data.panes.slice(1) : [{x:0,y:0,w:canvas.width,h:canvas.height}]
  ctx.strokeStyle = '#fff'
  ctx.lineWidth = 2
  for (const p of panes) ctx.strokeRect(p.x+x*p.w/448,p.y+y*p.h/800,w*p.w/448,h*p.h/800)
}
function draw() {
  if (!data || video.readyState < 2) return
  const all = view.value === 'all'
  const width = all ? video.videoWidth : data.panes[0].w
  if (canvas.width !== width) {
    canvas.width = width
    canvas.height = all ? video.videoHeight : data.panes[0].h
  }
  canvas.parentElement.classList.toggle('compare', all)
  blend.disabled = !(+view.value >= 2)
  $('percent').textContent = blend.value + '%'
  if (all) ctx.drawImage(video,0,0)
  else if (blend.disabled) layer(+view.value)
  else {
    layer(1)
    layer(+view.value, blend.value / 100)
  }
  const row = data.frames[index]
  seek.value = index
  $('sample').textContent = (index+1) + ' / ' + data.frames.length
  $('clock').textContent = row.time.toFixed(2) + ' s'
  $('counts').textContent = row.observed
  $('summary').textContent = 'Estimates excluded · ' + row.prior + ' before / ' + (row.items.length-row.observed) + ' after'
  inspect(row)
}
function sync(time) {
  index = Math.min(data.frames.length-1, Math.max(0, Math.floor(time * data.fps + .001)))
  draw()
}
function tick(_, info) {
  sync(info.mediaTime)
  if (!video.paused) callback = video.requestVideoFrameCallback(tick)
}
function jump(n) {
  video.pause()
  index = Math.max(0, Math.min(n, data.frames.length-1))
  video.currentTime = (index + .25) / data.fps
}
async function init() {
  const res = await fetch('/studio/geometry/timeline.json')
  if (!res.ok) throw Error('Missing timeline')
  data = await res.json()
  seek.max = data.frames.length-1
  video.onerror = fail
  video.onloadeddata = () => {
    if (Math.abs(video.duration * data.fps-data.frames.length) > 1) return fail()
    $('status').textContent = ''
    canvas.hidden = false
    for (const el of document.querySelectorAll('.transport button, #seek')) el.disabled = false
    draw()
  }
  video.onseeked = () => sync(video.currentTime)
  video.onplay = () => {
    $('play').textContent = 'Pause'
    if (video.requestVideoFrameCallback) callback = video.requestVideoFrameCallback(tick)
  }
  video.onpause = () => {
    if (callback !== undefined) video.cancelVideoFrameCallback(callback)
    $('play').textContent = 'Play'
  }
  if (!video.requestVideoFrameCallback) video.ontimeupdate = () => sync(video.currentTime)
  $('play').onclick = () => video.paused ? video.play().catch(fail) : video.pause()
  $('next').onclick = () => jump(index+1)
  $('prev').onclick = () => jump(index-1)
  seek.oninput = () => jump(+seek.value)
  view.onchange = blend.oninput = draw
  video.src = '/studio/geometry/geometry.mp4'
}
init().catch(fail)

const dialog = document.querySelector('dialog')
let gallery, previewVersion = 0
async function preview() {
  const version = ++previewVersion
  const entry = gallery[$('example').selectedIndex]
  const image = new Image()
  $('message').textContent = 'Loading layers…'
  $('layers').replaceChildren()
  $('credit').textContent = ''
  image.src = '/studio/geometry/' + encodeURIComponent(entry.key) + '.webp'
  try { await image.decode() } catch {
    if (version === previewVersion) $('message').textContent = 'This preview is unavailable.'
    return
  }
  if (version !== previewVersion) return
  const w = image.width / 4, h = image.height
  for (const [i,title] of ['RGB','DA3 Small','DA3 Large 1.1','Surface normals'].entries()) {
    const frame = document.createElement('figure')
    const label = document.createElement('figcaption')
    label.textContent = title
    const tile = document.createElement('canvas')
    tile.width = w
    tile.height = h
    tile.getContext('2d').drawImage(image,i*w,0,w,h,0,0,w,h)
    frame.append(label,tile)
    $('layers').append(frame)
  }
  $('message').textContent = (entry.frame === null ? '' : 'Source frame ' + entry.frame + ' · ') + 'Each depth map uses its own relative scale.'
  $('credit').href = entry.source
  $('credit').textContent = entry.credit
}
$('example').onchange = preview
$('close').onclick = () => dialog.close()
$('gallery').onclick = async () => {
  video.pause()
  dialog.showModal()
  if (!gallery) {
    const names = {m1:'Bottling line',p0:'Aerial traffic',d0:'Drone formation',pick:'Pick and place',matcha:'Matcha · wrist',top:'Matcha · overhead'}
    try {
      const res = await fetch('/studio/geometry/gallery.json')
      if (!res.ok) throw Error()
      gallery = await res.json()
      for (const {key} of gallery) $('example').add(new Option(names[key] || key.replaceAll('-',' '),key))
    } catch {
      $('message').textContent = 'Gallery unavailable.'
      return
    }
  }
  await preview()
}
