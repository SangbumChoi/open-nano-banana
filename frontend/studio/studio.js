import {icon} from './icons.js'
import {prepare, renderLayer, defaults, hit, metadata, asSVG, asPNG, newID} from './scene.js'

const $=id=>document.getElementById(id)
const viewport=$('viewport'), frame=$('frame'), art=$('art'), glass=$('glass')
let scene,selected,originalFile,originalURL,operation,gesture,hovered
let tool='select', zoom=1, panX=0, panY=0, factor=1
let past=[],future=[],transaction,revision=0,dirty=false
const current=()=>scene?.layers.find(l=>l.id===selected)
const editable=()=>scene&&!operation&&!frame.classList.contains('compare')
const message=text=>{
  $('retry').hidden=true
  $('message').textContent=text
  $('response').hidden=!text
}
function menusOff(){document.querySelectorAll('details.menu[open]').forEach(d=>d.open=false)}
document.addEventListener('click',e=>{
  document.querySelectorAll('details.menu[open]').forEach(d=>{if(!d.contains(e.target.closest('summary'))) d.open=false})
})
$('dismiss').onclick=()=>message('')
$('tips').onclick=$('help').onclick=()=>$('guide').showModal()
$('close').onclick=()=>$('guide').close()
for (const prompt of ['Make the can mint green','Blur the orange on the right by 12 px','Change the label to SUN','What does the label say?']){
  const b=document.createElement('button')
  b.textContent=prompt
  b.onclick=()=>{$('guide').close();$('query').value=prompt;$('query').focus()}
  $('examples').append(b)
}

// History snapshots share the immutable PNGs and hit maps, including duplicate layers.
function snapshot(){return {layers:scene.layers.map(l=>({...l})),selected}}
function remember(key) {
  if(key && transaction===key)return
  past.push(snapshot())
  if(past.length>40)past.shift()
  future=[]
  dirty=true
  transaction=key
  revision++
  updateTools()
}
function restore(from,to){
  if(!from.length||!editable())return
  transaction=null
  to.push(snapshot())
  const state=from.pop()
  scene.layers=state.layers
  selected=state.selected
  revision++
  message('')
  draw()
}
$('undo').onclick=()=>restore(past,future)
$('redo').onclick=()=>restore(future,past)
function updateTools(){
  $('undo').disabled=!editable()||!past.length
  $('redo').disabled=!editable()||!future.length
  $('run').disabled=!editable()
  $('gridOCR').disabled=!originalFile||!!operation
  $('partSVG').disabled=$('cut').disabled=!current()||!!operation
  $('svg').disabled=$('png').disabled=!scene||!!operation
  $('add').disabled=!editable()||scene.layers.length>=64
  $('reanalyze').disabled=!originalFile||!!operation
  $('profile').disabled=!!operation
  $('inspector').inert=$('layers').inert=!editable()
}
function select(id) {
  if(id!==selected) transaction=null
  selected=id
  document.querySelectorAll('.layer').forEach(row=>{
    const active=row.dataset.id===id
    row.classList.toggle('selected',active)
    row.firstElementChild.setAttribute('aria-pressed',active)
  })
  const l=current()
  $('scope').textContent=l?l.name+'  ×':''
  $('scope').title=l?'Clear selection · '+l.name:'Clear selection'
  $('scope').hidden=!l
  $('hint').hidden=!!l
  $('properties').hidden=!l
  if(l) inspector(l)
  updateTools()
  selectionBox()
}
$('scope').onclick=()=>select(null)
// Resolve layer edges once at native resolution before the browser scales
// the result. Independently downsampling touching SVG tiles creates hairlines.
const flat=document.createElement('img')
flat.alt='';flat.hidden=true
flat.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none'
art.after(flat)
let renderVersion=0, timer
function composite(){
  const version=++renderVersion
  flat.hidden=true
  clearTimeout(timer)
  if(!scene||gesture)return
  timer=setTimeout(async()=>{
    try{
      const blob=await asPNG(scene)
      if(version!==renderVersion)return
      const url=URL.createObjectURL(blob)
      try{
        flat.src=url
        await flat.decode()
        if(version===renderVersion)flat.hidden=false
      }finally{URL.revokeObjectURL(url)}
    }catch{ /* Keep the editable SVG visible if the preview is too large. */ }
  },100)
}
function refreshLayer(l) {
  const node=$(l.id)
  if(node) node.replaceWith(renderLayer(l))
  composite()
}
function draw(){
  noHover()
  art.replaceChildren(...[...scene.layers].reverse().map(l=>renderLayer(l)))
  layerList()
  select(selected)
  composite()
}
function layerList(){
  $('count').textContent=scene.layers.length
  const rows=scene.layers.map(l=>{
    const row=document.createElement('div')
    row.className='layer'+(l.visible?'':' muted')
    row.dataset.id=l.id
    const btn=document.createElement('button'),eye=document.createElement('button')
    const thumb=document.createElement('span'), label=document.createElement('span')
    thumb.className='thumb'
    if(l.kind==='text')thumb.innerHTML=icon('type')
    else {
      const img=new Image()
      img.src=l.asset.src;img.alt=''
      thumb.append(img)
    }
    label.className='name'
    label.textContent=(l.grid?l.grid.id.toUpperCase()+' / '+l.grid.line+' · ':'')+l.name
    btn.append(thumb,label)
    btn.title=l.name
    btn.onclick=()=>{setTool('select');select(l.id)}
    btn.ondblclick=()=>{if(l.kind==='text')editText()}
    eye.innerHTML=icon(l.visible?'eye':'hidden')
    eye.setAttribute('aria-label',eye.title=(l.visible?'Hide ':'Show ')+l.name)
    eye.onclick=()=>{remember();l.visible=!l.visible;draw()}
    row.onpointerenter=e=>{if(e.pointerType==='mouse'&&l.visible)highlight(l)}
    row.onpointerleave=noHover
    row.append(btn,eye)
    return row
  })
  $('layers').replaceChildren(...rows)
}
function place(el,l){
  Object.assign(el.style,{left:l.x*factor+'px',top:l.y*factor+'px',
    width:l.asset.w*l.scale*factor+'px',height:l.asset.h*l.scale*factor+'px'})
}
function selectionBox(){
  const l=current()
  $('outline').hidden=!l?.visible||l.kind==='background'
  if(!$('outline').hidden) place($('outline'),l)
}
function layout(){
  if(!scene)return
  const w=viewport.clientWidth,h=viewport.clientHeight
  const space=w<600?14:26
  factor=Math.max(.01,Math.min((w-2*space)/scene.width,(h-2*space)/scene.height))*zoom
  const fw=scene.width*factor,fh=scene.height*factor
  const clampPan=(x,max)=>Math.max(-max,Math.min(max,x))
  panX=clampPan(panX,Math.max(0,(fw+w)/2-50))
  panY=clampPan(panY,Math.max(0,(fh+h)/2-50))
  Object.assign(frame.style,{width:fw+'px',height:fh+'px',left:(w-fw)/2+panX+'px',top:(h-fh)/2+panY+'px'})
  $('zoom').textContent=Math.round(factor*100)+'%'
  selectionBox()
  noHover()
}
new ResizeObserver(layout).observe(viewport)
function magnify(amount){
  zoom=Math.min(6,Math.max(.5,zoom*amount))
  layout()
}
$('zoomIn').onclick=()=>magnify(1.25)
$('zoomOut').onclick=()=>magnify(.8)
$('fit').onclick=$('zoom').onclick=()=>{zoom=1;panX=panY=0;layout()}
function original(state){
  frame.classList.toggle('compare',state)
  $('original').setAttribute('aria-pressed',state)
  noHover()
  updateTools()
}
$('original').onclick=()=>{if(scene&&!operation)original(!frame.classList.contains('compare'))}
function setTool(value){
  noHover()
  tool=value
  viewport.dataset.tool=value
  document.querySelectorAll('button[data-tool]').forEach(b=>b.setAttribute('aria-pressed',value===b.dataset.tool))
}
for(const b of document.querySelectorAll('button[data-tool]')) b.onclick=()=>{original(false);setTool(b.dataset.tool)}
function noHover(){
  hovered=null
  glass.hidden=$('tag').hidden=true
  glass.style.maskImage=''
  viewport.style.cursor=''
}
function highlight(l,e){
  if(!editable()||!l||l.kind==='background')return noHover()
  if(hovered!==l.id){
    hovered=l.id
    glass.hidden=false
    glass.style.maskImage=l.kind==='object'?'url("'+l.asset.src+'")':'none'
    place(glass,l)
    $('tag').textContent=l.name
  }
  if(!e)return
  const box=glass.getBoundingClientRect(),v=viewport.getBoundingClientRect()
  glass.style.setProperty('--mx',e.clientX-box.left+'px')
  glass.style.setProperty('--my',e.clientY-box.top+'px')
  const tag=$('tag')
  tag.hidden=false
  tag.style.left=Math.max(2,Math.min(e.clientX-v.left+15,v.width-tag.offsetWidth-4))+'px'
  tag.style.top=Math.max(2,Math.min(e.clientY-v.top+17,v.height-tag.offsetHeight-4))+'px'
  viewport.style.cursor='grab'
}
function point(e) {
  const rect=frame.getBoundingClientRect()
  return [(e.clientX-rect.left)/factor,(e.clientY-rect.top)/factor]
}
function target(e){
  const [x,y]=point(e)
  if(x<0||y<0||x>=scene.width||y>=scene.height) return null
  return scene.layers.find(l=>hit(l,x,y))
}
viewport.onpointerleave=noHover
viewport.onpointerdown=e=>{
  if(!editable()||e.button||e.target.closest('#busy')||gesture)return
  noHover()
  const [x,y]=point(e)
  if(tool==='text'){
    if(x>=0&&y>=0&&x<scene.width&&y<scene.height)addText(x,y)
    return
  }
  const resize=e.target===$('handle')
  const l=resize?current():target(e)
  if(tool==='select'){
    select(l?.id)
    if(!l||l.kind==='background')return
  }
  viewport.setPointerCapture(e.pointerId)
  gesture={id:e.pointerId,mode:tool==='pan'?'pan':resize?'resize':'move',l,
    startX:e.clientX,startY:e.clientY,x:l?.x,y:l?.y,scale:l?.scale,panX,panY}
}
viewport.onpointermove=e=>{
  if(!scene)return
  const g=gesture
  if(!g){
    if(tool==='select'&&editable()&&e.pointerType!=='touch')highlight(target(e),e)
    return
  }
  if(g.id!==e.pointerId)return
  const dx=e.clientX-g.startX,dy=e.clientY-g.startY
  if(!g.started&&Math.hypot(dx,dy)<3)return
  if(!g.started){
    if(g.mode!=='pan'){
      remember()
      composite()
      // Keep printed labels attached during transforms while allowing a
      // separate text selection to reposition them independently.
      g.labels=scene.layers.filter(t=>t.kind==='text'&&g.l.kind==='object'&&
        hit(g.l,t.x+t.asset.w*t.scale/2,t.y+t.asset.h*t.scale/2))
        .map(t=>({t,x:t.x,y:t.y,scale:t.scale}))
      const front=[...g.labels.map(v=>v.t),g.l]
      scene.layers=[...front,...scene.layers.filter(l=>!front.includes(l))]
      draw()
    }
    viewport.classList.add('drag')
    g.started=true
  }
  if(g.mode==='pan'){
    panX=g.panX+dx;panY=g.panY+dy;layout()
  }else{
    const l=g.l
    if(g.mode==='move'){
      l.x=Math.round(g.x+dx/factor)
      l.y=Math.round(g.y+dy/factor)
    }else{
      const {w,h}=l.asset
      l.scale=Math.min(6,Math.max(.05,g.scale+(w*dx+h*dy)/factor/(w*w+h*h)))
    }
    for(const {t,x,y,scale} of g.labels){
      const ratio=l.scale/g.scale
      t.x=l.x+(x-g.x)*ratio
      t.y=l.y+(y-g.y)*ratio
      t.scale=scale*ratio
      $(t.id).lastElementChild.setAttribute('transform','translate('+t.x+' '+t.y+') scale('+t.scale+')')
    }
    $(l.id).lastElementChild.setAttribute('transform','translate('+l.x+' '+l.y+') scale('+l.scale+')')
    selectionBox()
  }
}
viewport.onlostpointercapture=viewport.onpointercancel=()=>{gesture=null;viewport.classList.remove('drag');composite()}
viewport.ondblclick=e=>{
  if(editable()&&target(e)?.kind==='text'){select(target(e).id);editText()}
}
function editText(){
  $('words').focus()
  $('words').select()
}
async function addText(x=scene.width/2,y=scene.height/2){
  if(!editable()||scene.layers.length>=64)return
  const w=scene.width*.29,h=Math.min(w*.2,scene.height*.2)
  const left=Math.max(0,Math.min(scene.width-w,x-w/2)),top=Math.max(0,Math.min(scene.height-h,y-h/2))
  const l=await prepare({kind:'text',name:'New text',text:'New text',color:'#ffffff',box:[left,top,left+w,top+h]})
  remember()
  scene.layers.unshift(l)
  selected=l.id
  setTool('select')
  draw()
  editText()
}
$('add').onclick=()=>addText()

const sliders=[
  ['opacity','Opacity',0,100,'%'],['brightness','Brightness',-100,100,'%'],['blur','Blur',0,40,' px']
]
for(const [key,title,min,max,unit] of sliders){
  const label=document.createElement('label')
  label.textContent=title
  const range=document.createElement('input')
  Object.assign(range,{type:'range',min,max,id:key})
  range.setAttribute('aria-label',title)
  const out=document.createElement('output')
  out.id=key+'Value'
  label.append(range,out)
  $('sliders').append(label)
  range.oninput=()=>adjust({[key]:Number(range.value)},key)
}
const colors=['#ff6862','#ffaf4d','#fbe470','#9ae873','#65dfd1','#739cfd','#bc8efa','#f38dc4']
for(const color of colors){
  const button=document.createElement('button')
  button.className='swatch'
  button.style.background=color
  button.title=color
  button.setAttribute('aria-label','Apply '+color)
  button.onclick=()=>adjust({color,gray:false})
  $('colors').append(button)
}
const picker=document.createElement('input')
picker.id='picker';picker.type='color';picker.title='Custom color'
$('colors').append(picker)
picker.oninput=()=>adjust({color:picker.value,gray:false},'picker')
$('hex').onchange=()=>{
  const code=$('hex').value.trim().replace(/^#/,'')
  if(/^[0-9a-f]{6}$/i.test(code))adjust({color:'#'+code,gray:false})
  else {inspector(current());message('Enter a six-digit hex color, such as #73C8FF.')}
}
$('hex').onkeydown=e=>{if(e.key==='Enter')e.target.blur()}
$('words').oninput=()=>adjust({text:$('words').value},'words')
$('bold').onclick=()=>adjust({weight:current().weight===700?400:700})
$('font').onchange=()=>adjust({font:$('font').value})
document.addEventListener('change',()=>transaction=null)
function inspector(l){
  const text=l.kind==='text',idx=scene.layers.indexOf(l)
  $('typography').hidden=!text
  if(text){
    if($('words').value!==l.text)$('words').value=l.text
    $('font').value=l.font
    $('bold').setAttribute('aria-pressed',l.weight===700)
  }
  $('colorLabel').textContent=text?'Text color':'Recolor'
  $('hex').value=l.color?.toUpperCase()||''
  picker.value=l.color||'#ffffff'
  Array.from($('colors').querySelectorAll('button')).forEach(b=>b.setAttribute('aria-pressed',l.color===b.title))
  for(const [key,,min,max,unit] of sliders){
    $(key).value=l[key]
    $(key).style.setProperty('--pct',(l[key]-min)*100/(max-min)+'%')
    $(key+'Value').textContent=l[key]+unit
  }
  $('forward').disabled=idx===0||l.kind==='background'
  $('back').disabled=idx>=scene.layers.length-2
  $('copy').disabled=scene.layers.length>=64||l.kind==='background'
  $('remove').disabled=l.kind==='background'
}
function change(l,props){
  Object.assign(l,props)
  if('text' in props)l.name=l.text.trim().slice(0,80)||'Text'
}
function adjust(props,key){
  const l=current()
  if(!l||!editable())return
  remember(key)
  change(l,props)
  refreshLayer(l)
  if('text' in props){
    const name=document.querySelector('.layer.selected .name')
    name.textContent=(l.grid?l.grid.id.toUpperCase()+' / '+l.grid.line+' · ':'')+l.name
    name.parentElement.title=l.name
    $('scope').textContent=l.name+'  ×'
  }
  inspector(l)
}
$('reset').onclick=()=>{
  const l=current(),a=l.asset
  remember()
  change(l,{...defaults,x:a.x,y:a.y,visible:true})
  if(l.kind==='text')change(l,{color:a.color,text:a.text,font:'Arial',weight:a.weight})
  draw()
}
function reorder(step){
  const idx=scene.layers.indexOf(current())
  remember()
  const [l]=scene.layers.splice(idx,1)
  scene.layers.splice(idx+step,0,l)
  draw()
}
$('forward').onclick=()=>reorder(-1)
$('back').onclick=()=>reorder(1)
function duplicate(l){
  const offset=Math.round(Math.min(scene.width,scene.height)*.04)
  const copy={...l,id:newID(),visible:true,name:l.name.slice(0,72)+' copy',
    asset:{...l.asset,patch:null},x:l.x+offset,y:l.y+offset}
  scene.layers.splice(scene.layers.indexOf(l),0,copy)
  selected=copy.id
}
$('copy').onclick=()=>{remember();duplicate(current());draw()}
$('remove').onclick=()=>{
  remember()
  scene.layers.splice(scene.layers.indexOf(current()),1)
  selected=null
  draw()
}
document.addEventListener('keydown',e=>{
  if($('gridDialog').open)return
  if(e.key==='Escape'){menusOff();message('');setTool('select');original(false);select(null);return}
  if(!editable()||e.target.matches('input,select,textarea')||$('guide').open)return
  const key=e.key.toLowerCase()
  if(e.metaKey||e.ctrlKey){
    if(!['z','y','d'].includes(key))return
    e.preventDefault()
    if(key==='d'){if(current())$('copy').click()}
    else $(e.shiftKey||key==='y'?'redo':'undo').click()
    return
  }
  if(['v','h','t'].includes(key)) setTool({v:'select',h:'pan',t:'text'}[key])
  if(key==='0')$('fit').click()
  const l=current()
  if(!l||l.kind==='background')return
  if(key==='delete'||key==='backspace')$('remove').click()
  if(key.startsWith('arrow')&&(!e.target.matches('button')||e.target.closest('#layers'))){
    e.preventDefault()
    remember('nudge')
    const dist=e.shiftKey?10:1
    l.x+=dist*((key==='arrowright')-(key==='arrowleft'))
    l.y+=dist*((key==='arrowdown')-(key==='arrowup'))
    refreshLayer(l)
    selectionBox()
  }
})
function begin(phase){
  operation?.abort()
  operation=new AbortController()
  noHover()
  message('')
  $('busy').hidden=false
  $('phase').textContent=phase
  updateTools()
  return operation
}
function end(op){
  if(op!==operation)return
  operation=null
  $('pending').hidden=true
  $('busy').hidden=true
  updateTools()
}
$('cancel').onclick=()=>{operation?.abort();end(operation);message('Canceled. Any running local inference will finish in the background.')}
async function request(path,form,op){
  const opts={signal:op.signal}
  if(form)Object.assign(opts,{method:'POST',body:form})
  const response=await fetch('/studio/'+path,opts)
  if(!response.ok){
    const problem=await response.json().catch(()=>({}))
    throw Error(typeof problem.detail==='string'?problem.detail:'Could not process the image ('+response.status+').')
  }
  return response.json()
}
function previewGrid(){
  const rows=Number($('rows').value),cols=Number($('columns').value)
  const valid=rows>0&&cols>0&&Number.isInteger(rows)&&Number.isInteger(cols)&&rows*cols<=36
  $('extract').disabled=!valid
  $('gridNote').textContent=valid?rows*cols+' cells · Read left to right, then top to bottom. Blank cells keep their position.':'Choose up to 36 cells.'
  const boxes=$('cells')
  boxes.replaceChildren()
  if(!valid)return
  function tracks(input,n,size){
    const equal=Array.from({length:n-1},(_,i)=>Math.floor((i+1)*size/n))
    input.placeholder=equal.join(', ')||'None'
    const values=input.value.trim()?input.value.split(',').map(Number):equal
    const edges=[0,...values,size]
    if(values.length!==n-1||values.some(v=>!Number.isInteger(v))||
       edges.slice(1).some((v,i)=>v<=edges[i]))return null
    return edges.slice(1).map((v,i)=>(v-edges[i])+'fr').join(' ')
  }
  const xs=tracks($('xcuts'),cols,scene.width),ys=tracks($('ycuts'),rows,scene.height)
  if(!xs||!ys){
    $('extract').disabled=true
    $('gridNote').textContent='Use '+(cols-1)+' increasing x positions inside '+scene.width+' px and '+(rows-1)+' y positions inside '+scene.height+' px.'
    return
  }
  boxes.style.gridTemplateColumns=xs
  boxes.style.gridTemplateRows=ys
  for(let i=0;i<rows*cols;i++){
    const el=document.createElement('span')
    el.textContent='R'+(1+Math.floor(i/cols))+'C'+(1+i%cols)
    boxes.append(el)
  }
}
$('xcuts').oninput=$('ycuts').oninput=previewGrid
$('rows').oninput=$('columns').oninput=previewGrid
$('gridOCR').onclick=()=>{
  $('xcuts').value=$('ycuts').value=''
  $('gridPhoto').src=originalURL
  previewGrid()
  $('gridDialog').showModal()
}
$('closeGrid').onclick=()=>$('gridDialog').close()
$('gridForm').onsubmit=e=>{
  e.preventDefault()
  $('gridDialog').close()
  openScene(originalFile,{rows:$('rows').value,columns:$('columns').value,xcuts:$('xcuts').value,ycuts:$('ycuts').value})
}
async function openScene(file=null,grid=null){
  if(dirty&&!confirm('Replace this scene and its unsaved edits?'))return
  const example=!file&&!grid
  const op=begin(grid?'Reading text by cell locally…':example?'Opening sample…':'Finding objects and printed text locally…')
  const form=new FormData()
  let tempURL
  try{
    if(!file){
      const blob=await (await fetch(grid?'/studio/grid.png':'/studio/citrus.png',{signal:op.signal})).blob()
      file=new File([blob],grid?'Inspection labels.png':'Citrus splash.png',{type:blob.type})
    }
    tempURL=URL.createObjectURL(file)
    const preview=new Image()
    preview.src=tempURL
    await preview.decode()
    op.signal.throwIfAborted()
    if(scene){
      $('pending').src=tempURL
      $('pending').hidden=false
    }else{
      $('before').src=tempURL
      frame.classList.add('compare')
      const w=viewport.clientWidth-30,h=viewport.clientHeight-30
      const scale=Math.min(w/preview.width,h/preview.height)
      Object.assign(frame.style,{width:preview.width*scale+'px',height:preview.height*scale+'px',
        left:(viewport.clientWidth-preview.width*scale)/2+'px',top:(viewport.clientHeight-preview.height*scale)/2+'px'})
    }
    form.append('image',file)
    form.append('profile',$('profile').value)
    if(grid)for(const [key,value] of Object.entries(grid))form.append(key,value)
    const data=await request(example?'example':grid?'grid':'import',example?null:form,op)
    const layers=await Promise.all(data.layers.map(prepare))
    op.signal.throwIfAborted()
    scene={width:data.width,height:data.height,layers}
    originalFile=file
    if(originalURL)URL.revokeObjectURL(originalURL)
    originalURL=tempURL
    tempURL=null
    $('before').src=originalURL
    $('filename').value=file.name.replace(/\.[^.]+$/,'')
    $('dimensions').textContent=data.width+' × '+data.height+' px'
    art.setAttribute('viewBox','0 0 '+data.width+' '+data.height)
    past=[];future=[];dirty=false;transaction=null;revision++
    selected=(layers.find(l=>l.kind==='object')||layers[0]).id
    $('query').value=''
    original(false)
    setTool('select')
    $('fit').click()
    draw()
    $('layers').scrollTop=0
    message([...(grid?['Extracted '+(layers.length-1)+' lines across '+data.cells.length+' cells.']:[]),...data.warnings].join(' '))
  }catch(err){
    if(!op.signal.aborted)message(err.message||'Could not load image.')
  }finally{
    if(tempURL)URL.revokeObjectURL(tempURL)
    end(op)
  }
}
$('open').onclick=()=>$('image').click()
$('image').onchange=e=>{
  const file=e.target.files[0]
  if(file)openScene(file)
  e.target.value=''
}
$('gridSample').onclick=()=>openScene(null,{rows:2,columns:3})
$('example').onclick=()=>openScene()
$('reanalyze').onclick=()=>openScene(originalFile)
document.addEventListener('dragover',e=>{e.preventDefault();document.body.classList.add('dropping')})
document.addEventListener('dragleave',e=>{if(!e.relatedTarget)document.body.classList.remove('dropping')})
document.addEventListener('drop',e=>{
  e.preventDefault()
  document.body.classList.remove('dropping')
  const file=e.dataTransfer.files[0]
  if(file)openScene(file)
})
document.addEventListener('paste',e=>{
  const file=e.clipboardData.files[0]
  if(file?.type.startsWith('image/')){e.preventDefault();openScene(file)}
})

async function applyDecision(result,op) {
  const {action,answer,layers,ids}=result
  if(['answer','unsupported'].includes(action)){message(answer);return}
  const found=await Promise.all(layers.map(prepare))
  op.signal.throwIfAborted()
  const targets=found.length?found:scene.layers.filter(l=>ids.includes(l.id))
  if(!targets.length)throw Error('No matching layer. Try a different description.')
  if(scene.layers.length+found.length+(action==='duplicate'?targets.length:0)>64)throw Error('This scene is full. Remove a layer and try again.')
  if(action==='duplicate'&&targets.some(l=>l.kind==='background'))throw Error('Select an object or text layer to duplicate.')
  if(found.length||action!=='select')remember()
  scene.layers.unshift(...found)
  selected=targets[0].id
  for(const l of targets){
    if(action==='duplicate')duplicate(l)
    else if(action==='hide'||action==='show')l.visible=action==='show'
    else if(action==='recolor')change(l,{color:result.color,gray:false})
    else if(action==='text')change(l,{text:result.text})
    else if(action==='grayscale')change(l,{gray:true,...(l.kind==='text'?{}:{color:null})})
    else if(['opacity','blur','brightness'].includes(action))change(l,{[action]:result.value})
  }
  draw()
  setTool('select')
  const labels=targets.map(l=>l.name).join(', ')
  message(answer||({select:'Selected',duplicate:'Duplicated',hide:'Hid',show:'Revealed',recolor:'Recolored',
    text:'Updated',grayscale:'Desaturated',blur:'Blurred',brightness:'Adjusted brightness on',opacity:'Adjusted opacity on'}[action])+' '+labels+'.')
}
$('composer').onsubmit=async e=>{
  e.preventDefault()
  const query=$('query').value.trim()
  if(!editable())return
  if(!query){$('guide').showModal();return}
  const op=begin('Reading the scene with '+$('profile').selectedOptions[0].text+'…')
  try{
    const form=new FormData()
    form.append('profile',$('profile').value)
    form.append('query',query)
    if(selected)form.append('selected',selected)
    form.append('layers',JSON.stringify(scene.layers.map(metadata)))
    form.append('image',await asPNG(scene),'scene.png')
    const result=await request('query',form,op)
    await applyDecision(result,op)
    if(query===$('query').value.trim()&&result.action!=='unsupported')$('query').value=''
  }catch(err){if(!op.signal.aborted)message(err.message)}
  finally{end(op)}
}
for (const b of document.querySelectorAll('[data-export]')){
  b.onclick=async()=>{
    const type=b.dataset.export
    const filename=$('filename').value.trim()||'Studio'
    const vector=type==='svg'||type==='part'
    const name=(type==='layer'||type==='part')?filename+'-'+(current().grid?current().grid.id+'-'+current().grid.line+'-':'')+current().name:filename
    const version=revision
    try{
      const blob=vector?asSVG(scene,true,type==='part'?selected:null):await asPNG(scene,type==='layer'?selected:null)
      const url=URL.createObjectURL(blob)
      const a=document.createElement('a')
      a.download=name.replace(/[^\p{L}\p{N}_. -]/gu,'_')+'.'+(vector?'svg':'png')
      a.href=url
      $('retry').href=url
      $('retry').download=a.download
      a.click()
      setTimeout(()=>{URL.revokeObjectURL(url);if($('retry').href===url)$('retry').hidden=true},120000)
      if(type==='svg'&&version===revision)dirty=false
      message(type==='svg'?'Exported editable SVG text and embedded photo layers.':'Exported '+a.download)
      $('retry').hidden=false
    }catch(err){message('Export failed. '+err.message)}
  }
}
$('profile').onchange=()=>message('New prompts and imports use '+$('profile').selectedOptions[0].text+'. Choose Detect layers again in the Studio menu to rebuild this image.')
async function profiles(){
  try{
    const data=await (await fetch('/profiles')).json()
    if(!data.samtok.available){
      $('profile').value='compact'
      $('profile').options[0].disabled=true
      $('profile').options[0].text='SAMTok · not installed'
    }
  }catch{message('Local models unavailable. Check the Studio server.')}
}
profiles()
openScene()
