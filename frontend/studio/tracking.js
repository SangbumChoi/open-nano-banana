const $=id=>document.getElementById(id)
const canvas=$('frame'),ctx=canvas.getContext('2d')
const colors=['#c2f57e','#55deff','#ffad73','#e59bff','#ff8399']
let scene,index=0,selected=null,timer,request=0
const controlIds=['seek','play','prev','next','boxes','paths','masks']
async function decode(data,format){
  const img=new Image()
  img.src='data:image/'+format+';base64,'+data
  await img.decode()
  return img
}
async function makeMask(item,color){
  const img=await decode(item.mask,'png')
  const tile=document.createElement('canvas')
  tile.width=img.width;tile.height=img.height
  const c=tile.getContext('2d')
  c.drawImage(img,0,0)
  const pixels=c.getImageData(0,0,img.width,img.height)
  const rgb=color.slice(1).match(/../g).map(n=>parseInt(n,16))
  for(let i=0;i<pixels.data.length;i+=4){
    pixels.data[i+3]=Math.round(pixels.data[i]*.45)
    pixels.data.set(rgb,i)
  }
  c.putImageData(pixels,0,0)
  return tile
}
function stop(){
  clearInterval(timer);timer=null
  $('play').textContent='Play'
}
function choose(id){
  selected=selected===id?null:id
  draw(index)
}
function draw(n){
  if(!scene)return
  index=Math.min(scene.frames.length-1,Math.max(0,n))
  const frame=scene.frames[index]
  $('counts').textContent=frame.items.length+' in frame · '+scene.ids.length+' unique IDs in clip'
  $('seek').value=index
  $('sample').textContent='Frame '+frame.index+' · '+scene.rate+' fps'
  $('clock').textContent=frame.time.toFixed(1)+' / '+scene.frames.at(-1).time.toFixed(1)+' s'
  ctx.drawImage(frame.photo,0,0,canvas.width,canvas.height)
  const scale=canvas.width/scene.width
  ctx.save()
  ctx.scale(scale,scale)
  ctx.lineWidth=scene.width/290
  for(const track of scene.ids){
    const {id,button,color}=track
    const item=frame.items.find(r=>r.id===id)
    button.setAttribute('aria-pressed',selected===id)
    button.querySelector('small').textContent=!item?'No observation':!item.box?'Point only':
      item.box[2]+' × '+item.box[3]+' px · '+item.area.toLocaleString()+' mask px'
    if(selected&&selected!==id)continue
    ctx.strokeStyle=color;ctx.fillStyle=color
    if(item?.box){
      const [x,y,w,h]=item.box
      if($('masks').checked)ctx.drawImage(item.tile,x,y)
      if($('boxes').checked)ctx.strokeRect(x,y,w,h)
    }
    if($('paths').checked){
      ctx.beginPath()
      let connected=false
      for(let j=0;j<=index;j++){
        const sample=scene.frames[j].items.find(r=>r.id===id)
        if(!sample){connected=false;continue}
        if(connected)ctx.lineTo(...sample.point)
        else ctx.moveTo(...sample.point)
        connected=true
      }
      ctx.stroke()
    }
    if(item){
      ctx.beginPath()
      ctx.arc(...item.point,scene.width/145,0,2*Math.PI)
      ctx.fill();ctx.strokeStyle='#101211';ctx.stroke()
      const size=scene.width/37
      const x=Math.min(scene.width-size,Math.max(size,item.point[0]+size))
      const y=Math.min(scene.height-size,Math.max(size,item.point[1]-size))
      ctx.beginPath()
      ctx.arc(x,y,size*.73,0,2*Math.PI)
      ctx.fillStyle=color;ctx.fill();ctx.stroke()
      ctx.fillStyle='#101211'
      ctx.font='bold '+size+'px system-ui'
      ctx.textAlign='center';ctx.textBaseline='middle'
      ctx.fillText(track.number,x,y)
    }
  }
  ctx.restore()
}
async function sequence(key){
  const offline=$('samples')
  if(offline){
    const samples=JSON.parse(offline.textContent)
    if(samples.local){
      $('clip').replaceChildren(new Option(samples.local.source.dataset,'local'))
      return samples.local
    }
    return samples[key]
  }
  const res=await fetch('/studio/tracks/'+key)
  if(!res.ok)throw Error((await res.json()).detail)
  return res.json()
}
async function load(){
  const version=++request
  stop();scene=null;selected=null
  $('objects').replaceChildren()
  canvas.hidden=true
  for(const key of controlIds)$(key).disabled=true
  for(const key of ['counts','detail','sample','clock','source','camera'])$(key).textContent=''
  $('status').textContent='Loading tracked frames…'
  try{
    const data=await sequence($('clip').value)
    const keys=[...new Set(data.frames.flatMap(f=>f.items.map(i=>i.id)))]
    data.ids=keys.map((id,i)=>({id,number:i+1,color:colors[i%colors.length]}))
    await Promise.all(data.frames.map(async f=>{
      f.photo=await decode(f.image,'jpeg')
      for(const item of f.items)if(item.mask)item.tile=await makeMask(item,data.ids.find(t=>t.id===item.id).color)
    }))
    if(version!==request)return
    scene=data
    canvas.width=scene.width*3;canvas.height=scene.height*3
    for(const track of data.ids){
      const b=document.createElement('button')
      track.button=b
      b.style.setProperty('--color',track.color)
      const label=data.targets[track.id.split('-')[0]].replace(/^the /,'')
      b.textContent='#'+track.number+'  '+label[0].toUpperCase()+label.slice(1)
      b.append(document.createElement('small'))
      b.onclick=()=>choose(track.id)
      $('objects').append(b)
    }
    $('source').textContent=data.source.dataset
    if(data.source.url)$('source').href=data.source.url
    else $('source').removeAttribute('href')
    $('camera').textContent=data.source.id==='local'?'Local video · SHA-256 '+data.source.sha256.slice(0,12):data.source.url.split('/videos/')[1]+' · '+data.source.license
    $('detail').textContent=data.frames.length+' sampled frames starting at '+data.frames[0].time.toFixed(2)+' s. Select an object to isolate its trail. Select it again to show all.'
    $('seek').max=data.frames.length-1
    $('status').textContent=''
    canvas.hidden=false
    for(const key of controlIds)$(key).disabled=false
    draw(0)
  }catch(e){if(version===request)$('status').textContent=e.message}
}
canvas.onclick=e=>{
  const rect=canvas.getBoundingClientRect()
  const x=(e.clientX-rect.left)*scene.width/rect.width,y=(e.clientY-rect.top)*scene.height/rect.height
  const hit=scene.frames[index].items.filter(t=>t.box&&x>=t.box[0]&&x<t.box[0]+t.box[2]&&y>=t.box[1]&&y<t.box[1]+t.box[3])
    .sort((a,b)=>a.area-b.area)[0]
  choose(hit?.id||null)
}
$('clip').onchange=load
$('play').onclick=()=>{
  if(timer)return stop()
  if(index===scene.frames.length-1)draw(0)
  $('play').textContent='Pause'
  timer=setInterval(()=>{
    draw(index+1)
    if(index===scene.frames.length-1)stop()
  },1000/scene.rate)
}
$('prev').onclick=()=>{stop();draw(index-1)}
$('next').onclick=()=>{stop();draw(index+1)}
$('seek').oninput=()=>{stop();draw(Number($('seek').value))}
for(const key of ['boxes','masks','paths'])$(key).onchange=()=>draw(index)
load()
