// One SVG document drives the canvas and both export formats. UI chrome lives outside it.
const SVG='http://www.w3.org/2000/svg'
const INK='http://www.inkscape.org/namespaces/inkscape'
export function element(tag, attributes={}, content) {
  const el=document.createElementNS(SVG,tag)
  for (const [k,v] of Object.entries(attributes)) el.setAttribute(k,v)
  if (content !== undefined) el.textContent=content
  return el
}
export const sourceURL=png=>'data:image/png;base64,'+png
let nextID=1
export const newID=()=>'L'+nextID++
export const defaults={opacity:100,blur:0,brightness:0,color:null,gray:false,scale:1}
export async function prepare(row) {
  const [x,y,x2,y2]=row.box
  const name=row.name, kind=row.kind
  const asset={x,y,w:x2-x,h:y2-y,patch:row.patch && sourceURL(row.patch),color:row.color,
    text:row.text,weight:row.font_weight||700}
  if (row.png) {
    asset.src=sourceURL(row.png)
    if(kind==='object'){
      const im=new Image()
      im.src=asset.src
      await im.decode()
      const c=document.createElement('canvas')
      c.width=asset.w;c.height=asset.h
      const ctx=c.getContext('2d')
      ctx.drawImage(im,0,0)
      const data=ctx.getImageData(0,0,c.width,c.height).data
      asset.alpha=new Uint8Array(c.width*c.height)
      for(let i=0;i<asset.alpha.length;i++) asset.alpha[i]=data[i*4+3]
    }
  }
  return {...defaults,id:newID(),name,kind,grid:row.grid,asset,x,y,visible:true,text:row.text,
    color:row.color||null,weight:asset.weight,font:'Arial'}
}
export function bounds(l) {
  return [l.x,l.y,l.x+l.asset.w*l.scale,l.y+l.asset.h*l.scale]
}
export function hit(l,x,y) {
  const [, ,right,bottom]=bounds(l)
  if(!l.visible||!l.opacity||x<l.x||y<l.y||x>=right||y>=bottom) return false
  return !l.asset.alpha || l.asset.alpha[Math.floor((y-l.y)/l.scale)*l.asset.w+Math.floor((x-l.x)/l.scale)]>0
}
export function metadata(l) {
  const name=l.grid?l.grid.id+' line '+l.grid.line+' '+l.name:l.name
  return {id:l.id,name:name.slice(0,256),kind:l.kind,box:bounds(l),visible:l.visible,text:l.text}
}
const measure=document.createElement('canvas').getContext('2d')
function lettering(l) {
  const {w,h}=l.asset
  measure.font=l.weight+' 100px "'+l.font+'"'
  const metrics=measure.measureText(l.text||'H')
  const ascent=metrics.actualBoundingBoxAscent, descent=metrics.actualBoundingBoxDescent
  const size=100*h/Math.max(1,ascent+descent)
  return element('text',{x:0,y:ascent*size/100,fill:l.color,'font-family':l.font,
    'font-size':size,'font-weight':l.weight,textLength:w,lengthAdjust:'spacingAndGlyphs',
    'xml:space':'preserve'},l.text)
}
function adjustments(l,liveText) {
  const ink=l.kind==='text'&&!liveText&&l.color&&l.color!==l.asset.color
  const tint=l.kind!=='text'&&l.color
  if(!ink&&!l.blur&&!l.gray&&!tint&&!l.brightness) return null
  const f=element('filter',{id:'fx'+l.id,'color-interpolation-filters':'sRGB',x:'-10%',y:'-10%',width:'120%',height:'120%'})
  if(ink){
    f.append(element('feFlood',{'flood-color':l.color}))
    f.append(element('feComposite',{operator:'in',in2:'SourceAlpha'}))
  }
  if(l.gray||tint) {
    f.append(element('feColorMatrix',{type:'saturate',values:0}))
    if(tint) {
      const transfer=element('feComponentTransfer')
      ;['R','G','B'].forEach((k,i)=>{
        const value=parseInt(tint.slice(i*2+1,i*2+3),16)/255
        transfer.append(element('feFunc'+k,{type:'table',tableValues:'0 '+value+' 1'}))
      })
      f.append(transfer)
    }
  }
  if(l.brightness) {
    const transfer=element('feComponentTransfer')
    for(const k of 'RGB') transfer.append(element('feFunc'+k,
      {type:'linear',slope:1-Math.abs(l.brightness)/100,intercept:Math.max(l.brightness,0)/100}))
    f.append(transfer)
  }
  if(l.blur) {
    // Blur in premultiplied space, then restore the exact source silhouette.
    // Use the original layer underneath to avoid dark halos at the edges.
    f.append(element('feGaussianBlur',{stdDeviation:l.blur,edgeMode:'duplicate'}))
    f.append(element('feComposite',{operator:'atop',in2:'SourceGraphic'}))
  }
  return f
}
function bitmap(href,x,y,width,height){
  return element('image',{href,x,y,width,height,preserveAspectRatio:'none'})
}
export function renderLayer(l,vector=false,isolated=false) {
  const {asset:a}=l
  const root=element('g',{id:l.id,'data-name':l.name})
  root.setAttributeNS(INK,'inkscape:groupmode','layer')
  root.setAttributeNS(INK,'inkscape:label',l.grid?l.grid.id+'-'+l.grid.line+' '+l.name:l.name)
  if(l.grid){
    const {id,row,column,line,bounds,shape}=l.grid
    for(const [key,value] of Object.entries({id,row,column,line,bounds,shape}))root.setAttribute('data-grid-'+key,String(value))
  }
  root.append(element('title',{},l.name))
  if(a.patch&&!isolated) root.append(bitmap(a.patch,a.x,a.y,a.w,a.h))
  const group=element('g',{transform:'translate('+l.x+' '+l.y+') scale('+l.scale+')',opacity:l.opacity/100})
  if(!l.visible&&!isolated) group.setAttribute('display','none')
  const liveText=l.kind==='text'&&(vector||!a.src||l.text!==a.text||
     l.font!=='Arial'||l.weight!==a.weight)
  const content=liveText?lettering(l):bitmap(a.src,0,0,a.w,a.h)
  const fx=adjustments(l,liveText)
  if(fx){
    group.append(fx)
    content.setAttribute('filter','url(#fx'+l.id+')')
  }
  group.append(content)
  root.append(group)
  return root
}
export function documentSVG(scene,vector=false,only=null) {
  const svg=element('svg',{width:scene.width,height:scene.height,viewBox:'0 0 '+scene.width+' '+scene.height})
  svg.setAttributeNS('http://www.w3.org/2000/xmlns/','xmlns:inkscape',INK)
  for (const layer of [...scene.layers].reverse()) {
    if(!only||layer.id===only) svg.append(renderLayer(layer,vector,!!only))
  }
  return svg
}
export function asSVG(scene,vector,only){
  const xml=new XMLSerializer().serializeToString(documentSVG(scene,vector,only))
  return new Blob([xml],{type:'image/svg+xml;charset=utf-8'})
}
export async function asPNG(scene,only=null) {
  const url=URL.createObjectURL(asSVG(scene,false,only))
  try {
    const img=new Image()
    img.src=url
    await img.decode()
    const c=document.createElement('canvas')
    c.width=scene.width;c.height=scene.height
    c.getContext('2d').drawImage(img,0,0)
    const file=await new Promise(resolve=>c.toBlob(resolve,'image/png'))
    if(!file) throw Error('Could not encode this PNG.')
    return file
  } finally {URL.revokeObjectURL(url)}
}
