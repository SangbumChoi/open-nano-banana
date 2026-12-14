// Run the same serializer as Studio, then independently rasterize the output.
import {DOMImplementation, XMLSerializer} from '@xmldom/xmldom'
import {createCanvas} from '@napi-rs/canvas'
import {Resvg} from '@resvg/resvg-js'
import fs from 'node:fs'
import path from 'node:path'
const doc=new DOMImplementation().createDocument(null,'test',null)
globalThis.document={
  createElement:()=>createCanvas(1,1),
  createElementNS:(ns,name)=>{
    const node=doc.createElementNS(ns,name)
    node.append=child=>node.appendChild(child)
    return node
  }
}
globalThis.XMLSerializer=XMLSerializer
const {asSVG,sourceURL}=await import('../../frontend/studio/scene.js')
const [file,dir,idx]=process.argv.slice(2)
const scene=JSON.parse(fs.readFileSync(file,'utf8'))
scene.layers=scene.layers.map((row,i)=>{
  const [x,y,r,b]=row.box
  return {color:null,gray:false,...row,id:'layer'+i,x,y,asset:{src:sourceURL(row.png),w:r-x,h:b-y,text:row.text,color:row.color,weight:row.font_weight},
    weight:row.font_weight,font:'Arial',visible:true,scale:1,opacity:100,brightness:0,blur:0}
})
const target=scene.layers[Number(idx)]
async function render(name,vector=false){
  const xml=await asSVG(scene,vector).text()
  if(vector)fs.writeFileSync(path.join(dir,name+'.svg'),xml)
  const png=new Resvg(xml).render().asPng()
  fs.writeFileSync(path.join(dir,name+'.png'),png)
}
await render('base')
await render('layers',true)
if(target){
  const orig={...target}
  for(const [name,props] of Object.entries({
    tint:{color:'#126afa'},blur:{blur:5},hide:{visible:false},
    right:{x:orig.x+12},left:{x:orig.x-12},down:{y:orig.y+9},
  })){
    Object.assign(target,orig,props)
    await render(name)
  }
  Object.assign(target,orig)
  await render('reset')
}
for(const layer of scene.layers.filter(l=>l.grid)){
  const component=await asSVG(scene,true,layer.id).text()
  fs.writeFileSync(path.join(dir,layer.grid.id+'-'+layer.grid.line+'.svg'),component)
}
