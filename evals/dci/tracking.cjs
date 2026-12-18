const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const path=require('node:path')
const dir=path.resolve(__dirname,'../../outputs/tracking')
async function check(){
  const browser=await chromium.launch()
  try{
    const page=await browser.newPage({viewport:{width:1280,height:850}})
    const errors=[]
    page.on('pageerror',e=>errors.push(e.message))
    await page.goto(process.argv[2]+'/tracking.html')
    for(const [name,last] of [['pick',12],['top',16],['matcha',8]]){
      if(name!=='pick')await page.selectOption('#clip',name)
      await page.waitForFunction(n=>document.querySelector('#seek').max===String(n)&&!document.querySelector('#seek').disabled,last)
      assert.equal(await page.locator('#objects button').count(),2)
      await page.click('#play')
      await page.waitForFunction(()=>Number(document.querySelector('#seek').value)>0)
      await page.click('#play')
      await page.locator('#seek').press('End')
      assert.equal(await page.inputValue('#seek'),String(last))
      await page.click('#prev')
      const canvas=page.locator('canvas')
      const hash=()=>canvas.evaluate(c=>c.toDataURL())
      const baseline=await hash()
      for(const id of ['boxes','masks','paths']){
        await page.click('#'+id)
        if(id!=='paths'||name!=='matcha')assert.ok(await hash()!==baseline,id+' overlay missing')
        await page.click('#'+id)
        assert.ok(await hash()===baseline)
      }
      await page.locator('#objects button').first().click()
      assert.ok(await hash()!==baseline)
      await page.locator('#objects button').first().click()
      await page.screenshot({path:path.join(dir,name+'.png')})
      await page.setViewportSize({width:390,height:844})
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
      await page.screenshot({path:path.join(dir,name+'-mobile.png'),fullPage:true})
      await page.setViewportSize({width:1280,height:850})
    }
    assert.deepEqual(errors,[])
    console.log('Playback, seeking, isolation, overlays and mobile layout passed')
  }finally{await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1})
