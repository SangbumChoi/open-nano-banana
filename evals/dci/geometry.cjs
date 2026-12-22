// Run against the same FastAPI server as the Studio video tests.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const path=require('node:path')
async function run(){
  const browser=await chromium.launch()
  try {
    for (const width of [1440,390]) {
      const page=await browser.newPage({viewport:{width,height:900}})
      const errors=[]
      page.on('pageerror',e=>errors.push(e.message))
      await page.goto(new URL('/geometry.html', process.argv[2]).href)
      await page.waitForSelector('#frame:visible',{timeout:20000})
      assert.equal(await page.locator('#seek').getAttribute('max'),'1309')
      const jump=async i=>{
        await page.locator('#seek').evaluate((el,n)=>{el.value=n;el.dispatchEvent(new Event('input'))},i)
        await page.waitForFunction(n=>!document.querySelector('video').seeking &&
          document.querySelector('#sample').textContent.startsWith(String(n+1)+' /'),i)
      }
      await jump(510)
      const capture=()=>page.locator('#frame').evaluate(c=>c.toDataURL())
      const shots=new Set()
      for(const v of ['0','2','3']){
        await page.selectOption('#view',v)
        shots.add(await capture())
      }
      assert.equal(shots.size,3)
      await page.locator('#blend').fill('35')
      assert(!shots.has(await capture()))
      await page.locator('#objects button').first().click()
      assert.match(await page.locator('#details').textContent(),/XYZ/)
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
      if(process.env.STUDIO_CAPTURE)await page.screenshot({path:path.join(process.env.STUDIO_CAPTURE,'geometry-'+width+'.png'),fullPage:true})
      await page.click('#next')
      await page.waitForFunction(()=>document.querySelector('#sample').textContent.startsWith('512 /'))
      await page.click('#play')
      await page.waitForFunction(()=>+document.querySelector('#seek').value>514)
      await page.click('#play')
      await jump(1309)
      await page.selectOption('#view','all')
      await page.click('#gallery')
      await page.waitForFunction(()=>document.querySelectorAll('#example option').length===17)
      for (const key of ['m1','d0','p0','pick','korean-street-food']) {
        await page.selectOption('#example',key)
        await page.waitForSelector('#layers canvas:nth-of-type(1)')
        assert.equal(await page.locator('#layers canvas').count(),4)
        assert(await page.locator('dialog').evaluate(d => d.scrollWidth <= d.clientWidth))
      }
      await page.keyboard.press('Escape')
      assert(!await page.locator('dialog').isVisible())
      assert.deepEqual(errors,[])
      await page.close()
      console.log('Geometry layers, blending, inspection, playback and seek passed',width)
    }
  } finally {await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
