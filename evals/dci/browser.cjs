// Exercise real uploads, layer selection, movement and SVG downloads in Chromium.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs/promises')
async function test(){
  const browser=await chromium.launch()
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900}})
    const errors=[]
    page.on('pageerror',e=>errors.push(e.message))
    await page.goto('http://127.0.0.1:8000/')
    const menu=async id=>{
      await page.click('#mainMenu summary')
      await page.click('#'+id)
    }
    await page.locator('#layers .layer').first().waitFor()
    await page.selectOption('#profile','compact')
    await menu('gridSample')
    const pass=page.locator('#layers .name').filter({hasText:'PASS'})
    await pass.nth(1).waitFor({timeout:300000})
    assert.equal(await pass.count(),2)
    await menu('gridOCR')
    await page.click('#dividers summary')
    await page.fill('#xcuts','240,230')
    assert.ok(await page.isDisabled('#extract'))
    await page.fill('#xcuts','220,510')
    await page.fill('#ycuts','117')
    assert.equal(await page.locator('#cells span').count(),6)
    await page.click('#extract')
    await page.locator('#busy').waitFor({state:'hidden',timeout:300000})
    const group=id=>page.locator('#art [data-grid-id="'+id+'"]')
    assert.equal(await group('r2c2').getAttribute('data-grid-bounds'),'220,117,510,257')
    const transform=id=>group(id).locator('g').first().getAttribute('transform')
    const before=await transform('r1c2'),other=await transform('r2c2')
    await pass.first().click()
    await page.keyboard.press('ArrowRight')
    assert.notEqual(await transform('r1c2'),before)
    assert.equal(await transform('r2c2'),other)
    for(let i=0;i<2;i++){
      await pass.nth(i).click()
      await page.click('#exports summary')
      const waiting=page.waitForEvent('download')
      await page.click('#partSVG')
      const download=await waiting
      const xml=await fs.readFile(await download.path(),'utf8')
      assert.equal(xml.match(/data-grid-id=/g).length,1)
      assert.ok(xml.includes('data-grid-id="r'+(i+1)+'c2"'))
      assert.ok(xml.includes('>PASS</text>'))
      console.log(download.suggestedFilename())
    }
    assert.deepEqual(errors,[])
  }finally{await browser.close()}
}
test().catch(err=>{console.error(err);process.exitCode=1})
