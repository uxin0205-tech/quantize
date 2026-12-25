// Headless check of the exported local viewer at desktop and phone widths.
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const {spawn} = require('node:child_process')
const tag = process.argv[2]
assert(['s16','m04','inputs','deployment','atlas'].includes(tag))
const html=path.resolve(process.argv[3]||'docs',tag==='atlas'?'m04-atlas.html':tag==='deployment'?'m04-deployment.html':tag==='inputs'?'m04-activation.html':tag+'-adaptive.html')
const load=pathToFileURL(html).href
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'int-view-'))
const profile=path.join(tmp,'profile')
const p=spawn('google-chrome',[
 '--headless','--disable-gpu','--no-default-browser-check','--no-first-run',
 '--disable-background-networking','--disable-component-update','--disable-sync',
 '--disable-extensions','--disable-breakpad','--remote-debugging-pipe','--user-data-dir='+profile,'about:blank'
],{stdio:['ignore','ignore','pipe','pipe','pipe']})
let id=0, buffer='',err=''
const pending=new Map(),exceptions=[]
p.stderr.on('data',s=>{err=(err+s).slice(-1400)})
p.on('exit',()=>{
 for(const {reject} of pending.values())reject(new Error(err||'browser closed early'))
 // Only the randomly generated throwaway browser profile is disposable.
 if(fs.existsSync(profile))fs.rmSync(profile,{force:true,recursive:true,maxRetries:3})
})
p.stdio[4].setEncoding('utf8')
p.stdio[4].on('data',chunk=>{
 const parts=(buffer+chunk).split('\0')
 buffer=parts.pop()
 for(const part of parts){
  const msg=JSON.parse(part)
  if(msg.method==='Runtime.exceptionThrown')exceptions.push(msg.params.exceptionDetails)
  if(pending.has(msg.id)){
   const {resolve,reject}=pending.get(msg.id)
   pending.delete(msg.id)
   if(msg.error)reject(new Error(msg.error.message))
   else resolve(msg.result)
  }
 }
})
const call=(method,params={},sessionId)=>new Promise((resolve,reject)=>{
 pending.set(++id,{resolve,reject})
 p.stdio[3].write(JSON.stringify({id,method,params,sessionId})+'\0')
})
async function check(){
 const {targetId}=await call('Target.createTarget',{url:'about:blank'})
 const {sessionId}=await call('Target.attachToTarget',{targetId,flatten:true})
 const run=(method,params)=>call(method,params,sessionId)
 await run('Page.enable')
 await run('Runtime.enable')
 const execute=async expression=>{
  const out=await run('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})
  if(out.exceptionDetails)throw new Error(JSON.stringify(out.exceptionDetails))
  return out.result.value
 }
 for(const [width,height] of [[1280,940],[390,844]]){
  await run('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false})
  await run('Page.navigate',{url:load+'?view='+width})
  await execute(`new Promise(resolve=>{if(document.readyState==='complete')resolve();else window.addEventListener('load',()=>resolve(),{once:true})})`)
  const dims=await execute(`(async()=>{await document.fonts.ready; return [document.documentElement.scrollWidth,window.innerWidth,document.querySelectorAll('#results tbody tr').length,document.querySelectorAll('#plot circle').length,document.querySelectorAll('.card').length]})()`)
  assert(dims[0]<=dims[1]+1&&dims[2]>=3&&dims[3]>0&&dims[4]===({inputs:6,m04:4,s16:3,deployment:0,atlas:0})[tag],JSON.stringify(dims)+JSON.stringify(exceptions))
  const {data}=await run('Page.captureScreenshot',{format:'png'})
  fs.writeFileSync(path.join(tmp,tag+width+'.png'),Buffer.from(data,'base64'))
  const checks=await execute(`(()=>{
   const pick=(name,val)=>{const control=document.getElementById(name);control.value=val;control.dispatchEvent(new Event(control.tagName==='SELECT'&&name!=='one'?'change':'input'))}
   const n=()=>document.querySelectorAll('#results tbody tr').length
   const list=JSON.parse(document.getElementById('data').textContent)
   if(list.zones&&list.matrices&&list.checks){
     const el=id=>document.getElementById(id)
     const check=(ok,reason)=>{if(!ok)throw Error(reason)}
     for(const r of list.rules){
       pick('rule',r)
       const target=list.winners[r]
       check(model.key===target.key&&model.bytes===target.bytes&&model.loss===target.scaled_loss,r)
       check(el('cmd').textContent.endsWith('atlas_export '+target.key+' --budget 6000000 --dev'),'standalone command')
       check(el('count').textContent.includes(list.eligible.toLocaleString('en-US')),'budget count')
     }
     for(const [cap,exclude,pins,n,sol] of list.checks)for(const rule of list.rules){
       const ans=choose(cap,rule,pins,exclude)
       const [q,c,k]=sol[rule]
       check(ans.n===n&&ans.winner?.key===k&&ans.winner.loss===q&&ans.winner.bytes===c,JSON.stringify({cap,rule,ans,q,c,k,n}))
     }
     for(const [i,z] of list.zones.entries()){
       el('zone'+i).click()
       check(n()===Object.keys(list.choices[z]).length,'regional count')
       const layer=el('layer').options[1].value
       pick('layer',layer)
       const name=list.matrices[layer].name
       check(el('matrixTitle').textContent===name&&document.querySelectorAll('#plot rect').length===35,name)
       check(document.documentElement.scrollWidth<=window.innerWidth+1,'layer layout')
     }
     check(el('changeBack').options.length===15,'factorial candidates')
     el('changeBack').value='e3'
     el('changeEnd').value='w7'
     el('cross').click()
     check(model.key===list.winners.Dg.key&&n()===81,'readout comparison')
     el('showlsq4').click()
     check(el('key').textContent==='lsq4_lsq4_lsq4_w8'&&el('dev').textContent==='74.098','LSQ')
     el('skip').click()
     check(!el('empty').hidden&&el('answer').hidden,'exclude known')
     el('reset').click()
     pick('budget',1000)
     check(!el('empty').hidden&&el('answer').hidden,'infeasible')
     el('reset').click()
     el('showw8').click()
     check(el('proxy').textContent==='0.0000%'&&model.bytes===list.base,'W8')
     el('zone1').click()
     document.querySelector('#results button[data-pin="t4"]').click()
     check(model.key==='w8_t4_w8_w8'&&el('pin1').value==='t4','fixed choice')
     return true
   }
   if(list.bounds){
     const $=id=>document.getElementById(id)
     const set=(id,value)=>{const field=$(id);field.value=value;field.dispatchEvent(new Event(field.tagName==='SELECT'?'change':'input'))}
     const rows=list.rows
     const a=rows.find(r=>r.id===$('one').value)
     if(n()!==rows.length||list.bounds.AP.length!==n()*(n()-1)/2||!$('cmd').textContent.includes(a.command))return false
     if(!$('bands').textContent.includes(Math.abs(a.AP-rows[0].AP).toFixed(3)))return false
     $('swap').click()
     if($('two').value!==a.id||$('one').value!==rows[0].id)return false
     $('w8').click()
     if($('two').value!==rows[0].id||!$('same').textContent.includes('相同'))return false
     set('cap','0.5')
     if(n()!==0||$('zero').hidden)return false
     $('reset').click()
     set('cap','5')
     if(n()!==rows.filter(r=>r.bytes<=5e6).length)return false
     $('reset').click()
     $('risk').open=true
     set('apLoss','0.7')
     set('pckLoss','0.5')
     if(n()!==rows.filter(r=>r.AP_loss_upper<=.7&&r.test_loss_upper<=.5).length||!$('riskState').textContent)return false
     set('fileCap','9')
     if(n()!==rows.filter(r=>r.AP_loss_upper<=.7&&r.test_loss_upper<=.5&&r.stream_bytes<=9e6).length)return false
     if(document.documentElement.scrollWidth>window.innerWidth+1)return false
     $('reset').click()
     if(n()!==rows.length||$('riskState').textContent)return false
     $('risk').open=false
     set('limit','19')
     if(n()!==rows.filter(r=>r.boundary<=19e6).length)return false
     $('reset').click()
     set('q','range8')
     if(n()!==1)return false
     $('reset').click()
     set('group','inputs')
     const act=rows.filter(r=>r.group==='inputs')
     if(n()!==act.length)return false
     set('x','operand')
     set('y','test')
     const first=document.querySelector('#plot .point')
     first.dispatchEvent(new MouseEvent('click',{bubbles:true}))
     if($('one').value!==rows[Number(first.dataset.i)].id)return false
     const best=act.filter(a=>!act.some(b=>b.operand<=a.operand&&b.test>=a.test&&(a.operand!==b.operand||a.test!==b.test)))
     $('front').click()
     if(n()!==best.length)return false
     $('reset').click()
     set('width','5447')
     if(n()!==rows.filter(r=>r.widths==='5447').length)return false
     $('reset').click()
     for(const btn of document.querySelectorAll('#presets button')){
       btn.click()
       if(n()===0||document.documentElement.scrollWidth>window.innerWidth+1||!$('cmd').textContent.includes('--verify'))return false
     }
     $('reset').click()
     for(const k of ['bytes','p95','widths','name'])document.querySelector('#results button[data-k="'+k+'"]').click()
     const b=document.querySelector('#results [data-b]')
     b.click()
     if($('two').value!==rows[+b.dataset.b].id)return false
     if(!list.preview&&(!rows.every(d=>d.resident>0&&d.ms1>0&&d.ms8>0)||rows.length!==132))return false
     if(!list.preview){
       const profiles=new Set()
       for(const r of rows){
         $('one').value=r.id
         $('one').dispatchEvent(new Event('change'))
         if(!(r.archive_bytes>0)||!$('zipSize').textContent.includes(r.archive_bytes.toLocaleString('en-US'))||!/^[a-f0-9]{64}$/.test(r.archive_sha256))return false
         if($('single').hidden||!r.stream_profile||!$('exportCmd').textContent.includes('--profile '+r.stream_profile+' --out ')||!$('singleCmd').textContent.includes('m04-library/stream_infer.py'))return false
         if(r.stream_profile){
           if(!$('singleCmd').textContent.endsWith('--profile '+r.stream_profile)||!(r.stream_bytes>0))return false
           profiles.add(r.stream_profile)
         }
       }
       if(profiles.size!==123)return false
       for(const metric of ['archive_bytes','stream_bytes']){
         $('x').value=metric
         $('x').dispatchEvent(new Event('change'))
         if($('x').value!==metric||document.documentElement.scrollWidth>window.innerWidth+1)return false
       }
       $('x').value='bytes'
       $('reset').click()
     }
     return n()===rows.length&&document.documentElement.scrollWidth<=window.innerWidth+1
   }
   if(n()!==Object.keys(list.formal).length)return false
   if(list.factorial){
    const get=x=>document.getElementById(x)
    const txt=x=>get(x).textContent
    const ev=(id,val)=>{get(id).value=val;get(id).dispatchEvent(new Event(get(id).tagName==='SELECT'?'change':'input'))}
    if(!txt('detail').includes(list.formal[list.choices.compact].AP.toFixed(3)))return false
    get('peer').click()
    if(!txt('detail').includes(list.formal[list.controls.compact].AP.toFixed(3)))return false
    get('development').click()
    if(n()!==list.counts.distinct[0])return false
    ev('zone','ss2d')
    ev('bits','6')
    if(n()!==Object.values(list.development).filter(r=>r.ss2d.endsWith('6')).length)return false
    ev('cap','0.1')
    if(n()!==0||!txt('detail').includes('沒有符合條件'))return false
    get('reset').click()
    ev('q','g8')
    if(!n()||n()>=list.counts.distinct[0])return false
    ev('order','size')
    document.querySelector('#plot circle').dispatchEvent(new Event('click',{bubbles:true}))
    get('holdout').click()
    if(n()!==list.counts.distinct[1])return false
    get('formal').click()
    const choice=list.choices.range8
    document.querySelector('#cards button[data-ref="'+choice+'"]').click()
    if(!txt('detail').includes(list.formal[choice].AP.toFixed(3)))return false
    ev('kind','aug')
    ev('ratio','close')
    ev('method','near6')
    const s=list.stats.aug.ss2d.close.methods
    if(!txt('strata').includes((100-100*s.near6.loss/s.std6.loss).toFixed(2)))return false
    ev('refit','1')
    if(!txt('interaction').includes(list.paired.interactions.unit_by_peak_refit1.delta.toFixed(3)))return false
    if(document.querySelectorAll('#extra tbody tr').length!==Object.keys(list.profiles).length)return false
    const transfer=list.transfer.range8
    if(!txt('extra').includes(transfer.delta_control.toFixed(3)))return false
    ev('anchor','W8')
    if(!txt('extra').includes(transfer.delta_W8.toFixed(3))||!txt('extra').includes(transfer.arm_p95_W8.toFixed(3)))return false
    get('timing').open=true
    return document.querySelectorAll('#speed tbody tr').length===Object.keys(list.benchmark.models).length&&document.documentElement.scrollWidth<=window.innerWidth+1
   }
   document.getElementById('peer').click()
   if(document.getElementById('b').value!==list.controls.compact)return false
   if(list.tag==='m04'){
    if(document.getElementById('interval').hidden||document.getElementById('other').hidden)return false
    if(document.querySelectorAll('#transfer tbody tr').length!==Object.keys(list.video).length)return false
    const guides=()=>document.querySelectorAll('#skeleton line').length===24
    if(!guides()||!document.getElementById('exampleTable').textContent.includes('PCK'))return false
    pick('situation','p95')
    if(!document.getElementById('exampleMeta').textContent.includes(list.examples.test[list.chosen.compact].p95.person))return false
    pick('external','video')
    if(!document.getElementById('otherNote').textContent.includes('1,207'))return false
    pick('lens',list.chosen.small)
    pick('situation','max')
    if(!guides()||document.getElementById('exampleTable').textContent.includes('PCK'))return false
    if(!document.getElementById('exampleResult').textContent.includes(list.examples.video[list.chosen.small].max.pixels.toFixed(2)))return false
    pick('external','val')
    pick('group','close')
    if(!document.getElementById('otherNote').textContent.includes(list.crowd.val.close.points.toLocaleString('en-US')))return false
    pick('a',list.chosen.small)
    document.getElementById('peer').click()
    if(document.getElementById('b').value!==list.controls.small)return false
    if(document.documentElement.scrollWidth>window.innerWidth+1)return false
   }
   document.getElementById('development').click()
   if(n()!==Object.keys(list.development).length)return false
   if(list.tag==='m04'&&!document.getElementById('example').hidden)return false
   pick('one','1')
   if(n()<1||n()>=Object.keys(list.development).length)return false
   pick('q','noSuchModel')
   if(n()!==0)return false
   document.getElementById('reset').click()
   pick('cap','0.2')
   if(n()!==0)return false
   document.getElementById('reset').click()
   pick('field',document.querySelector('#field option:last-child').value)
   document.querySelector('#plot circle').dispatchEvent(new Event('click',{bubbles:true}))
   document.getElementById('formal').click()
   return n()===Object.keys(list.formal).length
  })()`)
  assert(checks)
  assert.equal(exceptions.length,0,JSON.stringify(exceptions))
  console.log(tag,width,'OK',dims)
 }
 console.log(tmp)
}
const guard=setTimeout(()=>{p.kill();process.exitCode=1},30000)
check().catch(error=>{console.error(error,err);process.exitCode=1}).finally(()=>{clearTimeout(guard);p.kill()})
