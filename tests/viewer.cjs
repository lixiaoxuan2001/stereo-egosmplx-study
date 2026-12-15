// Runs the site's unmodified JS, including the depth-buffer rasterizer.
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const read=name=>fs.readFileSync(path.resolve(__dirname,'../docs',name.split('?')[0]),'utf8');
const html=read('index.html'),els={};
const paint={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(img){this.buffer=img.data},clearRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},fill(){},arc(){}};
for(const [,k] of html.matchAll(/id="([^"]+)"/g))els[k]={value:'',style:{},getContext:()=>paint,setPointerCapture(){}};
Object.assign(els.film,{currentTime:0,readyState:1,play(){this.onplay()},pause(){this.onpause()}});
els.point.value='11';els.person.value='S9';els.seed.value='all';els.split.value='new';els.skeleton.checked=true;
const ctx=vm.createContext({atob,performance,requestAnimationFrame:()=>1,cancelAnimationFrame(){},
 document:{getElementById:id=>els[id],createElement:()=>({}),body:{appendChild(tag){run(read(tag.src));tag.onload()}}}});
const run=js=>vm.runInContext(js,ctx);
async function test(){
 for(const [,file,inline] of html.matchAll(/<script(?: src="([^"]+)")?>([\s\S]*?)<\/script>/g))run(file?read(file):inline);
 assert.equal(run('verts.length'),31425);
 assert(paint.buffer.some(x=>x>0));
 await run('selectClip()');
 assert.match(els.label.textContent,/159/);
 assert.match(els.depthCalc.textContent,/31[.]89 mm/);
 assert.match(els.accelCalc.textContent,/49[.]15 mm/);
 assert.match(els.sampleName.textContent,/中心帧 160/);
 els.next.onclick(); assert.match(els.sampleName.textContent,/中心帧 161/);
 els.prev.onclick(); assert.match(els.sampleName.textContent,/中心帧 160/);
 els.frame.value=0;els.frame.oninput();
 for(let k=0;k<13;k++){els.point.value=String(k);els.point.onchange();assert(!/NaN|undefined/.test(els.accelCalc.textContent))}
 els.point.value='11';els.point.onchange();
 const compare=()=>{
  const rgba=paint.buffer;
  assert(rgba.filter(x=>x>0).length>20000);
  return require('node:crypto').createHash('sha256').update(rgba).digest('hex')
 };
 const initial=compare();
 els.overlay.onpointerdown({clientX:0,clientY:0,pointerId:1});
 els.overlay.onpointermove({clientX:90,clientY:10});els.overlay.onpointerup();
 assert.notEqual(initial,compare());els.reset.onclick();assert.equal(initial,compare());
 els.neutral.checked=true;await els.neutral.onchange();assert.notEqual(initial,compare());
 els.frame.value=50;els.frame.oninput();assert.equal(els.film.currentTime,2);
 await els.play.onclick();assert(run('running'));await els.play.onclick();assert(!run('running'));
 run('sync(4.32)');await run('selectClip()');assert.equal(els.person.value,'S11');assert(els.neutral.disabled);assert.match(els.label.textContent,/339/);
 assert.match(els.npz.href,/S11/);compare();
 for(const shot of ['S9','S11']){
  els.person.value=shot;await run('selectClip()');
  assert(run('verts.length===3142500&&index.length===62724&&Math.max(...index)===10474'));
  for(const frame of [0,39,99]){els.frame.value=frame;els.frame.oninput();compare()}
 }
 for(const s of ['new','old','fresh','val','new_S1','fresh_S1'])for(const seed of ['17','42','73','all'])for(const show of [false,true]){
  els.ablations.checked=show;els.ablations.onchange();
  els.seed.value=seed;els.split.value=s;els.split.onchange();
  for(const k of ['metrics','limbs','speed']){
   assert.equal(els[k].innerHTML.match(/<tr/g).length,show?5:3);assert.equal(els[k].innerHTML.includes('F1'),show);assert(!/undefined|NaN/.test(els[k].innerHTML))
  }
 }
 console.log('Viewer passed: S9, S11, neutral shape, rasterizer, playback, 13 joints, 48 table settings.');
}
test().catch(e=>{console.error(e);process.exitCode=1});
