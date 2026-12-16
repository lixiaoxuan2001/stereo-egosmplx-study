"use strict";
const $=id=>document.getElementById(id);
const trace=new DataView(Uint8Array.from(atob(fullRW.errors),c=>c.charCodeAt(0)).buffer);
let offset=0;
const all=fullRW.sequences.map(([name,split,person,n,mono,stereo])=>{
  const r={name,split,person,n,mono,stereo,offset,gain:mono[0]-stereo[0]};
  offset+=n;
  return r;
});
let split="test", pool=[], current, frame=0;
const fmt=v=>v.toFixed(2);
const gain=v=>'<span class="'+(v>=0?'good':'bad')+'">'+(v>0?'+':'')+fmt(v)+'</span>';
const total=fn=>pool.reduce((sum,r)=>sum+fn(r),0);
const value=(r,i,eye)=>trace.getFloat32(((r.offset+i)*2+eye)*4,true);
function selectSplit(s){
  split=s;
  for(const b of $('splits').children)b.setAttribute('aria-pressed',String(b.value===s));
  const people=[...new Set(all.filter(r=>r.split===s).map(r=>r.person))];
  people.sort((a,b)=>Number(a.slice(1))-Number(b.slice(1)));
  $('person').replaceChildren(new Option('全部',''),...people.map(p=>new Option(p,p)));
  update();
}
function update(){
  const who=$('person').value;
  pool=all.filter(r=>r.split===split&&(!who||r.person===who));
  $('coverage').textContent=total(r=>r.n).toLocaleString('en-US')+' 对图像　·　'+pool.length+' 条序列　·　其中 '+total(r=>r.gain>0?1:0)+' 条的绝对误差降低';
  $('stats').innerHTML=[['绝对 MPJPE',0],['双髋相对 MPJPE',1],['PA-MPJPE',2],['加速度误差',6]].map(([title,k])=>{
    const w=r=>r.n-(k===6?2:0);
    const avg=model=>total(r=>w(r)*r[model][k])/total(w);
    const x=avg('stereo'),base=avg('mono');
    return '<article>'+title+'<br><b>'+fmt(x)+'</b> '+(k===6?'mm/帧²':'mm')+'<small>F0 '+fmt(base)+'　改善 '+gain(base-x)+'</small></article>';
  }).join('');
  $('seq').replaceChildren(...pool.map(r=>new Option(r.person+' · '+r.name,r.name)));
  const ranking=[...pool].sort((a,b)=>a.stereo[0]-b.stereo[0]);
  select(ranking[Math.floor(ranking.length/2)].name);
}
function list(){
  const order=$('order').value;
  const sorted=[...pool].sort((a,b)=>order==='id'?a.offset-b.offset:order==='worst'?b.stereo[0]-a.stereo[0]:order==='gain'?b.gain-a.gain:a.gain-b.gain);
  $('rows').replaceChildren(...sorted.map(r=>{
    const tr=document.createElement('tr');
    tr.classList.toggle('active',r===current);
    tr.innerHTML='<td><button>'+r.name+'</button></td><td>'+r.person+'</td><td>'+r.n+'</td><td>'+fmt(r.mono[0])+'</td><td>'+fmt(r.stereo[0])+'</td><td>'+gain(r.gain)+'</td>'+[1,2,3,6].map(k=>'<td>'+fmt(r.stereo[k])+'</td>').join('');
    tr.querySelector('button').onclick=()=>{select(r.name);$('seq').focus();$('plot').scrollIntoView({block:'center'})};
    return tr;
  }));
}
function select(name){
  current=pool.find(r=>r.name===name);
  $('seq').value=name;
  $('info').textContent=current.n+' 帧　·　F3 均值 '+fmt(current.stereo[0])+' mm　·　'+(current.person==='S1'?'平均外参':'同日外参');
  $('frame').max=current.n-1;
  frame=Math.floor(current.n/2);
  list();draw();
}
function draw(){
  const c=$('plot'),w=c.clientWidth,h=c.clientHeight,d=Math.min(devicePixelRatio||1,2);
  c.width=Math.round(w*d);c.height=Math.round(h*d);
  const ctx=c.getContext('2d');
  ctx.scale(d,d);
  let peak=1;
  for(let i=0;i<current.n;i++)peak=Math.max(peak,value(current,i,0),value(current,i,1));
  peak=Math.ceil(peak/20)*20;
  const x=i=>40+(w-48)*i/(current.n-1),y=v=>h-11-(h-23)*v/peak;
  ctx.font='12px system-ui';ctx.fillStyle='#52687a';
  for(let t=0;t<=4;t++){
    const level=peak*t/4;
    ctx.beginPath();ctx.moveTo(40,y(level));ctx.lineTo(w-8,y(level));ctx.strokeStyle='#dae5eb';ctx.stroke();
    ctx.fillText(level,2,y(level)+4);
  }
  for(let eye of [0,1]){
    ctx.setLineDash(eye?[]:[4,2]);ctx.strokeStyle=eye?'#008477':'#597cc0';
    ctx.lineWidth=eye?1.8:1.25;ctx.beginPath();
    for(let i=0;i<current.n;i++)ctx.lineTo(x(i),y(value(current,i,eye)));
    ctx.stroke();
  }
  ctx.strokeStyle='#354c60';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(frame),3);ctx.lineTo(x(frame),h-5);ctx.stroke();
  for(let eye of [0,1]){
    ctx.fillStyle=eye?'#008477':'#4266af';ctx.beginPath();ctx.arc(x(frame),y(value(current,frame,eye)),4,0,2*Math.PI);ctx.fill()
  }
  $('frame').value=frame;
  $('cursor').textContent='帧号 '+frame+' / '+(current.n-1);
  $('values').innerHTML='<b class="c0">F0 '+fmt(value(current,frame,0))+'</b>　<b class="c3">F3 '+fmt(value(current,frame,1))+'</b> mm';
}
function seek(e){
  const rect=$('plot').getBoundingClientRect();
  const frac=(e.clientX-rect.left-40)/(rect.width-48);
  frame=Math.round(Math.min(1,Math.max(0,frac))*(current.n-1));
  draw();
}
$('plot').onpointerdown=e=>{$('plot').setPointerCapture(e.pointerId);seek(e)};
$('plot').onpointermove=e=>{if(e.pointerType==='mouse'||$('plot').hasPointerCapture(e.pointerId))seek(e)};
$('frame').oninput=e=>{frame=Number(e.target.value);draw()};
$('order').onchange=list;
$('seq').onchange=e=>select(e.target.value);
$('person').onchange=update;
for(const b of $('splits').children)b.onclick=()=>selectSplit(b.value);
selectSplit('test');
window.addEventListener('resize',draw);
