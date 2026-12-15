'use strict';
// Separate frame data from page HTML. Both GitHub Pages and a local file checkout work.
const film=get('film'), loaded=new Map(), requested=new Map();
const stride=nV*3;
function meshData(name,payload){
 const x=unpack(payload,Int16Array);
 if(x.length!==stride*100)throw new Error('Unexpected mesh size');
 for(let i=stride;i<x.length;i++)x[i]+=x[i-stride];
 loaded.set(name,x);
}
function ensure(name){
 if(loaded.has(name))return Promise.resolve(loaded.get(name));
 if(!requested.has(name)){
  requested.set(name,new Promise((resolve,reject)=>{
   const script=document.createElement('script');
   script.src='data/'+name+'.js';
   script.onload=()=>loaded.has(name)?resolve(loaded.get(name)):reject(new Error(name));
   script.onerror=()=>reject(new Error(name));
   document.body.appendChild(script);
  }));
 }
 return requested.get(name).catch(e=>{requested.delete(name);throw e});
}
let request=0, ready=false, raf=0, fallback=false, offlineTime=0;
const offset=()=>val('person')==='S9'?0:4;
function redraw(){if(ready)draw()}
async function selectClip(){
 const ticket=++request,who=val('person'),neutral=get('neutral');
 neutral.disabled=who!=='S9';
 if(neutral.disabled)neutral.checked=false;
 get('shapeSwitch').style.opacity=neutral.disabled ? 0.52 : 1;
 clip=study.clips[who];
 get('npz').href='motion/'+who+'.npz';
 get('note').textContent=who==='S9'?'S9 的预测体型偏宽。改用中性体型后，该段关节误差从 56.03 升至 71.44 mm。勾选“中性体型”可比较同一姿态。':'S11 段从第 331 帧开始，100 帧平均关节误差为 72.06 mm。可切回 S9 比较体型。';
 const name=neutral.checked?'neutral':who;
 verts=loaded.get(name)||unpack(study.previews[name],Int16Array);
 ready=true;draw();
 get('loading').hidden=loaded.has(name);
 get('loading').textContent='加载完整网格中，目前可旋转并查看关节';
 try {
   const values=await ensure(name);
   if(ticket!==request)return;
   verts=values;
   get('loading').hidden=true;
   draw();
   if(name==='S9'&&!globalThis.navigator?.connection?.saveData)ensure('S11').catch(()=>{});
 }catch(e){
   if(ticket!==request)return;
   get('loading').textContent='网格未加载完整，仍可回放关节。切换片段可重试。';
 }
}
function sync(t){
 const f=Math.min(199,Math.max(0,Math.floor(t*25+.0001)));
 const who=f>=100?'S11':'S9',next=f%100;
 if(val('person')!==who){get('person').value=who;current=next;selectClip()}
 else if(next!==current){current=next;redraw()}

}
function seek(){
 const time=offset()+current/25;
 if(fallback)offlineTime=performance.now()-time*1000;
 else if(film.readyState>=1)film.currentTime=time;
}
function stop(){
 running=false;cancelAnimationFrame(raf);get('play').textContent='播放';
}
function animate(t){
 if(!running)return;
 const time=fallback?(t-offlineTime)/1000:film.currentTime;
 if(time>=8&&fallback){stop();return}
 sync(time);raf=requestAnimationFrame(animate);
}
function start(){
 if(val('person')==='S9')ensure('S11').catch(()=>{});
 stop();running=true;get('play').textContent='暂停';
 offlineTime=performance.now()-1000*(offset()+current/25);
 raf=requestAnimationFrame(animate);
}
film.onplay=start;
film.onpause=()=>{if(!fallback)stop()};
film.onended=()=>{stop();sync(8)};
film.onseeked=()=>{if(!fallback)sync(film.currentTime)};
film.onloadedmetadata=()=>{if(offset()+current>0&&!running)seek()};
film.onerror=()=>{fallback=true;stop()};
get('play').onclick=async()=>{
 if(running){film.pause();stop();return}
 if(current===99&&val('person')==='S11'){current=0;get('person').value='S9';selectClip();seek()}
 if(fallback||film.error){fallback=true;start();return}
 try{await film.play()}catch(e){fallback=true;start()}
};
get('person').onchange=()=>{current=0;selectClip();seek()};
get('neutral').onchange=selectClip;
get('frame').oninput=()=>{film.pause();stop();current=+val('frame');seek();redraw()};
get('skeleton').onchange=redraw;
get('reset').onclick=()=>{yaw=tilt=0;redraw()};
const overlay=get('overlay');
function rotate(dx,dy){yaw+=dx;tilt=Math.max(-1.5,Math.min(1.5,tilt+dy));redraw()}
overlay.onpointerdown=e=>{drag=[e.clientX,e.clientY];overlay.setPointerCapture(e.pointerId)};
overlay.onpointermove=e=>{if(!drag)return;rotate((e.clientX-drag[0])*.01,(e.clientY-drag[1])*.01);drag=[e.clientX,e.clientY]};
overlay.onpointerup=overlay.onpointercancel=overlay.onlostpointercapture=()=>{drag=null};
overlay.onkeydown=e=>{
 if(e.key===' '){e.preventDefault();get('play').click();return}
 const d={ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,-.15],ArrowDown:[0,.15]}[e.key];
 if(d){e.preventDefault();rotate(...d)}
};
const labels={F0:'单目 E4',F1:'双目 H2 × 0.5',F2:'B23 + D1',F3:'几何与时序联合'};
function table(id,cols,fields,rows){
 get(id).innerHTML='<thead><tr><th>模型</th>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r.model==='F3'?'chosen':'')+'"><td>'+r.model+'　'+labels[r.model]+'</td>'+fields.map(k=>'<td>'+Number(r[k]).toFixed(2)+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
function update(){
 const seed=val('seed'),rows=(seed==='all'?study.scores:study.seeds).filter(r=>r.split===val('split')&&(seed==='all'||r.seed===seed));
 table('metrics',['绝对','相对','PA','深度','双髋','加速度','四肢相对'],['absolute','relative','pa','depth','root','accel','limbs'],rows);
 table('limbs',['膝','踝','肘','腕','八关节平均'],['knee','ankle','elbow','wrist','limbs'],rows);
 const diff=k=>{const d=rows.find(x=>x.model==='F3')[k]-rows.find(x=>x.model==='F0')[k];return (d<0?'下降':'增加')+Math.abs(d).toFixed(2)};
 get('resultText').textContent='相较单目 F0，F3 绝对 MPJPE '+diff('absolute')+' mm，相对 MPJPE '+diff('relative')+' mm，加速度误差'+diff('accel')+' mm/帧²。';
}
table('speed',['关节 FPS','视频 FPS','均值 ms','P95 ms','含网格 ms'],['fps','video_fps','mean_ms','p95_ms','mesh_ms'],study.runs);
get('split').onchange=get('seed').onchange=update;update();selectClip();
