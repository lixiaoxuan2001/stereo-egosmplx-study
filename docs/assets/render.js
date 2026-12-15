// CPU rasterizer for the exported, pelvis-centred motion. No third-party scripts.
function unpack(s,Type) {
 const bytes=atob(s), arr=new Uint8Array(bytes.length);
 for(let i=0;i<arr.length;i++)arr[i]=bytes.charCodeAt(i);
 return new Type(arr.buffer);
}
const index=unpack(study.faces,Uint16Array),canvas=get('mesh'),c=get('overlay').getContext('2d');
const edges=[[0,1],[0,2],[2,4],[1,3],[3,5],[6,7],[7,9],[9,11],[8,10],[10,12],[0,7],[1,8]];
let yaw=0,tilt=0,verts,clip,current=0,running=false,last=0,drag=null;
const nV=10475,buffer=new Float32Array(nV*6);
const sw=canvas.getContext("2d"),pixels=sw&&sw.createImageData(900,730),depth=sw&&new Float32Array(900*730);
function raster(M){
 const out=pixels.data,b=buffer;
 depth.fill(1000);out.fill(0);
 for(let v=0;v<nV*6;v+=6){
  const x=b[v],y=b[v+1],z=b[v+2],nx=b[v+3],ny=b[v+4],nz=b[v+5];
  b[v]=450+306*(M[0]*x+M[3]*y+M[6]*z);b[v+1]=365+306.6*(M[2]*x+M[5]*y+M[8]*z);b[v+2]=M[1]*x+M[4]*y+M[7]*z;
  b[v+3]=Math.min(1,Math.abs(.39*(M[0]*nx+M[3]*ny+M[6]*nz)+.8*(M[1]*nx+M[4]*ny+M[7]*nz)+.47*(M[2]*nx+M[5]*ny+M[8]*nz))/(Math.hypot(nx,ny,nz)||1))
 }
 for(let i=0;i<index.length;i+=3){
  const a=index[i]*6,t=index[i+1]*6,d=index[i+2]*6,ax=b[a],ay=b[a+1],bx=b[t],by=b[t+1],cx=b[d],cy=b[d+1];
  const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
  if(Math.abs(det)<1e-5)continue;
  const x0=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),x1=Math.min(899,Math.floor(Math.max(ax,bx,cx))),y0=Math.max(0,Math.ceil(Math.min(ay,by,cy))),y1=Math.min(729,Math.floor(Math.max(ay,by,cy)));
  for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
   const u=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det,v=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det,w=1-u-v;
   if(u<0||v<0||w<0)continue;
   let k=y*900+x;const z=u*b[a+2]+v*b[t+2]+w*b[d+2];if(z>=depth[k])continue;depth[k]=z;
   const f=u*b[a+3]+v*b[t+3]+w*b[d+3];k*=4;out[k]=52+115*f;out[k+1]=86+125*f;out[k+2]=128+111*f;out[k+3]=255
  }
 }
 sw.putImageData(pixels,0,0)
}
function surface(view){

 buffer.fill(0);
 for(let i=0;i<nV;i++)for(let j=0;j<3;j++)buffer[i*6+j]=verts[(current*nV+i)*3+j]/10000;
 for(let i=0;i<index.length;i+=3){
 const a=index[i]*6,b=index[i+1]*6,d=index[i+2]*6,p=buffer;
 const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2],u=p[d]-p[a],v=p[d+1]-p[a+1],w=p[d+2]-p[a+2];
 for(let k=i;k<i+3;k++){let t=index[k]*6+3;p[t]+=y*w-z*v;p[t+1]+=z*u-x*w;p[t+2]+=x*v-y*u}}
 raster(view);
}
function draw(){
 const a=Math.cos(yaw),b=Math.sin(yaw),d=Math.cos(tilt),e=Math.sin(tilt);
 const M=[a,b*d,b*e,-b,a*d,a*e,0,-e,d];
 const visible=verts.length>=(current+1)*nV*3;
 if(visible)surface(M);else sw.clearRect(0,0,900,730);
 c.clearRect(0,0,900,730);
 function skeleton(points,color){
 const p=points.map(([x,y,z])=>[450+306*(a*x-b*y),365+306.6*(b*e*x+a*e*y+d*z)]);
 c.strokeStyle=color;c.fillStyle=color;c.lineWidth=3;
 for(const [i,j] of edges){c.beginPath();c.moveTo(...p[i]);c.lineTo(...p[j]);c.stroke()}
 for(const pt of p){c.beginPath();c.arc(...pt,5,0,Math.PI*2);c.fill()}
 }
 if(!visible||get('skeleton').checked){skeleton(clip.gt[current],'#37efc2');skeleton(clip.j[current],'#ffa24d')}

 get('frame').value=current;
 get('label').textContent=val('person')+'   /   '+(clip.start+current)+'   /   '+(get('neutral').checked?'中性体型':'预测体型');
 get('error').textContent=clip.error[current].toFixed(2)+' mm';
 get('number').textContent=(current+1)+' / '+clip.error.length;
}
