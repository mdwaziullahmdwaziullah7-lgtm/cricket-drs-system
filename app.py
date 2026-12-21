// Tracking coordinates are in the original review grid (720 x 480).
// Estimate translation by matching small blocks in different parts of the image.
function motion(now,old){
  if(!old)return {dx:0,dy:0,cut:false};
  let error=0;
  for(let y=40;y<452;y+=9)for(let x=30;x<700;x+=9)
    error+=Math.abs(now[y*720+x]-old[y*720+x]);
  if(error<9000)return {dx:0,dy:0,cut:false};
  const shifts=[];
  for(let y=70;y<440;y+=80)for(let x=90;x<680;x+=110){
    const center=y*720+x;
    function loss(dx,dy){
      let sum=0;
      for(let j=-12;j<=12;j+=4)for(let i=-12;i<=12;i+=4){
        const k=center+j*720+i;
        sum+=Math.abs(now[k]-old[k-dy*720-dx]);
      }
      return sum;
    }
    const base=loss(0,0);
    if(base<180)continue;
    let min=base,bx=0,by=0;
    for(let j=-18;j<=18;j+=3)for(let i=-18;i<=18;i+=3){
      const e=loss(i,j);
      if(e<min){min=e;bx=i;by=j}
    }
    const u=bx,v=by;
    for(let j=v-2;j<=v+2;j++)for(let i=u-2;i<=u+2;i++){
      const e=loss(i,j);
      if(e<min){min=e;bx=i;by=j}
    }
    if(min<base*.65&&min<540)shifts.push([bx,by]);
  }
  const median=k=>shifts.map(a=>a[k]).sort((a,b)=>a-b)[shifts.length>>1];
  const cut=error>70000||(error>82500&&shifts.length<6);
  return {error,dx:!cut&&shifts.length>=5?median(0):0,dy:!cut&&shifts.length>=5?median(1):0,cut};
}
function candidates(gray,bgr,type,prev,m){
  const found=[];
  const dark=type==='Red'||type==='Tape Tennis';
  const light=type!=='Red';
  for(let y=43;y<467;y++)for(let x=13;x<707;x++){
    const i=y*720+x,z=gray[i],sign=dark&&z<132?-1:1;
    if(sign===1&&(!light||z<130))continue;
    if((z-gray[i-1])*sign<0||(z-gray[i+1])*sign<=0||
      (z-gray[i-720])*sign<0||(z-gray[i+720])*sign<=0)continue;
    const b=bgr[3*i],g=bgr[3*i+1],r=bgr[3*i+2];
    if(sign>0){
      if(type==='Pink'?(r-g<28||r-b<2):type==='Tennis'?(g-b<28||r-b<15):Math.max(r,g,b)-Math.min(r,g,b)>64)continue;
    }else if(g-r>19||b-r>24)continue;
    const old=i-m.dy*720-m.dx;
    const delta=prev?sign*(z-prev[old]):0;
    if(delta<4&&prev&&Math.abs(z-prev[i])>12)continue;
    for(const d of [4,6,10,15,22]){
      if(x<=d||x>=719-d||y>=479-d)continue;
      const a=Math.round(d*.707),h=d*720;
      let total=0,hits=0,warm=0,lo=255,hi=0;
      for(const k of [-d,d,-h,h,-721*a,721*a,-719*a,719*a]){
        const contrast=sign*(z-gray[i+k]);
        lo=Math.min(lo,gray[i+k]);hi=Math.max(hi,gray[i+k]);if(bgr[3*(i+k)+2]-bgr[3*(i+k)]>16)warm++;total+=contrast;if(contrast>26)hits++;
      }
      if(hits<7||total<290)continue;
      if(sign<0&&r-g<34&&(warm<6||hi-lo>51||d>5||r<b+8))continue;
      const score=Math.min(1,total/850)*.55+hits*.035+Math.min(.17,Math.max(0,delta)/410);
      found.push({x,y,r:d,score,delta});break;
    }
  }
  const result=[];
  for(const c of found.sort((a,b)=>b.score-a.score)){
    if(result.every(p=>Math.hypot(c.x-p.x,c.y-p.y)>Math.max(6,c.r,p.r)))result.push(c);
    if(result.length===14)break;
  }
  return result;
}
// Keep multiple hypotheses and allow brief gaps. Never add invented points.
function bestPath(rows,from,to){
  let pool=[],best=[],value=0;
  for(let n=from;n<=to;n++){
    const row=rows[n-1];
    if(row.cut)pool=[];
    pool=pool.filter(s=>n-s.p.n<=5);
    const next=[];
    for(const point of row.list){
      const p={...point,n,X:point.x-row.sx,Y:point.y-row.sy};
      let win={p,path:[p],weight:p.score,vx:0,vy:0};
      for(const s of pool){
        const q=s.p,gap=n-q.n,dx=p.X-q.X,dy=p.Y-q.Y;
        const dist=Math.hypot(dx,dy);
        if(s.path.length===1&&(Math.hypot(p.x-q.x,p.y-q.y)<2||gap>2))continue;
        if(dist>gap*75||p.r/q.r>2.6||q.r/p.r>2.6)continue;
        const err=Math.hypot(dx/gap-s.vx,dy/gap-s.vy);
        if(gap>2&&Math.hypot(p.x-q.x,p.y-q.y)>Math.max(80,2*gap*Math.hypot(s.vx,s.vy)))continue;
        if(s.path.length>1&&dist>2&&err>15+Math.hypot(s.vx,s.vy)*.5)continue;
        if(s.path.length===1&&dist>gap*35&&p.r<=4)continue;
        const weight=s.weight+p.score-.13*(gap-1)-.03*err-.1*Math.abs(p.r-q.r);
        if(weight>win.weight)win={p,path:[...s.path,p],weight,vx:dist<2?s.vx:dx/gap,vy:dist<2?s.vy:dy/gap};
      }
      next.push(win);
      const first=win.path[0],travel=Math.hypot(p.X-first.X,p.Y-first.Y);
      const moving=win.path.filter(k=>k.delta>=12).length;
      const rank=win.weight*Math.min(1,travel/(10*p.r))*Math.min(1,moving/4);
      if(win.path.length>=3&&moving>=2&&travel>6&&rank>value){best=win.path;value=rank}
    }
    pool.push(...next);
  }
  return best;
}
class Tracker {
  constructor(type){
    this.type=type;this.rows=[];this.count=0;this.sx=0;this.sy=0;
    this.frame=new cv.Mat();this.gray=new cv.Mat();this.rgb=new cv.Mat();
  }
  dispose(){for(const m of [this.frame,this.gray,this.rgb])m.delete()}
  process(source,target){
    const input=source.data?new cv.Mat(source.h*3/2,source.w,cv.CV_8UC1):cv.imread(source);
    try{
      if(source.data)input.data.set(source.data);
      cv.cvtColor(input,this.rgb,source.data?cv.COLOR_YUV2BGR_I420:cv.COLOR_RGBA2BGR);
      cv.resize(this.rgb,this.frame,new cv.Size(720,480));
    }finally{input.delete()}
    cv.cvtColor(this.frame,this.gray,cv.COLOR_BGR2GRAY);
    const data=this.gray.data;
    const m=motion(data,this.prev);
    if(m.cut){this.sx=0;this.sy=0}
    this.sx+=m.dx;this.sy+=m.dy;
    const list=candidates(data,this.frame.data,this.type,m.cut?null:this.prev,m);
    this.rows.push({...m,list,sx:this.sx,sy:this.sy});
    this.prev=data.slice();this.count++;
    cv.cvtColor(this.frame,this.rgb,cv.COLOR_BGR2RGB);
    cv.imshow(target,this.rgb);
    return true;
  }
  longest(){return bestPath(this.rows,1,this.count)}
}
