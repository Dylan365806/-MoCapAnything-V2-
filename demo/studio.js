'use strict';
const $=id=>document.getElementById(id), all=s=>Array.from(document.querySelectorAll(s));
const show=(id,on)=>$(id).hidden=!on, say=(id,s)=>$(id).textContent=s;
const paws=['左前','右前','左后','右后'], colors=['#a5a5af','#e2e9f3','#ffb340','#3884e9'];
const clamp=(v,min,max)=>Math.min(max,Math.max(min,v)), params=o=>new URLSearchParams(o).toString();
let m,video,library=[],busy=false,page=1,mode='review',i=0,playing=0;
let edits=[],ground=[],historyStack=[],paw=0,mark=2,states=[],comparison,output;
const draft=()=>historyStack.length>0, raw=()=>m.vid==='raw', id=()=>({key:m.key,vid:m.vid});
const download=asset=>'/api/download?'+params({...id(),asset,export:output?.id||''});
function message(s='',error=false){say('status',s);$('status').classList.toggle('error',error)}
async function api(path,data){
  const form=data instanceof FormData;
  const r=await fetch('/api/'+path,data?{method:'POST',headers:form?{'X-Studio':'1'}:
    {'X-Studio':'1','Content-Type':'application/json'},body:form?data:JSON.stringify(data)}:{});
  if(!r.ok){const e=await r.json().catch(()=>({}));throw Error(typeof e.detail==='string'?e.detail:'请求失败，请检查本机服务 ('+r.status+')')}
  return r.json();
}
async function task(fn){
  if(busy)return;
  busy=true;stop();document.body.classList.add('busy');
  const locks=all('nav,aside,#history,#version,#importer,#watch');
  locks.forEach(el=>el.inert=true);message('正在读取…');
  try{await fn()}catch(e){message(e.message,true)}
  finally{busy=false;locks.forEach(el=>el.inert=false);document.body.classList.remove('busy');$('history').value=m?.key||'';if(m)$('version').value=m.vid}
}
async function job(path,data){
  const token=(await api(path,data)).job;
  while(true){
    const j=await api('job/'+token);
    if(j.status==='error')throw Error(j.text);
    if(j.status==='ready')return j.result;
    message(j.text);await new Promise(r=>setTimeout(r,650));
  }
}
async function list(){
  library=await api('library');
  $('history').replaceChildren(new Option('打开已有动作…',''),...library.map(x=>new Option(x.title+' · '+x.key.slice(-6),x.key)));
  $('history').options[0].disabled=true;
}
function discard(){return !draft()||confirm('有未应用的标定，放弃本次修改？')}
window.onbeforeunload=e=>{if(draft()||busy){e.preventDefault();e.returnValue=''}};
async function load(key,vid='',frame,tool='review'){
  const data=await api('motion?'+params({key,vid}));
  m=data;comparison=output=null;edits=[];historyStack=[];ground=(m.studio.ground||[]).slice();cache.clear();
  $('version').replaceChildren(...m.versions.map(x=>new Option(x.title,x.id)));
  $('version').value=m.vid;$('history').value=m.key;
  $('strategy').value=m.studio.manual?.length?'keep':'auto';
  $('strategy').querySelector('[value=keep]').disabled=raw();
  $('camera').value=ground.length?'固定机位':'自动判断';
  $('scrub').max=m.count-1;
  for(const k of ['frameNo','from','to']){$(k).min=m.first;$(k).max=m.first+m.count-1}
  i=clamp(Math.round(+frame||m.first)-m.first,0,m.count-1);
  $('from').value=$('to').value=m.first+i;
  $('zip').href=download('zip');$('csv').href=download('csv');
  show('csv',!raw());show('zip',m.archive);
  say('summary',m.summary||'原始骨架尚未分析接触帧。');
  say('method',({rise:'坐姿起身',walk:'连续步态',base:'通用 V5'})[m.studio.kind]||(raw()?'原始':'V5'));
  $('solve').disabled=!m.frames;$('transfer').disabled=raw();$('adv').open=false;
  mode=['ground','contact'].includes(tool)?tool:'review';
  history.replaceState(null,'','/?'+params({...id(),frame:m.first+i,tool:mode}));
  paw=0;mark=m.states[i][paw]===-1?2:m.states[i][paw];
  setupLanes();resetView();renderDraft();openPage(2);
  if(!m.frames)message('未找到逐帧对应的原片。请重新导入视频后再标定。',true);
}
function choose(key,vid='',frame){
  if(!discard()){$('history').value=m.key;$('version').value=m.vid;return}
  task(()=>load(key,vid,frame));
}
$('history').onchange=e=>choose(e.target.value);
$('version').onchange=e=>choose(m.key,e.target.value,m.first+i);
function openPage(n){
  stop();message();page=n;
  all('[data-page]').forEach(b=>b.setAttribute('aria-current',+b.dataset.page===n?'step':'false'));
  ['importer','uploadOps'].forEach(k=>show(k,n===1));
  ['watch','version','back'].forEach(k=>show(k,n!==1));
  show('editOps',n===2);show('rigOps',n===3);
  say('title',['','导入动作视频','优化动作骨骼','重定向到 Sirius'][n]);
  if(n===1){say('infoLine','选择新视频，或继续编辑已有动作');say('footnote','Sirius · 本机动捕');return}
  say('infoLine',m.title+'　·　'+m.count+' 帧　·　'+Number(m.fps.toFixed(2))+' fps　·　原片 '+m.first+'–'+(m.first+m.count-1));
  say('footnote','空格播放 / 暂停　← → 逐帧　拖动骨架旋转视角');
  say('sourceName',$('version').selectedOptions[0].text+'\n'+m.vid);
  comparison=null;say('compare','对比原始骨架');show('compare',n===2&&!raw());
  if(n===3)displayOutput();
  setMode(n===3?'review':mode);seek(i);
}
function go(n){
  if(busy)return;
  if(n>1&&!m){
    if(video||!library.length)return message('请先生成骨架，或从已有动作中选择。',true);
    return choose(library[0].key);
  }
  if(n===3&&(raw()||draft())){
    if(page!==2)openPage(2);
    return message(draft()?'先应用标定并生成新版本，或撤销修改。':'请先完成一次骨骼优化。',true);
  }
  openPage(n);
}
all('[data-page]').forEach(b=>b.onclick=()=>go(+b.dataset.page));
$('back').onclick=()=>go(page-1);$('transfer').onclick=()=>go(3);
function setFile(f){
  if(!f||busy||!discard())return;
  if(video)URL.revokeObjectURL($('movie').src);
  m=null;video=f;historyStack=[];$('history').value='';history.replaceState(null,'','/');message();
  $('movie').src=URL.createObjectURL(f);show('movie',true);show('drop',false);
  $('first').value=1;$('last').value='';say('fileLabel',f.name);say('change','更换视频');$('generate').disabled=false;
}
$('movie').onerror=()=>message('浏览器无法预览该格式，可尝试直接生成。',true);
$('file').onchange=e=>{setFile(e.target.files[0]);e.target.value=''};
$('change').onclick=()=>$('file').click();
$('importer').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
$('importer').ondragleave=()=>$('drop').classList.remove('over');
$('importer').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');setFile(e.dataTransfer.files[0])};
$('generate').onclick=()=>{if(!video||!discard())return;task(async()=>{
  $('movie').pause();
  const first=+$('first').value,last=+$('last').value;
  if(!Number.isInteger(first)||first<1||!Number.isInteger(last)||(last&&last<first+2))throw Error('请填写有效的原片帧号，至少选 3 帧。');
  const form=new FormData();form.append('file',video);
  const r=await job('generate?'+params({first,last,sam:$('sam').checked}),form);
  await list();await load(r.key,r.vid);
})};
$('compare').onclick=()=>task(async()=>{
  comparison=comparison?null:await api('motion?'+params({key:m.key,vid:'raw'}));
  say('compare',comparison?'返回当前优化版':'对比原始骨架');message();draw();
});
$('solve').onclick=()=>task(async()=>{
  if(ground.length===1)throw Error('还需在原片补一个地面点。');
  const strategy=$('strategy').value;
  if(m.studio.manual?.length&&strategy!=='keep'&&!confirm('重新识别接触帧将不沿用旧版手工区间。继续另存为新版？')){message();return}
  const r=await job('solve',{...id(),strategy,mode:$('camera').value,edits,ground:ground.length?ground:null});
  await load(r.key,r.vid,m.first+i);message('已另存为 '+$('version').selectedOptions[0].text+'，可切换版本对比。');
});
$('rig').onchange=()=>{output=null;displayOutput();draw();message()};
$('bake').onclick=()=>task(async()=>{
  output=await job('bake',{...id(),template:$('rig').value});displayOutput();message('已生成独立工程，源动作和模板均保留。');draw();
  if(output.report.motion)history.replaceState(null,'','/?'+params({...id(),frame:m.first+i,export:output.id,template:$('rig').value}));
});
function displayOutput(){
  const arp=$('rig').value==='arp', r=output?.report;
  const mm=v=>v>0&&v<.001?'小于 0.001':v.toFixed(v<.01?4:2);
  show('downloads',!!output);say('bake',arp?'生成 ARP 工程':'生成 Sirius 动作');
  if(!output)return;
  $('blend').href=download('blend');$('report').href=download('report');show('report',!!r.motion);
  $('rigResult').classList.toggle('warn',!!r.motion&&(r.gap_mm>3||r.outside_frames>0||r.penetration_mm>1));
  say('rigResult',!r.motion?'兼容导出完成。请在 Blender 中复核。':
    r.frames+' 帧 · '+r.rig+'\n最大脚部目标偏差 '+mm(r.gap_mm)+' mm\n最大穿地 '+mm(r.penetration_mm)+' mm\n支撑脚平均滑移 '+(r.slip_mm==null?'无连续支撑':mm(r.slip_mm)+' mm/帧')+
    (r.stance_clearance_mm==null?'':'\n支撑脚最大离地 '+r.stance_clearance_mm.toFixed(2)+' mm')+
    '\n静态支撑范围外 '+r.outside_frames+' 帧\n仅供动画复核，未做实机动力学验证。');
}


function choices(id,labels,fn){
  labels.forEach((label,k)=>{const b=document.createElement('button');b.textContent=label;
    b.onclick=()=>{fn(k);selectButtons();highlight()};$(id).append(b)});
}
choices('paws',paws,k=>paw=k);choices('marks',['支撑','摆动','过渡','待核'],k=>mark=[2,0,1,-1][k]);
function selectButtons(){
  all('#paws button').forEach((b,k)=>b.setAttribute('aria-pressed',k===paw));
  all('#marks button').forEach((b,k)=>b.setAttribute('aria-pressed',[2,0,1,-1][k]===mark));
}
function setMode(next){
  mode=next;
  for(const b of all('[data-mode]')){
    const active=b.dataset.mode===mode;b.setAttribute('aria-pressed',active);show(b.dataset.mode,active)
  }
  $('photo').classList.toggle('mark',mode==='ground');selectButtons();highlight();draw();
}
all('[data-mode]').forEach(b=>b.onclick=()=>{stop();setMode(b.dataset.mode)});
function snapshot(){
  const first=!draft();
  historyStack.push({ground:ground.slice(),edits:edits.slice(),strategy:$('strategy').value,camera:$('camera').value});
  if(!raw()&&first&&$('strategy').value==='auto')$('strategy').value='keep';
}
$('undo').onclick=()=>{
  const d=historyStack.pop();if(!d)return;
  ground=d.ground;edits=d.edits;$('strategy').value=d.strategy;$('camera').value=d.camera;renderDraft();
};
$('clearGround').onclick=()=>{
  if(!ground.length)return;
  snapshot();ground=[];$('strategy').value='auto';$('camera').value='自动判断';renderDraft();
};
$('apply').onclick=()=>{
  const a=+$('from').value,b=+$('to').value;
  if(!Number.isInteger(a)||!Number.isInteger(b)||a<m.first||b<a||b>=m.first+m.count)
    return message('请填写 '+m.first+'–'+(m.first+m.count-1)+' 内的起止帧。',true);
  snapshot();edits.push([paw,a,b,mark]);seek(a-m.first);renderDraft();
};
function renderDraft(){
  states=m.states.map(a=>a.slice());
  for(const [j,a,b,v] of edits)for(let f=a;f<=b;f++)states[f-m.first][j]=v;
  message();show('draft',draft());say('draftLabel','未保存 · '+edits.length+' 个接触区间'+(ground.length?' · 地面 '+ground.length+'/2':''));
  say('solve',draft()?'应用标定并另存':'一键优化');say('groundBadge',ground.length===2?'手动地面':ground.length?'再选一点':'');
  say('pointCount',ground.length?'已选 '+ground.length+' / 2 点':'自动地面');$('clearGround').disabled=!ground.length;
  const issues=$('issues');issues.replaceChildren();
  const ranges=[];
  if(!raw())for(let a=0;a<m.count;a++){
    if(states[a].includes(2)||m.flight?.[a])continue;
    let b=a;while(b+1<m.count&&!states[b+1].includes(2)&&!m.flight?.[b+1])b++;
    ranges.push([a,b]);a=b;
  }
  say('reviewText',raw()?'先运行一键优化，识别地面和四爪接触。也可以先手动标定。':
    [m.mode,'手动区间 '+((m.studio.manual?.length||0)+edits.length)+' 个'].join(' · ')+'\n'+
    (ranges.length?'有 '+ranges.length+' 段未识别到支撑脚，建议复核。':'除预估腾空帧外，每帧均有支撑标记。'));
  for(const [a,b] of ranges){
    const button=document.createElement('button');button.textContent='检查 '+(a+m.first)+'–'+(b+m.first)+' 帧 ›';
    button.onclick=()=>{stop();setMode('contact');setRange(a,b)};issues.append(button);
  }
  paintLanes();draw();
}
function setRange(a,b){
  $('from').value=m.first+Math.min(a,b);$('to').value=m.first+Math.max(a,b);seek(b);highlight();
}
function setupLanes(){
  all('.lane,.laneLabel').forEach(b=>b.remove());
  paws.forEach((name,j)=>{
    const label=document.createElement('span'),lane=document.createElement('button');
    label.className='laneLabel';label.textContent=name;lane.className='lane';lane.setAttribute('aria-label',name+'接触区间');
    $('timeline').append(label,lane);
    function at(e){const r=lane.getBoundingClientRect();return clamp(Math.floor((e.clientX-r.left)/r.width*m.count),0,m.count-1)}
    let a=null;
    lane.onpointerdown=e=>{
      stop();lane.setPointerCapture(e.pointerId);a=at(e);
      if(page===2){paw=j;mark=states[a][j];setMode('contact');setRange(a,a)}else seek(a);
    };
    lane.onpointermove=e=>{if(a!==null){if(page===2)setRange(a,at(e));else seek(at(e))}};
    lane.onpointerup=lane.onpointercancel=()=>a=null;
    lane.onclick=e=>{if(!e.detail&&page===2){paw=j;setMode('contact');setRange(i,i)}};
  });
}
function paintLanes(){
  all('.lane').forEach((lane,j)=>{
    lane.replaceChildren();
    for(let a=0;a<m.count;){
      let b=a+1;while(b<m.count&&states[b][j]===states[a][j])b++;
      const s=document.createElement('span');
      Object.assign(s.style,{left:a*100/m.count+'%',width:(b-a)*100/m.count+'%',background:colors[states[a][j]+1]});
      lane.append(s);a=b;
    }
    lane.append(document.createElement('em'),document.createElement('i'));
  });highlight();
}
function highlight(){
  all('.lane').forEach((lane,j)=>{
    const selected=mode==='contact'&&paw===j;
    lane.classList.toggle('sel',selected);
    const sel=lane.querySelector('em');sel.hidden=!selected;
    sel.style.left=(+$('from').value-m.first)*100/m.count+'%';
    sel.style.width=Math.max(0,+$('to').value-+$('from').value+1)*100/m.count+'%';
    lane.querySelector('i').style.left=(i+.5)*100/m.count+'%';
  });
}
for(const k of ['from','to'])$(k).oninput=highlight;
function seek(n){
  i=clamp(Math.round(n),0,m.count-1);$('scrub').value=i;$('frameNo').value=m.first+i;highlight();draw();
}
function jump(n){stop();seek(n);if(mode==='contact')setRange(i,i)}
$('prev').onclick=()=>jump(i-1);$('next').onclick=()=>jump(i+1);
$('frameNo').onchange=e=>jump(+e.target.value-m.first);$('scrub').oninput=e=>jump(+e.target.value);
function stop(){
  clearInterval(playing);playing=0;$('playIcon').setAttribute('d','M5 2l13 8-13 8z');$('play').setAttribute('aria-label','播放');
}
function toggle(){
  if(playing)return stop();
  $('playIcon').setAttribute('d','M4 3h4v14H4zm8 0h4v14h-4z');$('play').setAttribute('aria-label','暂停');
  playing=setInterval(()=>{
    const next=(i+1)%m.count;
    if(m.frames&&!fetchImage(next).complete)return;
    seek(next);
  },1000/(m.fps*+$('rate').value));
}
$('play').onclick=toggle;$('rate').onchange=()=>{if(playing){stop();toggle()}};
window.addEventListener('keydown',e=>{
  if(!m||busy||page===1||e.target.matches('input,select,textarea,summary')||e.ctrlKey||e.metaKey||e.altKey)return;
  if(e.code==='Space'&&!e.target.matches('button'))toggle();
  else if(e.key==='ArrowLeft')jump(i-1);
  else if(e.key==='ArrowRight')jump(i+1);
  else return;
  e.preventDefault();
});


const cache=new Map();
let rect=null,dragPoint=null;
function surface(canvas){
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(devicePixelRatio,2);
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  const c=canvas.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);return {w,h,c};
}
function dot(c,x,y,r,fill,outline='#fff'){
  c.fillStyle=fill;c.strokeStyle=outline;c.lineWidth=1.3;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fill();c.stroke();
}
function line(c,a,b,color,width){
  c.strokeStyle=color;c.lineWidth=width;c.lineCap='round';c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
}
function fetchImage(n){
  if(cache.has(n))return cache.get(n);
  if(cache.size>=36)cache.delete(cache.keys().next().value);
  const img=new Image();cache.set(n,img);
  img.onload=img.onerror=()=>{if(m&&page!==1&&n===i&&cache.get(n)===img)drawPhoto()};
  img.src='/api/frame?'+params({key:m.key,i:n});return img;
}
function drawPhoto(){
  const {c,w,h}=surface($('photo'));rect=null;
  const im=m.frames?fetchImage(i):null;
  if(!im?.naturalWidth){
    c.fillStyle='#626570';c.textAlign='center';c.fillText(im&&!im.complete?'读取原片…':'原片帧不可用',w/2,h/2);return;
  }
  const scale=Math.min(w/im.naturalWidth,h/im.naturalHeight);
  const rw=scale*im.naturalWidth,rh=scale*im.naturalHeight,x=(w-rw)/2,y=(h-rh)/2;
  rect={x,y,w:rw,h:rh};c.drawImage(im,x,y,rw,rh);
  const points=ground.map(p=>[x+p[0]*rw,y+p[1]*rh]);
  if(points.length===2){
    const [[a,b],[d,e]]=points,dy=(e-b)/(d-a||.0001);
    c.save();c.beginPath();c.rect(x,y,rw,rh);c.clip();
    line(c,[x,b+(x-a)*dy],[x+rw,b+(x+rw-a)*dy],'#fff9',3.8);
    line(c,[x,b+(x-a)*dy],[x+rw,b+(x+rw-a)*dy],'#0864dc',1.9);c.restore();
  }
  points.forEach(p=>dot(c,...p,mode==='ground'?6:3,'#006bec'));
  if(!dragPoint)for(let k=1;k<=5;k++)fetchImage((i+k)%m.count);
}
function position(e){
  const b=$('photo').getBoundingClientRect();return [(e.clientX-b.left-rect.x)/rect.w,(e.clientY-b.top-rect.y)/rect.h];
}
$('photo').onpointerdown=e=>{
  if(mode!=='ground'||!rect||page!==2)return;
  stop();const p=position(e);if(p.some(a=>a<0||a>1))return;
  const ds=ground.map(a=>Math.hypot((p[0]-a[0])*rect.w,(p[1]-a[1])*rect.h));
  const idx=ds.length===2||Math.min(...ds)<11?ds.indexOf(Math.min(...ds)):ground.length;
  snapshot();dragPoint={idx};$('camera').value='固定机位';ground[idx]=p;
  $('photo').setPointerCapture(e.pointerId);renderDraft();
};
$('photo').onpointermove=e=>{if(!dragPoint||!rect)return;
  ground[dragPoint.idx]=position(e).map(v=>clamp(v,0,1));drawPhoto();
};
$('photo').onlostpointercapture=()=>dragPoint=null;


let angle=.23,elevation=.18,orbit=null;
function resetView(){angle=.23;elevation=.18}
$('resetView').onclick=()=>{resetView();draw()};
$('pose').onpointerdown=e=>{orbit=[e.clientX,e.clientY,angle,elevation];$('pose').setPointerCapture(e.pointerId)};
$('pose').onpointermove=e=>{if(orbit){
  angle=orbit[2]+(e.clientX-orbit[0])*.012;elevation=clamp(orbit[3]+(e.clientY-orbit[1])*.008,-.6,1.32);drawPose()
}};
$('pose').onlostpointercapture=()=>orbit=null;
$('com').onchange=()=>drawPose();
function drawPose(){
  const {c,w,h}=surface($('pose')),rig=page===3&&output?.report.motion;
  const src=comparison||m;
  const pts=rig?rig[i].map(([x,y,z])=>[x,z,-y]):src.poses[i];
  $('com').parentElement.hidden=!!rig;
  say('poseCaption',rig?'Sirius · 控制骨架':comparison?'原始骨架':raw()?'Dog · 原始骨架':'Dog · 优化骨架');
  const center=rig?pts[0]:[0,1,2].map(k=>[26,32,8,14].reduce((s,j)=>s+pts[j][k]/4,0));
  const scale=Math.min(w/1.86,h/1.15)/(rig?output.report.scale:1);
  const ca=Math.cos(angle),sa=Math.sin(angle),ce=Math.cos(elevation),se=Math.sin(elevation);
  function project([x,y,z]){
    x-=center[0];z-=center[2];
    return [w*.5+scale*(x*ca-z*sa),h*.81-scale*(y*ce-(x*sa+z*ca)*se)];
  }
  const step=rig ? .1 : .2;
  const gx=Math.round(center[0]/step),gz=Math.round(center[2]/step);
  for(let k=-12;k<=12;k++){
    const grid=(x,z)=>project([(gx+x)*step,0,(gz+z)*step]);
    line(c,grid(k,-12),grid(k,12),'#d9deea',.75);
    line(c,grid(-12,k),grid(12,k),'#d9deea',.75);
  }
  const p=pts.map(project);
  const parents=rig?(pts.length===20?[-1,0,1,0,0,0,0,0,16,17,18,19,4,5,6,7,12,13,14,15]:[-1,0,1,0,0,0,0,0,4,5,6,7]):src.parents;
  if(rig){
    // Route the neck and tail through the middle of each pair of leg roots.
    const midpoint=(a,b)=>p[a].map((v,k)=>(v+p[b][k])/2);
    const front=p.length,back=front+1;
    p.push(midpoint(4,5),midpoint(6,7));parents.push(0,0);
    parents[1]=parents[4]=parents[5]=front;
    parents[3]=parents[6]=parents[7]=back;
  }
  const far=rig?[5,7,9,11,13,15,17,19]:[8,9,10,11,12,13,25,26,27,28,29,30];
  const joints=p.map((_,j)=>j).filter(j=>parents[j]>=0&&(rig||j>1&&j<=44&&![40,41,42].includes(j)));
  for(const side of [true,false]){
    const group=joints.filter(j=>far.includes(j)===side);
    for(const j of group)line(c,p[parents[j]],p[j],side?'#8ba2c5':'#304d79',w>340?3.6:2.6);
    for(const j of group)dot(c,...p[j],w>340?2.9:2,side?'#9db1d0':'#426395');
  }
  const feet=rig?[8,9,10,11]:[35,29,17,11];
  if(!comparison)feet.forEach((j,k)=>dot(c,...p[j],mode==='contact'&&k===paw?7:4.5,colors[states[i][k]+1],'#506078'));
  if(!rig&&$('com').checked){
    const pos=src.com[i],a=project(pos),b=project([pos[0],0,pos[2]]);
    c.setLineDash([3,4]);line(c,a,b,'#c97d13',1.3);c.setLineDash([]);
    dot(c,...a,6,'#ffac2e');dot(c,...b,3,'#ffac2e');
  }
}
function draw(){if(m&&page!==1){drawPhoto();drawPose()}}
new ResizeObserver(draw).observe($('watch'));
openPage(1);
task(async()=>{
  await list();message();
  const q=new URLSearchParams(location.search);
  if(q.has('key'))await load(q.get('key'),q.get('vid')||'',q.get('frame'),q.get('tool'));
  if(m&&!raw()&&q.has('export')){
    const token=q.get('export');
    const report=await api('download?'+params({...id(),asset:'report',export:token}));
    if(report.source!==m.vid||report.motion?.length!==m.count)throw Error('导出与所选动作不匹配');
    $('rig').value=q.get('template')==='sirius-head'?'sirius-head':'sirius';
    output={id:token,report};openPage(3);
    history.replaceState(null,'','/?'+params({...id(),frame:m.first+i,export:token,template:$('rig').value}));
  }
});
