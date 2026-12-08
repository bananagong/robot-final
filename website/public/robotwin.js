import {placementBoard} from './placement-board.js';
import {shapes, unseen, place, validate} from './robotwin-layout.js';

const $=id=>document.getElementById(id);
const palette=['#b85d30','#497c67','#526eb0'];
const storage='colorlift.robotwin.records.v1';
let scene=place(['T'],'normal',30200000), selected='T', endpoint='start', pending=null;
let view='editor', health={}, stream=null, runId=null, busySubmitting=false;
let records=[];
try { records=JSON.parse(localStorage.getItem(storage)) || []; } catch {}
const name=s=>shapes.get(s)[0];
const item=()=>scene.objects.find(o=>o.shape===selected);
const notice=msg=>{ $('status').textContent=msg; };
function svg(tag,attrs) {
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
  return el;
}
const renderBoard=placementBoard($('board'),[-250,-300,250,220],{
  editable:()=>scene.mode==='normal' && view==='editor' && !busySubmitting,
  place(at){
    if(!pending)return false;
    try {
      const keys=scene.objects.map(o=>o.shape);
      const next=keys.includes(pending)?structuredClone(scene):place([...keys,pending],'normal',scene.seed,scene.objects);
      const added=next.objects.find(o=>o.shape===pending);
      added.start={...added.start,...at};
      validate(next);
      scene=next;selected=pending;endpoint='start';pending=null;
      notice('已放置'+name(selected));
    } catch(error){ notice(error.message+'，请选择其他位置'); }
    options();return true;
  },
  select(id){
    [selected,endpoint]=id.split(':');options();return item()[endpoint];
  },
  move(id,pose){
    item()[endpoint]=pose;
    for(const key of ['x','y','angle']) $(key).value=pose[key];
    $('degrees').textContent=pose.angle+'°';
    paint();
  },
  finish(id,old,cancelled){
    const next=item()[endpoint];item()[endpoint]=old;
    if(cancelled)options();else setPose(next);
  }
});
function paint(){
  const pieces=[];
  for(const kind of ['goal','start'])scene.objects.forEach((obj,i)=>{
    pieces.push({...obj[kind],id:obj.shape+':'+kind,points:shapes.get(obj.shape)[1],
                color:palette[i],goal:kind==='goal',rotatable:true});
  });
  renderBoard(pieces,selected+':'+endpoint,scene.mode==='normal'&&!pending);
}
function options() {
  const fixed=scene.mode==='random';
  $('random-settings').hidden=!fixed;
  $('properties').hidden=fixed||!item();
  $('count').textContent=scene.objects.length+' / 3';
  $('which').replaceChildren(...scene.objects.map((o,i)=>new Option((i+1)+' · '+name(o.shape),o.shape)));
  $('which').value=selected; $('endpoint').value=endpoint;
  if (item()) {
    const p=item()[endpoint];
    for (const key of ['x','y','angle']) $(key).value=p[key];
    $('degrees').textContent=p.angle+'°';
  }
  for (const b of $('palette').querySelectorAll('button')) {
    const on=scene.objects.some(o=>o.shape===b.dataset.shape);
    b.classList.toggle('active',pending===b.dataset.shape||(!pending&&on&&selected===b.dataset.shape));
    b.classList.toggle('placed',on);
    b.querySelector('.palette-state').textContent=on?'已放置':'点击放置';
    b.setAttribute('aria-pressed',String(on||pending===b.dataset.shape)); b.disabled=!on&&scene.objects.length>=3;
  }
  paint(); availability();
}
function availability() {
  let error='';
  try {
    validate(scene);
    if (scene.mode==='random' && $('seed').valueAsNumber!==scene.seed) throw Error('请输入有效种子');
  } catch(e) { error=e.message; }
  const reason=(pending?'请点击桌面完成摆放，或按 Esc 取消':'') || error || (!health.ready && (health.error||'正在连接模型服务')) || (health.busy && 'GPU 正在执行另一局');
  $('run').disabled=Boolean(reason)||busySubmitting||view!=='editor';
  $('availability').textContent=reason || '由规划器选择顺序，全部到位后完成。';
  $('service').textContent=health.ready?(health.busy?'GPU 使用中':'RoboTwin 就绪'):'模型未就绪';
}
async function check() {
  try {
    const c=await (await fetch('/api/config',{signal:AbortSignal.timeout(5000)})).json();
    health=c.modelStatus?.robotwin || {error:c.modelStatus?.error || (c.backendConfigured?'当前后端未接入 RoboTwin':'编辑模式 · 请启动模型网站以运行')};
  } catch { health={error:'模型服务无法连接'}; }
  availability();
}
function layout(keys,mode=scene.mode,seed=mode==='random'?$('seed').valueAsNumber:scene.seed,keep=scene.objects) {
  try {
    scene=keys.length?place(keys,mode,seed,keep):{task:'RoboTwin',objects:[],mode,seed};
    if (!keys.includes(selected)) selected=keys.at(-1);
    notice(mode==='random'?'同一种子和选中的物块可复现此布局。':'拖动实心物块或虚线目标，可在右侧调整朝向。');
  } catch(e) {notice(e.message);}
  options();
}
for (const held of [false,true]) {
  const title=document.createElement('h3'); title.textContent=held?'未见形状':'训练形状';
  const grid=document.createElement('div'); grid.className='shape-grid'; $('palette').append(title,grid);
  for (const [key,[label,points]] of shapes) {
    if (unseen.has(key)!==held) continue;
    const b=document.createElement('button'); b.type='button'; b.className='palette-card'; b.dataset.shape=key;
    const icon=svg('svg',{viewBox:'-100 -100 200 200','aria-hidden':'true'});
    icon.append(svg('polygon',{points:points.map(([x,y])=>[x,-y].join(',')).join(' '),fill:'currentColor'}));
    const title=document.createElement('strong'); title.textContent=label;
    const state=document.createElement('span'); state.className='palette-state';
    b.append(icon,title,state); grid.append(b);
    b.onclick=()=>{
      if(scene.mode==='normal'){
        if(scene.objects.some(o=>o.shape===key)){
          pending=null;selected=key;endpoint='start';
          notice('已选中'+label+'，拖动可重新摆放');options();return;
        }
        pending=key;
        notice('点击桌面放置'+label+'，Esc 取消');
        options();return;
      }
      let keys=scene.objects.map(o=>o.shape);
      if (keys.includes(key)) keys=keys.filter(k=>k!==key);
      else {keys.push(key);selected=key;}
      layout(keys);
    };
  }
}
document.querySelectorAll('[name=mode]').forEach(r=>r.onchange=()=>{
  pending=null; $('seed').value=scene.seed;
  layout(scene.objects.map(o=>o.shape),r.value,scene.seed,[]);
});
$('seed').oninput=()=>layout(scene.objects.map(o=>o.shape),'random',$('seed').valueAsNumber,[]);
$('shuffle').onclick=()=>{ $('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]; $('seed').oninput(); };
$('which').onchange=()=>{pending=null;selected=$('which').value;options();};
$('endpoint').onchange=()=>{pending=null;endpoint=$('endpoint').value;options();};
function setPose(p) {
  const o=item(), old=o[endpoint]; o[endpoint]=p;
  try { validate(scene); notice('已更新 '+name(o.shape)+(endpoint==='start'?'的位置':'的目标')); }
  catch(e) {o[endpoint]=old;notice(e.message);}
  options();
}
for (const k of ['x','y','angle']) $(k)[k==='angle'?'oninput':'onchange']=()=>setPose({...item()[endpoint],[k]:$(k).valueAsNumber});
$('remove-piece').onclick=()=>{
  pending=null;
  layout(scene.objects.filter(o=>o.shape!==selected).map(o=>o.shape));
};
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&pending){pending=null;notice('已取消摆放');options();}
});
async function request(path, data) {
  const r=await fetch(path,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const v=await r.json(); if(!r.ok) throw Object.assign(Error(v.error||'请求失败'),{status:r.status}); return v;
}
function stage(v) {
  view=v; const editing=v==='editor';
  $('controls').hidden=!editing; $('board').toggleAttribute('hidden',!editing); $('legend').hidden=!editing;
  $('live').hidden=editing; $('metrics').hidden=editing; $('stop').hidden=v!=='running'; $('edit').hidden=v!=='done';
  $('workspace').classList.toggle('showing-run',!editing); $('stage-title').textContent=editing?'场景工作区':'RoboTwin 全桌相机';
  availability();
}
function metrics(f) {
  const active=Number.isInteger(f.active)?scene.objects[f.active]:null;
  const values=[['规划步数',f.step??0],['已到位',f.objects?.length?f.objects.filter(o=>o.done).length+' / '+scene.objects.length:'—'],
    ['当前目标',active?name(active.shape):'—'],['动作',f.park?'临时移位':active?'推向目标':'—']];
  for (const o of f.objects||[]) values.push([name(o.shape),(o.coverage*100).toFixed(1)+'%'+(o.done?' · 到位':'')]);
  $('metrics').replaceChildren(...values.map(([k,v])=>{const d=document.createElement('div'),s=document.createElement('strong');s.textContent=v;d.append(k,s);return d;}));
}
function history() {
  $('empty').hidden=records.length>0; $('records').replaceChildren();
  for (const r of records) {
    const li=document.createElement('li'), info=document.createElement('span');
    info.textContent=r.scene.objects.map(o=>name(o.shape)).join('、')+' · '+r.message+' · 种子 '+r.scene.seed;
    li.append(info);
    if (r.video) {
      const b=document.createElement('button'); b.className='button secondary'; b.textContent='回放录像';
      b.onclick=()=>{ $('replay').hidden=false; $('replay').src='/api/runs/'+r.run_id+'/video'; $('replay').play().catch(()=>{}); }; li.append(b);
    }
    const detail=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');
    summary.textContent='布局与逐件结果'; pre.textContent=JSON.stringify({布局:r.scene,逐件结果:r.objects,终止原因:r.termination},null,2);
    detail.append(summary,pre); li.append(detail); $('records').append(li);
  }
}
function complete(result) {
  if(view!=='running')return;
  stream?.close(); stream=null; stage('done'); notice(result.message); metrics({step:result.steps,objects:result.objects});
  if ($('camera').hidden) $('camera-state').textContent='本局没有相机画面';
  records=[result,...records.filter(r=>r.run_id!==result.run_id)].slice(0,30);
  try {localStorage.setItem(storage,JSON.stringify(records));sessionStorage.removeItem(storage);}catch{} history(); check();
}
function watch(id) {
    runId=id; $('camera').hidden=true; $('camera').removeAttribute('src'); $('stop').disabled=false;
    $('camera-state').hidden=false; $('camera-state').textContent='正在等待 SAPIEN 相机画面…';
    stage('running'); metrics({}); notice('正在初始化场景…');
    const url='/api/runs/'+runId;
    stream=new EventSource(url+'/events');
    stream.addEventListener('frame',e=>{
      const f=JSON.parse(e.data); metrics(f); notice(scene.objects.map(o=>name(o.shape)).join('、')+' · 种子 '+scene.seed);
      if(f.image){$('camera').src=f.image; $('camera').hidden=false; $('camera-state').hidden=true;}
    });
    stream.addEventListener('done',e=>complete(JSON.parse(e.data)));
    stream.onerror=async()=>{
      if(view!=='running')return;
      try {
        const result=await request(url+'/result');
        if(runId===id)complete(result);
      } catch(e) {
        if (view!=='running'||runId!==id) return;
        if(e.status===404) {
          stream.close(); stream=null; stage('done'); notice('服务端已找不到本局，可返回编辑场景');
          $('camera-state').textContent='本局没有相机画面';
          try {sessionStorage.removeItem(storage);}catch{}
        } else notice('正在重新连接本局运行…');
      }
    };
}
$('run').onclick=async()=>{
  busySubmitting=true; availability();
  $('controls').inert=true; $('board').style.pointerEvents='none';
  try {
    const r=await request('/api/runs',validate(scene));
    try {sessionStorage.setItem(storage,JSON.stringify({id:r.id,scene}));}catch{}
    watch(r.id);
  } catch(e) {notice(e.message);check();}
  finally {busySubmitting=false;$('controls').inert=false;$('board').style.pointerEvents='';availability();}
};
$('stop').onclick=async()=>{
  $('stop').disabled=true;
  try {await request('/api/runs/'+runId+'/cancel',{}); if(view==='running')notice('正在停止并保存录像…');}
  catch(e){notice(e.message);$('stop').disabled=false;}
};
$('edit').onclick=()=>{stage('editor'); options(); notice('已恢复开局布局');};
options(); history(); notice('拖动实心物块或虚线目标，可在右侧调整朝向。'); check(); setInterval(check,6000);
try {
  const pending=JSON.parse(sessionStorage.getItem(storage));
  if(pending?.id) {
    scene=validate(pending.scene); selected=scene.objects[0].shape; $('seed').value=scene.seed;
    document.querySelector('[name=mode][value="'+scene.mode+'"]').checked=true;
    options(); watch(pending.id);
  }
} catch {}
