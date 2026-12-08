import {placementBoard} from './placement-board.js';
import {RECORD_LIMIT, STATUS_LABELS} from './records.js';
import {createWorld} from './world.js';

const $ = id => document.getElementById(id);
const board = $('pusht-editor');
let selected = 'block', placing = false;
const limits = {block: {x: [-.16, .01], y: [-.12, .12]}, goal: {x: [-.10, -.04], y: [-.035, .035]}};
const shape = [[-.01875,-.075],[.01875,-.075],[.01875,.0375],[.075,.0375],
               [.075,.075],[-.075,.075],[-.075,.0375],[-.01875,.0375]];
const manualDefault = {block: {x: -.145, y: -.065, yaw: .7}, goal: {x: -.07, y: 0}};
const recordKey = 'colorlift.pusht.runs.v1';

let manual = structuredClone(manualDefault);
let preview, world, current, stream, capability;
let view = 'editor';
let lastFrame;
let previewVersion = 0;
let starting = false;
let records = [];

try {
  const saved = JSON.parse(localStorage.getItem(recordKey) || '[]');
  if (Array.isArray(saved)) records = saved.filter(record => /^[a-f0-9]{32}$/.test(record?.id));
} catch {}

function setStatus(message) {
  $('pusht-status').textContent = message;
}

function mode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function seed() {
  const input = $('pusht-seed');
  if (!input.checkValidity()) throw new Error('请输入 0 到 4294967295 之间的整数种子');
  return input.valueAsNumber;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || '模型请求失败'), {status: response.status});
  return data;
}

function post(url, data) {
  return request(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
}

const editable = () => mode()==='manual' && view==='editor' && !current && !starting;
const pose = key => ({x:manual[key].x*1000,y:manual[key].y*1000,angle:(manual[key].yaw||0)*180/Math.PI});
function updatePose(key, value) {
  for (const axis of ['x','y']) {
    const [lo,hi]=limits[key][axis];
    manual[key][axis]=Math.min(hi,Math.max(lo,value[axis]/1000));
  }
  if(key==='block') manual.block.yaw=value.angle*Math.PI/180;
  syncManualInputs();
  draw();
}
const renderBoard = placementBoard(board,[-270,-215,115,215],{
  editable,
  place(at) {
    if(!placing)return false;
    if(['x','y'].some(axis=>at[axis]<limits[selected][axis][0]*1000 || at[axis]>limits[selected][axis][1]*1000)){
      setStatus('超出此物体的中心可摆放范围，请在虚线框内放置');return true;
    }
    placing=false;
    updatePose(selected,{...pose(selected),...at});
    setStatus('位置已更新');
    updateButtons();
    return true;
  },
  select(key) {selected=key;syncManualInputs();draw();return pose(key);},
  move:updatePose,
  finish(key,original,cancelled) {if(cancelled)updatePose(key,original);}
});
function draw(){
  const scene=mode()==='manual'?manual:preview;
  const pieces=scene?['goal','block'].map(key=>({
    id:key, x:scene[key].x*1000,y:scene[key].y*1000,angle:(scene[key].yaw||0)*180/Math.PI,
    color:key==='goal'?'#73926d':'#e77543',goal:key==='goal',rotatable:key==='block',
    points:shape.map(([x,y])=>[x*1000,y*1000])
  })):[];
  renderBoard(pieces,selected,editable());
  let range=board.querySelector('.pose-range');
  if(!range){
    range=document.createElementNS(board.namespaceURI,'rect');
    range.setAttribute('class','pose-range');
    board.insertBefore(range,board.querySelector('.board-pieces'));
  }
  const {x,y}=limits[selected];
  for(const [key,value] of Object.entries({x:x[0]*1000,y:-y[1]*1000,width:(x[1]-x[0])*1000,height:(y[1]-y[0])*1000,
    fill:'none',stroke:'#9aa98a','stroke-dasharray':'4 5',display:editable()?'inline':'none'}))range.setAttribute(key,value);
}
function syncManualInputs(){
  const p=pose(selected);
  for(const axis of ['x','y']){
    const input=$('pose-'+axis);
    [input.min,input.max]=limits[selected][axis].map(v=>v*1000);
    input.value=+p[axis].toFixed(3);
  }
  $('block-yaw').disabled=selected==='goal';
  $('block-yaw').value=p.angle;
  $('angle-value').textContent=selected==='goal'?'固定 0°':Math.round(p.angle)+'°';
  $('active-name').textContent=selected==='goal'?'目标轮廓':'T 块';
  for(const card of document.querySelectorAll('[data-select]')){
    card.classList.toggle('active',card.dataset.select===selected);
    card.setAttribute('aria-pressed',String(card.dataset.select===selected));
  }
}
function updateButtons() {
  const running = Boolean(current) || starting;
  $('pusht-options').disabled = running;
  $('pusht-run').disabled = running || placing || !capability?.ready || capability.busy;
  $('pusht-stop').hidden = !current;
  $('pusht-edit').hidden = running || view === 'editor';
}

function showView(next) {
  view = next;
  const editing = next === 'editor';
  $('pusht-workspace').classList.toggle('showing-run', !editing);
  board.toggleAttribute('hidden',!editing);
  $('pusht-controls').hidden = $('pusht-legend').hidden = !editing;
  $('pusht-live-stage').hidden = $('pusht-view-tabs').hidden = $('pusht-summary').hidden = $('pusht-metrics').hidden = editing;
  $('pusht-stage-title').textContent = editing ? '场景工作区' : '推块画面';
  $('pusht-birdview-pane').hidden = next !== 'birdview';
  $('pusht-world').hidden = next !== 'world';
  for (const button of document.querySelectorAll('[data-pusht-view]')) {
    const selected = button.dataset.pushtView === next;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  if (next === 'world') {
    const container = $('pusht-world');
    if (!world && !container.textContent) {
      try { world = createWorld(container, {pushT: true}); }
      catch { container.textContent = '浏览器无法启用三维渲染'; }
    }
    if (lastFrame) world?.applyFrame(lastFrame);
    world?.resize();
  }
  world?.setActive(next === 'world');
  if(editing)draw();
  updateButtons();
}

function showRun(scene) {
  lastFrame = null;
  const image = $('birdview');
  image.hidden = true;
  image.removeAttribute('src');
  $('pusht-camera-wait').textContent = '等待俯视画面';
  $('pusht-summary').textContent = `${scene.mode === 'manual' ? '手动摆放' : '随机场景'} · 种子 ${scene.seed}`;
  updateMetrics({});
  showView('birdview');
}

function idleStatus() {
  if (capability?.ready) return capability.busy ? 'GPU 正在执行任务' : '可以运行';
  return capability?.error || '等待模型服务';
}

async function refreshPreview(useAsManual = false) {
  const version = ++previewVersion;
  try {
    const value = await post('/api/pusht/scene', {seed: seed()});
    if (version !== previewVersion) return;
    preview = value;
    if (useAsManual) {
      manual = structuredClone(value);
      syncManualInputs();
    }
    draw();
  } catch (error) {
    if (version === previewVersion && view === 'editor') setStatus(error.message);
  }
}

function saveRecords() {
  try { localStorage.setItem(recordKey, JSON.stringify(records)); }
  catch {}
}

function renderRecords() {
  $('pusht-empty').hidden = records.length > 0;
  const list = $('pusht-records');
  list.replaceChildren();
  for (const record of records) {
    const item = document.createElement('li');
    const summary = document.createElement('span');
    const label = record.scene?.mode === 'manual' ? '手动摆放' : '随机场景';
    const status = record.success === true ? '成功' : STATUS_LABELS[record.status] || '运行中';
    const reason = {horizon: '达到步数上限', safety_limit: '触发仿真限制'}[record.termination];
    summary.textContent = [new Date(record.time).toLocaleString(), label, '种子 ' + record.scene?.seed, status,
      reason, record.steps === undefined ? '' : record.steps + ' 步',
      Number.isFinite(record.max_coverage) ? percent(record.max_coverage) : ''].filter(Boolean).join(' · ');
    item.append(summary);
    if (record.video) {
      const play = document.createElement('button');
      play.className = 'button secondary';
      play.textContent = '回看录像';
      play.onclick = () => {
        $('pusht-replay-status').textContent = '';
        const video = $('pusht-replay');
        video.src = '/api/runs/' + record.id + '/video';
        video.hidden = false;
        video.play().catch(() => {});
      };
      item.append(play);
    }
    list.append(item);
  }
}

const percent = value => (value * 100).toFixed(2) + '%';
function updateMetrics(frame) {
  $('coverage').textContent = Number.isFinite(frame.coverage) ? percent(frame.coverage) : '—';
  $('peak').textContent = Number.isFinite(frame.max_coverage) ? percent(frame.max_coverage) : '—';
  $('tilt').textContent = Number.isFinite(frame.tilt) ? frame.tilt.toFixed(3) + ' rad' : '—';
  $('steps').textContent = frame.step ?? '—';
}

function complete(result) {
  stream?.close();
  stream = null;
  Object.assign(current, result);
  current = null;
  $('pusht-stop').disabled = false;
  if (result.status === 'error' && !lastFrame && !result.steps) {
    showView('editor');
  } else {
    if (!lastFrame) $('pusht-camera-wait').textContent = '本局没有收到实时画面';
    updateMetrics({...lastFrame,
      step: result.steps ?? lastFrame?.step,
      coverage: result.final_coverage ?? lastFrame?.coverage,
      tilt: result.final_tilt ?? lastFrame?.tilt,
      max_coverage: result.max_coverage ?? lastFrame?.max_coverage});
  }
  setStatus(result.message || STATUS_LABELS[result.status] || '运行结束');
  saveRecords();
  renderRecords();
  updateButtons();
  refreshHealth();
}

function connect(record) {
  current = record;
  updateButtons();
  stream = new EventSource('/api/runs/' + record.id + '/events');
  stream.addEventListener('frame', event => {
    const frame = JSON.parse(event.data);
    lastFrame = frame;
    if (!$('pusht-stop').disabled) setStatus('模型运行中');
    if (frame.cameras?.birdview) {
      const image = $('birdview');
      image.src = frame.cameras.birdview;
      image.hidden = false;
    }
    if (view === 'world') world?.applyFrame(frame);
    updateMetrics(frame);
  });
  stream.addEventListener('done', event => complete(JSON.parse(event.data)));
  stream.onerror = async () => {
    setStatus('正在重新连接运行');
    try {
      const result = await request('/api/runs/' + record.id + '/result');
      if (current === record) complete(result);
    } catch (error) {
      if (current === record && error.status === 404) complete({status: 'interrupted', message: '运行已过期或模型服务已重启'});
    }
  };
}

async function refreshHealth() {
  const previous = capability;
  try {
    const config = await request('/api/config');
    capability = config.modelStatus?.pusht || {error: config.modelStatus?.error || '请从模型网站启动 ACT-PushT'};
  } catch {
    capability = {error: '模型服务无法连接'};
  }
  $('pusht-service').textContent = capability.ready ? 'Vision‑ACT v3' : '模型未就绪';
  $('pusht-service').title = capability.error || '';
  const status = $('pusht-status').textContent;
  if (view === 'editor' && ['等待模型服务', '可以运行', 'GPU 正在执行任务', previous?.error].includes(status)) {
    setStatus(idleStatus());
  }
  updateButtons();
}

for(const card of document.querySelectorAll('[data-select]')) card.onclick=()=>{
  selected=card.dataset.select; placing=true;syncManualInputs();draw();
  updateButtons();
  setStatus('点击桌面放置'+$('active-name').textContent+'，Esc 取消');
};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&placing){placing=false;updateButtons();setStatus(idleStatus());}});
for(const axis of ['x','y']) $('pose-'+axis).onchange=e=>{
  placing=false;
  updateButtons();
  if(e.target.value===''||!e.target.checkValidity()){setStatus('坐标超出摆放范围');syncManualInputs();return;}
  updatePose(selected,{...pose(selected),[axis]:e.target.valueAsNumber});
};
$('block-yaw').oninput=e=>{
  placing=false;
  updateButtons();
  updatePose('block',{...pose('block'),angle:e.target.valueAsNumber});
};
document.querySelectorAll('input[name="mode"]').forEach(input => input.addEventListener('change', () => {
  placing=false;
  $('pusht-manual').hidden = mode() !== 'manual';
  updateButtons();
  setStatus(editable()?'点物体卡片放置，拖动物体或旋转弧调整姿态。':idleStatus());
  draw();
}));
$('pusht-seed').addEventListener('change', () => refreshPreview());
$('pusht-random').onclick = () => {
  $('pusht-seed').value = crypto.getRandomValues(new Uint32Array(1))[0];
  refreshPreview(mode() === 'manual');
};
$('pusht-run').onclick = async () => {
  starting = true;
  updateButtons();
  try {
    const scene = {task: 'PushT', mode: mode(), seed: seed()};
    if (scene.mode === 'manual') {
      Object.assign(scene, structuredClone(manual));
      ++previewVersion;
    }
    showRun(scene);
    setStatus('正在准备仿真，首次加载模型可能需要一些时间');
    const {id} = await post('/api/runs', scene);
    const record = {id, scene, time: new Date().toISOString(), status: 'running'};
    records = [record, ...records].slice(0, RECORD_LIMIT);
    saveRecords();
    renderRecords();
    connect(record);
  } catch (error) {
    showView('editor');
    setStatus(error.message);
  } finally {
    starting = false;
    updateButtons();
  }
};
for (const button of document.querySelectorAll('[data-pusht-view]')) {
  button.onclick = () => showView(button.dataset.pushtView);
}
$('pusht-edit').onclick = () => {
  showView('editor');
  setStatus(idleStatus());
  $('pusht-seed').focus({preventScroll: true});
};
$('pusht-stop').onclick = async () => {
  const record = current;
  if (!record) return;
  $('pusht-stop').disabled = true;
  setStatus('正在停止仿真');
  try {
    await post('/api/runs/' + record.id + '/cancel', {});
  } catch (error) {
    if (current !== record) return;
    $('pusht-stop').disabled = false;
    setStatus(error.message);
  }
};
$('pusht-replay').onerror = () => {
  $('pusht-replay-status').textContent = '录像暂不可播放，可从运行输出目录打开原始视频。';
};

syncManualInputs();
renderRecords();
const pending = records.find(record => record.status === 'running');
if (pending) {
  const {scene} = pending;
  $('pusht-seed').value = scene.seed;
  if (scene.mode === 'manual') {
    document.querySelector('input[value="manual"]').checked = true;
    $('pusht-manual').hidden = false;
    manual = {block: scene.block, goal: scene.goal};
    syncManualInputs();
  }
  showRun(scene);
  setStatus('正在重新连接运行');
  connect(pending);
}
draw();
refreshHealth();
refreshPreview();
setInterval(refreshHealth, 2500);
