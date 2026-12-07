// Exterior boundaries of the release's teacher-frozen SHAPES, in millimetres.
export const shapes = new Map([
  ['T', ['T 形', [[-90,65],[90,65],[90,15],[25,15],[25,-95],[-25,-95],[-25,15],[-90,15]]]],
  ['L', ['L 形', [[-55,75],[-15,75],[-15,-25],[65,-25],[65,-65],[-55,-65]]]],
  ['cross', ['十字形', [[-20,70],[20,70],[20,20],[70,20],[70,-20],[20,-20],[20,-70],[-20,-70],[-20,-20],[-70,-20],[-70,20],[-20,20]]]],
  ['rectangle', ['长方形', [[-65,-29],[65,-29],[65,29],[-65,29]]]],
  ['square', ['正方形', [[-47,-47],[47,-47],[47,47],[-47,47]]]],
  ['triangle', ['三角形', [[-65,-45],[58,-41],[-18,66]]]],
  ['pentagon', ['五边形', [[-61,-45],[51,-45],[67,12],[12,68],[-52,39]]]],
  ['trapezoid', ['梯形', [[-66,-45],[57,-45],[34,52],[-44,52]]]],
  ['hexagon', ['六边形', [[-67,-12],[-36,-57],[43,-49],[66,8],[24,59],[-37,47]]]],
  ['asymmetric', ['非对称形', [[-60,-40],[78,-40],[78,-8],[40,-8],[40,40],[-60,40]]]]
]);
export const unseen = new Set(['trapezoid','hexagon','asymmetric']);
export function polygon(shape, {x,y,angle}) {
  const a = angle * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return shapes.get(shape)[1].map(([u,v]) => [x+c*u-s*v, y+s*u+c*v]);
}
function cross(a,b,p) { return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]); }
function contains(poly, [x,y]) {
  let inside = false;
  for (let i=0,j=poly.length-1; i<poly.length; j=i++) {
    const [a,b]=poly[i], [c,d]=poly[j];
    if ((b>y)!==(d>y) && x < (c-a)*(y-b)/(d-b)+a) inside=!inside;
  }
  return inside;
}
function intersects(a,b,c,d) {
  for (const k of [0,1]) {
    if (Math.max(a[k],b[k])+1e-8 < Math.min(c[k],d[k]) || Math.max(c[k],d[k])+1e-8 < Math.min(a[k],b[k])) return false;
  }
  return cross(a,b,c)*cross(a,b,d)<=0 && cross(c,d,a)*cross(c,d,b)<=0;
}
function collides(a,b) {
  return contains(a,b[0]) || contains(b,a[0]) || a.some((p,i) =>
    b.some((q,j) => intersects(p,a[(i+1)%a.length],q,b[(j+1)%b.length])));
}
export function validate(scene) {
  if (scene.task!=='RoboTwin' || !['normal','random'].includes(scene.mode)) throw Error('场景模式无效');
  if (!Number.isInteger(scene.seed) || scene.seed<0 || scene.seed>4294967295) throw Error('种子须为 0 至 4294967295 的整数');
  const items=scene.objects;
  if (!Array.isArray(items) || items.length<1 || items.length>3) throw Error('请选择 1 至 3 种物块');
  if (new Set(items.map(o=>o.shape)).size!==items.length) throw Error('每种形状只能放一件');
  const existing={start:[],goal:[]};
  for (const item of items) {
    if (!shapes.has(item.shape)) throw Error('未知的物块形状');
    for (const key of ['start','goal']) {
      const pose=item[key], label=shapes.get(item.shape)[0]+(key==='goal'?'目标':'物块');
      if (!pose || ![pose.x,pose.y,pose.angle].every(Number.isFinite) || Math.abs(pose.angle)>180) throw Error(label+'坐标或角度无效');
      const points=polygon(item.shape,pose);
      if (points.some(([x,y])=>x < -250 || x > 250 || y < -300 || y > 220)) throw Error(label+'超出桌面');
      if (existing[key].some(other=>collides(points,other))) throw Error(label+'与其他'+(key==='goal'?'目标':'物块')+'重叠或贴边');
      existing[key].push(points);
    }
  }
  return scene;
}
function generator(seed) {
  let state=seed>>>0;
  return ()=>{ state=(Math.imul(state,1664525)+1013904223)>>>0; return state/4294967296; };
}
// Both modes send explicit poses. Only random mode samples them.
export function place(shapesSelected, mode, seed, previous=[]) {
  if (shapesSelected.length<1 || shapesSelected.length>3) throw Error('请选择 1 至 3 种物块');
  if (new Set(shapesSelected).size!==shapesSelected.length) throw Error('每种形状只能放一件');
  if (!shapesSelected.every(s=>shapes.has(s))) throw Error('未知的物块形状');
  if (!Number.isInteger(seed) || seed<0 || seed>4294967295) throw Error('种子须为 0 至 4294967295 的整数');
  const scene={task:'RoboTwin',mode,seed,objects:[]};
  const random=generator(seed);
  const slots=[[0,-145,0,90],[-146,-120,-146,75],[145,-120,145,75]];
  for (const shape of shapesSelected) {
    const keep=mode==='normal' && previous.find(o=>o.shape===shape);
    if (keep) scene.objects.push(structuredClone(keep));
  }
  for (const shape of shapesSelected.filter(s=>!scene.objects.some(o=>o.shape===s))) {
    let added=false;
    const randomPose=()=>({x:Math.round(random()*370-185),y:Math.round(random()*340-210),angle:Math.round(random()*360-180)});
    for (let i=0;i<2000 && !added;i++) {
      let start,goal;
      if (mode==='normal' && i<slots.length) {
        const [x,y,gx,gy]=slots[i]; start={x,y,angle:0}; goal={x:gx,y:gy,angle:0};
      } else {
        start=randomPose(); goal=randomPose();
        if (Math.hypot(start.x-goal.x,start.y-goal.y)<55) continue;
      }
      const item={shape,start,goal};
      try { validate({...scene,objects:[...scene.objects,item]}); }
      catch { continue; }
      scene.objects.push(item); added=true;
    }
    if (!added) throw Error('未找到可用位置，请调整布局或更换种子');
  }
  return validate(scene);
}
