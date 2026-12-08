// Table coordinates are millimetres with +Y pointing away from the user.
export function placementBoard(board, bounds, handlers) {
  const [left, bottom, right, top] = bounds;
  const width = right - left, height = top - bottom;
  const unit = Math.max(width, height) / 500;
  const pad = 42 * unit;
  board.setAttribute('viewBox', [left-pad,-top-pad,width+2*pad,height+2*pad].join(' '));
  board.innerHTML = `<defs><pattern id="placement-grid" width="${20*unit}" height="${20*unit}" patternUnits="userSpaceOnUse">
    <path d="M ${20*unit} 0 H 0 V ${20*unit}" fill="none" stroke="#e2e5df" stroke-width="${unit}"/></pattern></defs>
    <rect x="${left-12*unit}" y="${-top-12*unit}" width="${width+24*unit}" height="${height+24*unit}" rx="${12*unit}" fill="#fafbf7" stroke="#d8ddd4"/>
    <rect x="${left}" y="${-top}" width="${width}" height="${height}" fill="url(#placement-grid)" stroke="#b9c3af" stroke-dasharray="4 5"/>
    <path d="M ${left} 0 H ${right} M 0 ${-top} V ${-bottom}" fill="none" stroke="#c7cebf" stroke-dasharray="4 6"/>
    <g class="board-axis" font-size="${10*unit}"><text x="${left}" y="${-bottom+27*unit}">${left}</text>
    <text x="${right}" y="${-bottom+27*unit}" text-anchor="end">X · ${right} mm</text>
    <text x="${left}" y="${-top-19*unit}">Y · ${top} mm</text></g><g class="board-pieces"></g>`;
  const layer = board.querySelector('.board-pieces');
  let gesture;
  function element(tag, attributes) {
    const node = document.createElementNS(board.namespaceURI, tag);
    for (const [key,value] of Object.entries(attributes)) node.setAttribute(key,value);
    return node;
  }
  function point(event) {
    const p = new DOMPoint(event.clientX,event.clientY).matrixTransform(board.getScreenCTM().inverse());
    return {x:Math.round(p.x), y:Math.round(-p.y)};
  }
  function draw(pieces, active, editable) {
    layer.replaceChildren();
    for (const p of pieces) {
      const g = element('g',{'data-piece':p.id, transform:`translate(${p.x} ${-p.y}) rotate(${-p.angle})`});
      g.append(element('polygon',{points:p.points.map(([x,y])=>[x,-y].join(',')).join(' '),
        fill:p.color,'fill-opacity':p.goal ? .09 : .92,stroke:p.color,'stroke-width':2*unit,
        'stroke-dasharray':p.goal?'6 4':'none',class:p.goal?'goal-outline':'solid-piece'}));
      const selected = editable && p.id===active;
      if (selected) {
        const xs=p.points.map(v=>v[0]), ys=p.points.map(v=>-v[1]);
        const margin=5*unit, x=Math.min(...xs)-margin, y=Math.min(...ys)-margin;
        g.append(element('rect',{x,y,width:Math.max(...xs)+margin-x,height:Math.max(...ys)+margin-y,
          rx:4*unit,fill:'none',stroke:'#69765e','stroke-dasharray':'4 4','pointer-events':'none'}));
        if (p.rotatable) {
          const r=Math.max(...p.points.map(v=>Math.hypot(...v)))+10*unit;
          const d=`M ${-.65*r} ${-.76*r} A ${r} ${r} 0 0 1 ${.65*r} ${-.76*r}`;
          g.append(element('path',{d,class:'rotation-visible'}),element('path',{d,class:'rotation-hit','data-rotate':'true'}));
        }
      }
      layer.append(g);
    }
  }
  const angle=(p,c)=>Math.atan2(p.y-c.y,p.x-c.x)*180/Math.PI;
  board.onpointerdown=event=>{
    if (event.button!==0 || !handlers.editable() || gesture) return;
    const at=point(event);
    if (handlers.place(at)) return;
    const id=event.target.closest('[data-piece]')?.dataset.piece;
    if (!id) return;
    const rotation=Boolean(event.target.closest('[data-rotate]'));
    const original=handlers.select(id);
    gesture={pointer:event.pointerId,id,at,original:{...original},rotation};
    board.setPointerCapture(event.pointerId);
  };
  board.onpointermove=event=>{
    if (event.pointerId!==gesture?.pointer) return;
    const {id,at,original,rotation}=gesture, p=point(event);
    const pose=rotation ? {...original,angle:Math.round(((original.angle+angle(p,original)-angle(at,original)+540)%360)-180)} :
      {...original,x:original.x+p.x-at.x,y:original.y+p.y-at.y};
    handlers.move(id,pose);
  };
  function finish(event) {
    if (event.pointerId!==gesture?.pointer) return;
    const {id,original}=gesture;
    gesture=null;
    handlers.finish(id,original,event.type!=='pointerup');
  }
  board.onpointerup=board.onpointercancel=board.onlostpointercapture=finish;
  return draw;
}
