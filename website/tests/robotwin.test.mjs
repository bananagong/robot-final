import test from 'node:test';
import assert from 'node:assert/strict';
import {place, shapes, unseen, validate} from '../public/robotwin-layout.js';

test('all ten shapes across single, pair and triple layouts, repeatable selection and poses',()=>{
  const keys=[...shapes.keys()];
  assert.equal(keys.length,10);
  assert.equal(unseen.size,3);
  for(let i=0;i<keys.length;i++) for(let j=i;j<keys.length;j++) for(let k=j;k<keys.length;k++) {
    const selected=[...new Set([keys[i],keys[j],keys[k]])];
    for(const mode of ['normal','random']) {
      const scene=place(selected,mode,30200000);
      assert.deepEqual(scene.objects.map(o=>o.shape),selected);
      assert.deepEqual(validate(scene),place(selected,mode,30200000));
    }
  }
});

test('reject duplicate, fourth, out-of-bounds and overlapping endpoints; allow crossed routes',()=>{
  assert.throws(()=>place(['T','T'],'normal',5));
  assert.throws(()=>place(['T','L','cross','square'],'normal',5));
  const scene=place(['hexagon','asymmetric'],'normal',0);
  const [a,b]=scene.objects;
  a.goal={...b.start}; b.goal={...a.start}; validate(scene);
  b.goal={...a.goal}; assert.throws(()=>validate(scene),/目标.*重叠/);
  a.start.x=249; assert.throws(()=>validate(scene),/超出/);
});

test('adding another shape preserves manual edits',()=>{
  const a=place(['T'],'normal',1);
  a.objects[0].goal.angle=63;
  assert.deepEqual(place(['T','trapezoid'],'normal',1,a.objects).objects[0],a.objects[0]);
});
