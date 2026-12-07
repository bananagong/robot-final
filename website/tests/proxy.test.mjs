import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { place } from '../public/robotwin-layout.js';

const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const scene={target:'red',controller:'direction',cubes:[
  {color:'red',x:-.02,y:0,yaw:0},
  {color:'yellow',x:.02,y:0,yaw:0},
  {color:'blue',x:0,y:-.1,yaw:0}
]};

test('gateway forwards direction controller so edge contact reaches expert validation',async()=>{
  let forwarded;
  const backend=createServer(async(req,res)=>{
    if(req.url==='/health'){
      res.writeHead(200,{'Content-Type':'application/json'});res.end(JSON.stringify({ready:true}));return;
    }
    let text='';for await(const chunk of req)text+=chunk;
    forwarded=JSON.parse(text);
    res.writeHead(201,{'Content-Type':'application/json'});res.end(JSON.stringify({id:'run_test',source:'expert'}));
  });
  backend.listen(0,'127.0.0.1');await once(backend,'listening');
  const backendPort=backend.address().port;
  const probe=net.createServer();probe.listen(0,'127.0.0.1');await once(probe,'listening');
  const appPort=probe.address().port;await new Promise(resolve=>probe.close(resolve));
  const app=spawn(process.execPath,['server.mjs'],{cwd:root,env:{...process.env,PORT:String(appPort),HOST:'127.0.0.1',ROBOT_BACKEND_URL:`http://127.0.0.1:${backendPort}`},stdio:'ignore'});
  try{
    const base=`http://127.0.0.1:${appPort}`;
    let ready=false;
    for(let i=0;i<50&&!ready;i++){
      try{ready=(await fetch(base+'/api/health')).ok;}catch{}
      if(!ready)await new Promise(resolve=>setTimeout(resolve,50));
    }
    assert.equal(ready,true,'gateway did not start');
    const response=await fetch(base+'/api/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(scene)});
    assert.equal(response.status,201);
    assert.equal((await response.json()).source,'expert');
    assert.equal(forwarded.controller,'direction');
    assert.deepEqual(forwarded.layout.xy,[[-.02,0],[.02,0],[0,-.1]]);
  }finally{
    app.kill();await new Promise(resolve=>app.once('exit',resolve));
    await new Promise(resolve=>backend.close(resolve));
  }
});

test('RoboTwin cloud jobs retain their origin for live updates, cancellation and replay',async t=>{
  const id='rw-'+'a'.repeat(32), oldId='b'.repeat(32);
  const calls=[];
  async function listen(handler){
    const server=createServer(handler);
    server.listen(0,'127.0.0.1'); await once(server,'listening');
    t.after(()=>new Promise(resolve=>server.close(resolve)));
    return 'http://127.0.0.1:'+server.address().port;
  }
  const local=await listen((req,res)=>{
    res.setHeader('Content-Type','application/json');
    if(req.url==='/health'){res.writeHead(503);res.end('{"ready":false}');}
    else {calls.push(['local',req.url]);res.end('{}');}
  });
  const cloud=await listen(async(req,res)=>{
    res.setHeader('Content-Type','application/json');
    if(req.url==='/health'){res.end('{"robotwin":{"ready":true}}');return;}
    let body='';for await(const chunk of req)body+=chunk;
    calls.push(['cloud',req.url,req.method,body&&JSON.parse(body)]);
    res.end(JSON.stringify({id}));
  });
  const probe=net.createServer();probe.listen(0,'127.0.0.1');await once(probe,'listening');
  const port=probe.address().port;await new Promise(resolve=>probe.close(resolve));
  const app=spawn(process.execPath,['server.mjs'],{cwd:root,env:{...process.env,PORT:String(port),
    HOST:'127.0.0.1',ROBOT_BACKEND_URL:local,ROBOTWIN_BACKEND_URL:cloud},stdio:'ignore'});
  t.after(()=>{app.kill();return once(app,'exit');});
  const base='http://127.0.0.1:'+port;
  let config;
  for(let i=0;i<60&&!config;i++){
    try{config=await(await fetch(base+'/api/config')).json();}catch{await new Promise(r=>setTimeout(r,50));}
  }
  assert.equal(config.modelStatus.ready,false);
  assert.equal(config.modelStatus.robotwin.ready,true);
  const scene=place(['hexagon','T'],'random',12);
  // Access a persisted ID before this gateway has submitted any job.
  assert.ok((await fetch(base+'/api/runs/'+id+'/video')).ok);
  await fetch(base+'/api/runs',{method:'POST',body:JSON.stringify(scene)});
  for(const action of ['events','cancel','result']){
    await fetch(base+'/api/runs/'+id+'/'+action,{method:action==='cancel'?'POST':'GET'});
  }
  await fetch(base+'/api/runs/'+oldId+'/result');
  assert.deepEqual(calls[1],['cloud','/runs','POST',scene]);
  assert.deepEqual(calls.map(c=>c.slice(0,2)),[
    ['cloud','/runs/'+id+'/video'],['cloud','/runs'],['cloud','/runs/'+id+'/events'],
    ['cloud','/runs/'+id+'/cancel'],['cloud','/runs/'+id+'/result'],['local','/runs/'+oldId+'/result']]);
});
