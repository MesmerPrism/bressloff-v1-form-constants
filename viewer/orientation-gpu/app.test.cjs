// Minimal DOM simulation for controller tests. No browser or GPU is involved.
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const M=require('./model.js');

function boot(gpu){
  const html=fs.readFileSync(__dirname+'/index.html','utf8');
  const elements={}, pending=new Map();
  let ticket=0;
  for(const [,id] of html.matchAll(/id="([^"]+)"/g)){
    const ctx={canvas:{width:32},createImageData:n=>({data:new Uint8ClampedArray(n*n*4)}),
      putImageData(){},fillRect(){},clearRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},arc(){},fill(){}};
    elements[id]={width:32,style:{},classList:{toggle(){}},getContext:()=>ctx,setAttribute(){}};
  }
  elements.parameters.elements={aperture:{value:'60'}};
  elements.seed.validity={valid:true};
  for(const [key,value] of Object.entries({initial:'mixed',seed:37,gain:1.02,dt:.35,drive:0,display:'orientation'}))
    elements[key].value=value;
  const doc={getElementById:id=>elements[id]};
  vm.runInNewContext(fs.readFileSync(__dirname+'/app.js','utf8'),{
    document:doc,
    window:{orientationField:M,orientationGpu:{create:gpu}},
    requestAnimationFrame:cb=>{pending.set(++ticket,cb);return ticket;},
    cancelAnimationFrame:id=>pending.delete(id)
  });
  return {elements,doc,pending};
}
test('Unavailable GPU falls back to CPU, starts paused, steps and resets',()=>{
  const {elements:e,pending,doc}=boot(()=>{throw Error('unavailable');});
  assert.equal(pending.size,0);
  assert.match(e.engine.textContent,/CPU/);
  assert.match(e.check.textContent,/unavailable/);
  const start=e.rms.textContent;
  e.step.onclick();
  assert.equal(e.count.textContent,1);
  assert.notEqual(start,e.rms.textContent);
  e.restart.onclick();
  assert.equal(e.count.textContent,0);
  assert.equal(start,e.rms.textContent);
  e.run.onclick();
  e.run.onclick();
  e.run.onclick();
  assert.equal(pending.size,1);
  doc.hidden=true;
  doc.onvisibilitychange();
  assert.equal(pending.size,0);
  assert.equal(e.phase.textContent,'Paused');
});
test('Faulty accelerator is rejected before use',()=>{
  const {elements:e}=boot(()=>({step:()=>new Float32Array(M.SIZE)}));
  assert.match(e.engine.textContent,/CPU/);
  assert.match(e.check.textContent,/comparison failed/);
  assert.ok(+e.rms.textContent>0);
});
