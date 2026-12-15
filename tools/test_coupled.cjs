const {test} = require('node:test');
const assert = require('node:assert/strict');
const {Field, mechanisms, project, axial, blur, moments} = require('../viewer/coupled-core.js');
const {quantize}=require('../viewer/field-renderer.js');

test('portable lab has matching atlas masks, two primary sweeps and public summaries',()=>{
  const lab=require('../viewer/laboratory.json');
  assert.equal(lab.panels.length,16);
  for (const p of lab.panels) for(const key of ['original','transfer'])
    assert.equal(Buffer.from(p[key],'base64').length,192*192/8);
  assert.equal(lab.sweep.length,12);
  assert.ok(lab.sweep.every(r=>Number.isFinite(r.rule)&&Number.isFinite(r.coupled)));
  assert.ok(lab.registry.every(r=>r.source_key&&r.model_family&&r.rights_status&&
    r.implementation_status&&r.public_claim_level&&r.url.startsWith("https://")));
  assert.ok(!JSON.stringify(lab).includes("private/"));
  assert.deepEqual([...quantize([-.2,.5,1.3],.5,.4)],[0,128,255]);
});

test('18 Hz model using viewer defaults agrees with locked forward run',()=>{
  const report=require('../reports/coupled-benchmark.json');
  const row=report.conditions.find(c=>c.hz===18&&c.dt===1&&c.name==='coupled');
  const f=new Field({frequency:18});
  let sd=0;
  for(let k=0;k<4;k++){
    f.advance(Math.round((36+k/4)*1000/18)-f.t);
    sd+=moments(f.e).sd/4;
  }
  assert.ok(Math.abs(row.runs[0].spatial_sd-sd)<1e-10);
});

test('kernel preserves constant fields and periodic impulse mass', () => {
  for (const width of [2,5]) for (const reflect of [true,false]) {
    const data = new Float64Array(1024).fill(.25);
    const out = data.slice();
    const apply = blur(32,width,reflect);
    apply(data,out);
    assert.ok(out.every(v => Math.abs(v-.25)<1e-12));
    data.fill(0); data[0]=1; apply(data,out);
    assert.ok(Math.abs(out.reduce((a,b)=>a+b)-1)<1e-12);
    if (!reflect) assert.equal(out[1],out[31]);
  }
});

test('second harmonic reverses under a quarter turn', () => {
  const horizontal = Float64Array.from({length:1024},(_,i)=>Math.cos(Math.PI*(i%32)/4));
  const vertical = Float64Array.from({length:1024},(_,i)=>Math.cos(Math.PI*(i>>5)/4));
  const op = axial(32,false);
  const a = horizontal.slice(), b = horizontal.slice(), c = a.slice(), d = a.slice();
  op(horizontal,a,b); op(vertical,c,d);
  assert.ok(Math.abs(a[0]+c[0])<1e-12 && Math.abs(a[0])>.01);
  assert.ok(b.every(x=>Math.abs(x)<1e-12));
});

test('all variants are reproducible, finite and retain separate states', () => {
  for(const name of Object.keys(mechanisms)) {
    const f = new Field({name, seed:9}), g = new Field({name,seed:9});
    f.advance(100); g.advance(100);
    assert.deepEqual(f.e,g.e);
    assert.ok(f.e.every(x=>x>=0 && x<=1));
    assert.ok(moments(f.e).sd>0);
    assert.ok(project(f.e,32,64).every(x=>Number.isFinite(x)));
    if(name==='rule') assert.ok(f.a.every(x=>x===0));
  }
});

test('zero coupling exactly recovers the control and invalid runs fail', () => {
  const a = new Field({name:'coupled',gain:0}), b = new Field({name:'rule'});
  a.advance(300); b.advance(300);
  assert.deepEqual(a.e,b.e);
  for (const args of [{dt:0},{name:'unknown'},{frequency:Infinity},{seed:1.5}])
    assert.throws(()=>new Field(args));
});
