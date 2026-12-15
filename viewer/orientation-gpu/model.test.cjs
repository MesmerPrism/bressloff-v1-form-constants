const test = require('node:test');
const assert = require('node:assert/strict');
const M = require('./model.js');
const {N, K, SIZE} = M;
const near = (a,b,tol=1e-7) => assert.ok(Math.abs(a-b)<tol, a+' vs '+b);

test('Finite kernel agrees with the Python reference and has unit first harmonic',()=>{
  const w=M.local();
  [0.24825981,0.19596575,0.08205811,-0.01627482,-0.06410972].forEach((a,i)=>near(w[i],a));
  near(w.reduce((s,v,i)=>s+v*Math.cos(i*2*Math.PI/K),0),1);
});

test('Aperture rule, conjugate symmetry and zero DC',()=>{
  for (const angle of [0,60]) {
    const d=M.symbol(angle);
    for(let i=0;i<K;i++) near(d[i],0);
    for(let y=0;y<N;y++) for(let x=0;x<N;x++) for(let i=0;i<K;i++){
      near(d[(y*N+x)*K+i],d[(((N-y)%N)*N+(N-x)%N)*K+i]);
    }
    if(angle===60) [0.10339716,0.11576499,0.12520184,0.12860958].forEach((a,i)=>near(d[(2*N+3)*K+i],a));
  }
});

test('The normalized 2D Hartley operator is its own inverse',()=>{
  const a=M.initial('noise',43);
  const b=M.hartley(M.hartley(a));
  assert.ok(M.error(a,b).max<1e-6);
  assert.deepEqual(a,M.initial('noise',43));
  assert.notDeepEqual(a,M.initial('noise',44));
});

test('Nyquist sign convention matches the reference real FFT',()=>{
  const d=M.symbol(0);
  const scale=z=>.2*(Math.exp(-z*z/2)-Math.exp(-4.5*z*z));
  const idx=(x,y)=>(y*N+x)*K+4;
  near(d[idx(N/2,4)],scale(-3/Math.sqrt(2)));
  near(d[idx(N/2,N-4)],scale(-3/Math.sqrt(2)));
  near(d[idx(4,N/2)],.5*(scale(3/Math.sqrt(2))+scale(5/Math.sqrt(2))));
  near(d[idx(N/2,N/2)],0);
});

test('The spectrum accounts for every orientation and spatial frequency',()=>{
  const a=M.initial('mixed',13);
  const {channels,power,rms}=M.describe(a);
  near(power.reduce((s,x)=>s+x,0),rms*rms,1e-9);
  near(M.rms(channels),rms,1e-9);
});

test('One midpoint step agrees with tools/bressloff_emergence.py for oblique waves',()=>{
  const u=new Float32Array(SIZE);
  for(let y=0;y<N;y++) for(let x=0;x<N;x++) for(let k=0;k<K;k++){
    u[(y*N+x)*K+k]=.08*Math.cos(2*Math.PI*(3*y+2*x)/N)*Math.cos(2*Math.PI*k/K)+.04*Math.sin(2*Math.PI*(5*y-x)/N);
  }
  for(const [angle,expected,norm] of [
    [0,[.08376552,-.05922217,.00345507,.00420385,.04061818,.05332548,-.01769052],6.0792450465],
    [60,[.08307243,-.05871285,.00327257,.00494107,.04131973,.0520347,-.01758992],6.0545909079]
  ]){
    const p={gain:1.02,dt:.35,drive:0,aperture:angle};
    const v=M.step(u,p);
    [0,10,87,222,7777,13456,16012].forEach((k,i)=>near(v[k],expected[i]));
    near(Math.hypot(...v),norm,1e-6);
  }
});

test('Leak, constant input and zero solution',()=>{
  const u=new Float32Array(SIZE);
  const p={gain:0,dt:.2,drive:0,aperture:60};
  assert.deepEqual(M.step(u,p),u);
  const v=M.step(u,{...p,drive:.05});
  near(v[(N*N/2+N/2)*K],.05*(.2-.02));
  assert.ok(M.rms(v)>0);
  assert.equal(M.error(u,new Float32Array([NaN])).max,Infinity);
});

test('Spectral readout locates a pure roll',()=>{
  const z=M.describe(M.initial('roll',3));
  near(z.q,1);
  assert.ok(z.power.length===N*N && z.channels.length===K);
});
