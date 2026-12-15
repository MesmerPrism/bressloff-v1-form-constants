// Independent finite-band implementation. Array order is [y][x][orientation].
(function(root){
  'use strict';
  const N=32, K=16, SIZE=N*N*K, TAU=2*Math.PI, DQ=.25, BIAS=.01;
  const dir=i=>TAU*i/K;
  const signed=x=>x>N/2?x-N:x;

  // Mirror the quadrature nodes and weights for integration on [-1,1].
  function legendre(n) {
    const pairs=[];
    for(let i=1;i<=n/2;i++) {
      let x=Math.cos(Math.PI*(i-.25)/(n+.5)), slope=0;
      for(let j=0;j<20;j++){
        let a=1,b=x;
        for(let l=2;l<=n;l++) [a,b]=[b,((2*l-1)*x*b-(l-1)*a)/l];
        slope=n*(a-x*b)/(1-x*x);
        x-=b/slope;
        if(Math.abs(b/slope)<1e-15) break;
      }
      const w=2/((1-x*x)*slope*slope);
      pairs.push([-x,w],[x,w]);
    }
    return pairs;
  }

  function local(){
    const nodes=legendre(192);
    const gauss=(x,s)=>Math.exp(-.5*(x/s)**2)/s;
    const coefs=Array.from({length:K},(_,p)=>nodes.reduce((sum,[x,w])=>{
      const a=x*Math.PI/2;
      return sum+w*Math.cos(2*Math.min(p,K-p)*a)*(gauss(a,Math.PI/9)-gauss(a,Math.PI/3));
    },0));
    return Float32Array.from(coefs,(_,k)=>coefs.reduce((s,v,p)=>s+v*Math.cos(dir(k)*p),0)/(K*coefs[1]));
  }
  const weights=local();
  const kernels=new Map();
  function symbol(aperture){
    if(kernels.has(aperture)) return kernels.get(aperture);
    if(aperture!==0&&aperture!==60) throw new RangeError('Unsupported aperture');
    const nodes=aperture===0?[[0,2]]:legendre(96);
    const d=new Float32Array(SIZE);
    for(let k=0;k<K;k++){
      const rows=nodes.map(([t,w])=>{
        const angle=dir(k)/2+t*aperture*Math.PI/180;
        return [DQ*Math.cos(angle),DQ*Math.sin(angle),w*.1];
      });
      for(let y=0;y<N;y++) for(let x=0;x<N;x++){
        const key=(y*N+x)*K+k;
        const opposite=(((N-y)%N)*N+(N-x)%N)*K+k;
        if(opposite<key) continue;
        const factor=(a,b)=>{
          let value=0;
          for(let t=0;t<rows.length;t++){
            const row=rows[t], z=-.5*(a*row[0]+b*row[1])**2;
            value+=row[2]*(Math.exp(z)-Math.exp(9*z));
          }
          return value;
        };
        // Match the reference real FFT: x runs from -N/2 to N/2-1;
        // the stored y half-plane includes +N/2. Only its last column
        // needs explicit symmetrization across conjugate x indices.
        const kx=t=>t>=N/2?t-N:t;
        let v=factor(kx(x),signed(y));
        if(y===N/2) v=.5*(v+factor(kx((N-x)%N),signed(y)));
        d[key]=d[opposite]=v;
      }
    }
    kernels.set(aperture,d);
    return d;
  }

  // Orthonormal real Fourier transform cas(a+b) =
  // cas(a) cos(b) + cas(-a) sin(b), where cas(t)=cos(t)+sin(t).
  const trig=new Float32Array(2*N*N);
  for(let i=0;i<N;i++) for(let j=0;j<N;j++){
    trig[2*(i*N+j)]=Math.cos(TAU*i*j/N);
    trig[2*(i*N+j)+1]=Math.sin(TAU*i*j/N);
  }
  function hartley(data){
    const row=new Float64Array(SIZE), out=new Float32Array(SIZE);
    for(let x=0;x<N;x++) for(let y=0;y<N;y++){
      const ix=(y*N+x)*K;
      for(let r=0;r<N;r++){
        const j=(y*N+r)*K, t=(x*N+r)*2, a=trig[t]+trig[t+1];
        for(let k=0;k<K;k++) row[ix+k]+=a*data[j+k];
      }
    }
    for(let x=0;x<N;x++) for(let y=0;y<N;y++){
      const ix=(y*N+x)*K;
      for(let k=0;k<K;k++){
        let sum=0;
        for(let r=0;r<N;r++){
          const j=r*N*K+k,t=(y*N+r)*2;
          sum+=trig[t]*row[j+x*K]+trig[t+1]*row[j+((N-x)%N)*K];
        }
        out[ix+k]=sum/N;
      }
    }
    return out;
  }

  const input=new Float32Array(SIZE);
  for(let y=0;y<N;y++) for(let x=0;x<N;x++) for(let k=0;k<K;k++){
    const radial=Math.exp(-((x-N/2)**2+(y-N/2)**2)/12);
    input[(y*N+x)*K+k]=radial*(.5+.5*Math.cos(dir(k)));
  }

  function initial(kind,seed){
    let state=seed>>>0;
    function noise(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/2147483648-1;}
    const field=new Float32Array(SIZE);
    const waves=[[4,0],[2,3],[-2,3],[1,-4],[3,2],[-4,1]].map(([i,j])=>[i,j,Math.PI*noise()]);
    for(let y=0;y<N;y++) for(let x=0;x<N;x++) for(let k=0;k<K;k++){
      let v=0;
      if(kind==='noise') v=.002*noise();
      else if(kind==='roll') v=.05*Math.cos(dir(k))*Math.cos(TAU*4*x/N+waves[0][2]);
      else {
        for(const [i,j,phase] of waves)
          v+=.028*Math.cos(dir(k)-2*Math.atan2(j,i))*Math.cos(TAU*(i*x+j*y)/N+phase);
        v+=.001*noise();
      }
      field[(y*N+x)*K+k]=v;
    }
    return field;
  }

  function stage(base,u,p,scale){
    const f=u.map(v=>{const t=Math.tanh(v);return t/(1-BIAS*t);});
    const d=symbol(p.aperture);
    const transformed=hartley(f);
    for(let i=0;i<SIZE;i++) transformed[i]*=d[i];
    const lateral=hartley(transformed);
    const out=new Float32Array(SIZE);
    for(let at=0;at<SIZE;at+=K) for(let k=0;k<K;k++){
      const i=at+k;
      let angular=0;
      for(let l=0;l<K;l++) angular+=f[at+l]*weights[(k-l+K)%K];
      out[i]=base[i]+scale*(-u[i]+p.gain*(angular+lateral[i])+p.drive*input[i]);
    }
    return out;
  }
  function step(u,p){return stage(u,stage(u,u,p,p.dt*.5),p,p.dt);}

  function error(a,b){
    if(a.length!==b.length) return {max:Infinity,rms:Infinity};
    let sum=0,max=0;
    for(let i=0;i<a.length;i++){
      const diff=Math.abs(a[i]-b[i]);
      if(!Number.isFinite(diff)) return {max:Infinity,rms:Infinity};
      max=Math.max(max,diff);
      sum+=diff*diff;
    }
    return {max,rms:Math.sqrt(sum/a.length)};
  }
  const rms=data=>Math.sqrt(data.reduce((s,x)=>s+x*x,0)/data.length);
  function describe(u){
    const spec=hartley(u), power=new Float64Array(N*N), channels=new Float64Array(K);
    let peak=0;
    for(let i=0;i<N*N;i++){
      const x=i%N,y=Math.floor(i/N), opposite=((N-y)%N)*N+(N-x)%N;
      for(let k=0;k<K;k++){
        const j=i*K+k;
        channels[k]+=u[j]**2;
        power[i]+=.5*(spec[j]**2+spec[opposite*K+k]**2)/SIZE;
      }
      if(i>0&&power[i]>(peak?power[peak]:0)) peak=i;
    }
    const q=DQ*Math.hypot(signed(peak%N),signed(Math.floor(peak/N)));
    return {rms:rms(u),channels:channels.map(v=>Math.sqrt(v)/(N)),power,q};
  }

  const api={N,K,SIZE,DQ,BIAS,initial,symbol,local,hartley,step,error,rms,describe,trig,input};
  if(typeof module!=='undefined') module.exports=api;
  else root.orientationField=api;
})(globalThis);
