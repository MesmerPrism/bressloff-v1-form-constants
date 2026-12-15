/* Reduced orientation field. The same integrator runs in Node and in the browser. */
(function (root) {
  "use strict";
  const tau = 2*Math.PI;
  const mechanisms = Object.freeze({
    rule: "E/I control", coupled: "Orientation feedback", adaptation: "Slow adaptation",
    relay: "Delayed relay", boundary: "Reflecting edges", pinwheel: "Pinwheel preference",
    variation: "Variable time constants", opponent: "Opponent populations", context: "Contextual feedback"
  });
  const logistic = x => 1/(1+Math.exp(-x));
  function random(seed) {
    let v = seed >>> 0;
    return () => {
      v = (Math.imul(v,1664525)+1013904223) >>> 0;
      return v / 4294967296;
    };
  }
  function edge(x,n,reflect) {
    if (!reflect) return (x+n)%n;
    return x<0 ? -1-x : x>=n ? 2*n-1-x : x;
  }

  // Precompute the row and column lookups for the separable Gaussian.
  function blur(n,width,reflect) {
    const radius = 3*width, count = 2*radius+1;
    const kernel = Float64Array.from({length:count}, (_,j) => Math.exp(-(((j-radius)/width)**2)));
    const mass = kernel.reduce((a,b)=>a+b);
    const tmp = new Float64Array(n*n);
    const index = Uint16Array.from({length:n*count}, (_,j) =>
      edge(Math.floor(j/count)+j%count-radius,n,reflect));
    return function apply(data, out) {
      for (let y=0;y<n;y++) {
        const base=y*n;
        for (let x=0;x<n;x++) {
          let s=0;
          for(let k=0;k<count;k++) s+=kernel[k]*data[base+index[x*count+k]];
          tmp[base+x]=s/mass;
        }
      }
      out.fill(0);
      for (let y=0;y<n;y++) for(let k=0;k<count;k++) {
        const w=kernel[k]/mass, src=n*index[y*count+k], dst=y*n;
        for(let x=0;x<n;x++) out[dst+x]+=w*tmp[src+x];
      }
    };
  }

  function axial(n,reflect) {
    const taps = new Uint16Array(n*n*8);
    const shifts = [[2,0],[-2,0],[0,2],[0,-2],[2,2],[-2,-2],[-2,2],[2,-2]];
    for (let j=0;j<n*n;j++) shifts.forEach(([x,y],k) => {
      taps[j*8+k] = edge(j%n+x,n,reflect)+n*edge(Math.floor(j/n)+y,n,reflect);
    });
    return function evaluate(src, real, imag) {
      for (let j=0,t=0;j<n*n;j++,t+=8) {
        if (real) real[j] = (src[taps[t]]+src[taps[t+1]]-src[taps[t+2]]-src[taps[t+3]])/4;
        if (imag) imag[j] = (src[taps[t+4]]+src[taps[t+5]]-src[taps[t+6]]-src[taps[t+7]])/8;
      }
    };
  }

  function moments(data) {
    let mean=0, ss=0;
    for (const x of data) mean+=x;
    mean/=data.length;
    for (const x of data) ss+=(x-mean)**2;
    return {mean,sd:Math.sqrt(ss/data.length)};
  }

  class Field {
    constructor({name="coupled", frequency=11, drive=.8, seed=1, gain=2, dt=1}={}) {
      if (!Object.hasOwn(mechanisms,name) || !Number.isInteger(seed) || seed<1 || seed>100000 ||
          ![frequency,drive,gain,dt].every(Number.isFinite) || frequency<1 || frequency>100 ||
          drive<0 || drive>2 || gain<0 || gain>4 || dt<=0 || dt>1)
        throw new RangeError("Invalid field parameters");
      const n = this.n = 32, rng = random(seed), reflect=name==="boundary";
      this.options={name,frequency,drive,seed,gain:name==="rule"?0:gain,dt};
      this.t=0;
      this.smoothE=blur(n,2,reflect);
      this.smoothI=blur(n,5,reflect);
      this.tensor=axial(n,reflect);
      for (const key of ["e","i","a","b","ge","gi","ar","ai","fa","fb","slow","ux","uy"])
        this[key]=new Float64Array(n*n);
      for(let j=0;j<n*n;j++) {
        this.e[j]=.2+.03*(rng()-.5);
        this.i[j]=.2+.03*(rng()-.5);
        const x=Math.sin(tau*(j%n+.5)/16),y=Math.sin(tau*(Math.floor(j/n)+.5)/16);
        this.ux[j]=x/Math.hypot(x,y);
        this.uy[j]=y/Math.hypot(x,y);
      }
      this.rate=name==="variation"?.8+.4*rng():1;
      this.relay=0;
      this.history=new Float64Array(Math.round(24/dt));
      this.cursor=0;
    }

    advance(steps) {
      if(!Number.isSafeInteger(steps)||steps<0) throw new RangeError("Whole steps required");
      const {name,frequency,drive,gain,dt}=this.options;
      const {e,i,a,b,ge,gi,ar,ai,fa,fb,slow,ux,uy}=this;
      for(let s=0;s<steps;s++) {
        const input=drive*logistic(50*(Math.sin(tau*frequency*this.t/1000)-.8));
        this.smoothE(e,ge);
        this.smoothI(i,gi);
        if(gain) {
          this.tensor(ge,ar,ai);
          this.tensor(a,fa,null);
          this.tensor(b,null,fb);
        }
        let mean=0;
        for(let j=0;j<e.length;j++) {
          const old=e[j], feedback=gain*(fa[j]+fb[j]);
          const u=10*ge[j]-8.5*gi[j]+input-2+feedback+this.relay;
          const adjustment=name==="adaptation"?-1.6*slow[j]:
            name==="context"?1.5*slow[j]:name==="opponent"?-.8*slow[j]:0;
          const exc=logistic(u+adjustment);
          const inh=logistic(12*ge[j]-3*gi[j]-3.5);
          if(name==="adaptation") slow[j]+=dt/140*(old-.2-slow[j]);
          if(name==="context") slow[j]+=dt/80*(gi[j]-.2-slow[j]);
          if(name==="opponent") slow[j]+=dt/30*(logistic(u+.3*input)-logistic(u-.3*input)-slow[j]);
          if(gain) {
            const preference=name==="pinwheel"?.8*(ar[j]*ux[j]+ai[j]*uy[j]):0;
            a[j]+=dt/12*(ar[j]+preference*ux[j]-a[j]);
            b[j]+=dt/12*(ai[j]+preference*uy[j]-b[j]);
          }
          mean+=old;
          e[j]+=dt/(10*this.rate)*(exc-old);
          i[j]+=dt/(20*this.rate)*(inh-i[j]);
        }
        if(name==="relay") {
          this.relay+=dt/18*(1.4*this.history[this.cursor]-this.relay);
          this.history[this.cursor]=mean/e.length-.2;
          this.cursor=(this.cursor+1)%this.history.length;
        }
        this.t+=dt;
      }
    }
  }

  // One angular period, log radius from the image center, bilinear periodic sampling.
  function project(data,n,size) {
    const out=new Float64Array(size*size);
    for(let j=0;j<out.length;j++) {
      const x=2*(j%size+.5)/size-1,y=2*(Math.floor(j/size)+.5)/size-1;
      const u=n*(4+Math.log(Math.max(.02,Math.hypot(x,y)))/tau)%n;
      const v=n*(1+Math.atan2(y,x)/tau)%n;
      const x0=Math.floor(u), y0=Math.floor(v), fx=u-x0, fy=v-y0;
      const x1=(x0+1)%n, y1=(y0+1)%n;
      out[j]=(1-fy)*((1-fx)*data[y0*n+x0]+fx*data[y0*n+x1])+
        fy*((1-fx)*data[y1*n+x0]+fx*data[y1*n+x1]);
    }
    return out;
  }

  const api={Field,mechanisms,project,axial,blur,moments};
  if(typeof module!=="undefined"&&module.exports) module.exports=api;
  else root.V1Coupling=api;
})(globalThis);
