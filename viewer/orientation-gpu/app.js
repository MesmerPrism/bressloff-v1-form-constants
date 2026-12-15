(function(){
  "use strict";
  const M=window.orientationField;
  const {N,K}=M;
  const $=key=>document.getElementById(key);
  const TAU=2*Math.PI;
  const palette=[[250,167,108],[227,104,151],[172,136,250],[88,171,242],[82,229,199],[185,230,123],[250,167,108]];
  const axis=Array.from({length:K},(_,k)=>[Math.cos(TAU*k/K),Math.sin(TAU*k/K)]);
  function color(t){
    const c=6*(t-Math.floor(t)),i=Math.floor(c)%6,f=c-i;
    return palette[i].map((v,k)=>(1-f)*v+f*palette[i+1][k]);
  }
  const colors=Array.from({length:512},(_,i)=>color(i/512));
  const hue=t=>colors[Math.round(t*512)&511];
  const rgb=a=>'rgb('+a.join(',')+')';
  const dim=[9,19,29], light=[191,255,225], negative=[248,155,97];

  function makeMap(id,polar){
    const canvas=$(id), ctx=canvas.getContext('2d');
    const size=canvas.width, frame=ctx.createImageData(size,size);
    const indices=new Int32Array(size*size*4), coeff=new Float32Array(indices.length);
    const rotation=new Float32Array(size*size);
    for(let i=0;i<size*size;i++){
      const a=((i%size)+.5)/size,b=1-(Math.floor(i/size)+.5)/size;
      let x=a*N,y=b*N;
      if(polar){
        const r=2*Math.hypot(a-.5,b-.5);
        if(r>.98||r<.04){indices[4*i]=-1;continue;}
        const azimuth=Math.atan2(b-.5,a-.5);
        x=N*Math.log(r/.04)/Math.log(.98/.04);
        y=N*(azimuth/TAU+1);
        rotation[i]=2*azimuth;
      }
      const col=Math.floor(x),row=Math.floor(y),f=x-col,g=y-row;
      for(let j=0;j<4;j++){
        indices[4*i+j]=((row+(j>>1))%N)*N+(col+(j&1))%N;
        coeff[4*i+j]=(j&1?f:1-f)*(j&2?g:1-g);
      }
    }
    return function draw(layer,mode,contrast){
      for(let i=0;i<size*size;i++){
        let a=0,b=0;
        const at=i*4;
        if(indices[at]>=0){
          for(let j=at;j<at+4;j++){
            const l=2*indices[j];
            a+=coeff[j]*layer[l];
            b+=coeff[j]*layer[l+1];
          }
        }
        let target=light, amp=Math.abs(a);
        if(mode==='orientation'){
          target=hue((Math.atan2(b,a)+rotation[i])/TAU);
          amp=Math.sqrt(a*a+b*b);
        }else if(mode==='channel'&&a<0) target=negative;
        const weight=Math.tanh(amp*contrast);
        for(let k=0;k<3;k++) frame.data[at+k]=dim[k]+weight*(target[k]-dim[k]);
        frame.data[at+3]=255;
      }
      ctx.putImageData(frame,0,0);
    };
  }
  const cortex=makeMap('cortex',false),retina=makeMap('retina',true);

  function render(u,scale){
    const mode=$('display').value,channel=mode==='channel',orient=mode==='orientation';
    const layer=new Float32Array(N*N*2);
    for(let i=0;i<N*N;i++){
      let a=0,b=0;
      for(let k=0;k<K;k++){
        const v=u[i*K+k];
        a+=orient?v*axis[k][0]:v*v;
        b+=v*axis[k][1];
      }
      layer[2*i]=orient?2*a/K:channel?u[i*K]:Math.sqrt(a/K);
      layer[2*i+1]=2*b/K;
    }
    const contrast=(orient ? .83 : .9)/Math.max(1e-6,scale);
    cortex(layer,mode,contrast);
    retina(layer,mode,contrast);
    const ramp=orient?palette:channel?[negative,dim,light]:[dim,light];
    $('ramp').style.background='linear-gradient(to right,'+ramp.map(rgb).join(',')+')';
    $('lo').textContent=orient?'0°':channel?'−':'Low';
    $('hi').textContent=orient?'180°':channel?'+':'High';
    $('key').textContent=orient?'First angular harmonic · 16 orientations':channel?'Signed activity · horizontal channel':'Local RMS across all channels';
    $('caption').textContent=orient?'Hue shows the local axis, rotated by visual angle in the polar view. Brightness tracks its strength relative to field RMS.':'Both views share the same adaptive contrast. Absolute field RMS is plotted below.';
  }

  function plots(measurement){
    const {power,q,channels}=measurement;
    const plot=$('trace').getContext('2d'),bars=$('bars').getContext('2d'),fft=$('spectrum').getContext('2d');
    const values=history.slice(-160).map(p=>p.rms);
    const top=Math.max(...values,1e-12);
    for(const c of [plot,bars]){
      c.clearRect(0,0,c.canvas.width,130);
      c.strokeStyle='#344950';
      c.lineWidth=1;
      for(const y of [10,67,124]){
        c.beginPath();c.moveTo(0,y);c.lineTo(c.canvas.width,y);c.stroke();
      }
    }
    plot.lineWidth=3;
    plot.strokeStyle='#7de5bf';
    plot.fillStyle='#7de5bf';
    plot.beginPath();
    for(let i=0;i<values.length;i++){
      const x=6+508*i/Math.max(1,values.length-1);
      const y=124-112*values[i]/top;
      if(!i) plot.moveTo(x,y);
      else plot.lineTo(x,y);
      if(i===values.length-1){
        plot.stroke();
        plot.beginPath();plot.arc(x,y,5,0,TAU);plot.fill();
      }
    }
    const max=Math.max(...channels);
    for(let k=0;k<K;k++){
      const height=112*channels[k]/Math.max(max,1e-12);
      bars.fillStyle=rgb(hue(k/K));
      bars.fillRect(2+k*30,124-height,25,height);
    }
    const peak=Math.max(1e-30,...power.slice(1));
    for(let y=0;y<N;y++) for(let x=0;x<N;x++){
      const i=y*N+x;
      const t=i?Math.max(0,1+Math.log10(Math.max(1e-10,power[i]/peak))/6):0;
      fft.fillStyle=rgb(dim.map((v,k)=>Math.round(v+t*(light[k]-v))));
      fft.fillRect((x+N/2)%N,(N+N/2-y)%N,1,1);
    }
    $('peak').textContent=q?q.toFixed(3):'—';
    $('dominant').textContent=max?(180*channels.indexOf(max)/K)+'°':'—';
  }

  let params,u,measurement,history,steps,running=false,engine=null,lastCheck=null;
  let fallback='',lastDraw=0,frameId=null;
  const paramsForm=$('parameters');
  const tolerance=2e-5;
  function validate(state,next,p){
    const e=M.error(M.step(state,p),next);
    if(!(e.max<=tolerance)) throw Error('CPU comparison failed (maximum difference '+e.max.toExponential(2)+').');
    return e;
  }
  function status(){
    if(!running&&frameId!==null){
      cancelAnimationFrame(frameId);
      frameId=null;
    }
    $('run').setAttribute('aria-pressed',String(running));
    $('run').textContent=running?'Ⅱ  Pause':'▶  Run';
    $('phase').textContent=running?'Running':'Paused';
    $('phase').classList.toggle('running',running);
    $('step').disabled=running;
    $('engine').textContent=engine?'WebGL2 · GPU':'CPU reference';
    $('check').textContent=engine?
      'One step against CPU at step '+lastCheck.at+' · max '+lastCheck.max.toExponential(2)+' · RMS '+lastCheck.rms.toExponential(2)+' · limit '+tolerance.toExponential(0):
      'CPU mode. '+fallback;
  }
  function redraw(){
    measurement=M.describe(u);
    history.push({step:steps,time:steps*params.dt,rms:measurement.rms,q:measurement.q});
    $('count').textContent=steps;
    $('time').textContent=(steps*params.dt).toFixed(2);
    $('rms').textContent=measurement.rms.toPrecision(4);
    let growth='One step reveals the log growth rate';
    if(steps>0){
      const base=history.at(-2).rms;
      const rate=Math.log(measurement.rms/base)/params.dt;
      growth=Number.isFinite(rate)?'Log growth per time unit  '+(rate>0?'+':'')+rate.toFixed(5):'Growth undefined at zero';
    }
    $('growth').textContent=growth;
    render(u,measurement.rms);
    plots(measurement);
    status();
  }
  function reset(){
    running=false;
    const seed=$('seed');
    if(!seed.validity.valid) seed.value=37;
    params={initial:$('initial').value,seed:+seed.value,gain:+$('gain').value,
      dt:+$('dt').value,drive:+$('drive').value,aperture:+paramsForm.elements.aperture.value};
    u=M.initial(params.initial,params.seed);
    history=[];steps=0;lastCheck=null;
    for(const id of ['dt','gain','drive']) $(id+'Out').textContent=params[id].toFixed(id==='dt'?2:3);
    if(engine){
      try{
        lastCheck={at:0,...validate(u,engine.step(u,params),params)};
      }catch(e){fallback=e.message;engine=null;}
    }
    redraw();
  }
  function advance(){
    let next;
    if(engine){
      try{
        next=engine.step(u,params);
        if((steps+1)%24===0) lastCheck={at:steps,...validate(u,next,params)};
      }catch(e){fallback=e.message;engine=null;next=null;}
    }
    if(!next) next=M.step(u,params);
    if(!Number.isFinite(M.rms(next))){
      running=false;
      status();
      $('check').textContent='Stopped before a nonfinite step. Reset to try another parameter set.';
      return;
    }
    steps++;u=next;redraw();
  }
  function frame(t){
    frameId=null;
    if(!running) return;
    if(t-lastDraw>=70){lastDraw=t;advance();}
    if(running) frameId=requestAnimationFrame(frame);
  }
  $('run').onclick=()=>{
    running=!running;
    status();
    if(running) frameId=requestAnimationFrame(frame);
  };
  $('restart').onclick=reset;
  $('step').onclick=advance;
  paramsForm.onsubmit=e=>{e.preventDefault();reset();};
  paramsForm.onchange=reset;
  paramsForm.oninput=e=>{
    running=false;status();
    if(e.target.type==='range') $(e.target.id+'Out').textContent=Number(e.target.value).toFixed(e.target.id==='dt'?2:3);
  };
  $('display').onchange=()=>render(u,measurement.rms);
  document.onvisibilitychange=()=>{if(document.hidden){running=false;status();}};
  $('save').onclick=()=>{
    const data={format:'orientation-lab-v1',model_family:'bressloff_orientation_hypercolumn',
      source_key:'bressloff-2001',implementation_status:'independent square-grid diagnostic',
      public_claim_level:'exploratory',rights_status:'generated data only',backend:engine?'WebGL2':'CPU',
      fallback,lastCheck,tolerance,params,n:N,m:K,deltaQ:M.DQ,bias:M.BIAS,steps,history,
      layout:'[y][x][orientation] row-major',field:Array.from(u)};
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
    a.download='orientation-'+params.seed+'-'+steps+'.json';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  };
  try{engine=window.orientationGpu.create();}catch(e){fallback=e.message;}
  reset();
})();
