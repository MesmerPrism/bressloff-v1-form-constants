"use strict";
const id=k=>document.getElementById(k);
const text=(k,s)=>{id(k).textContent=s;};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const fmt=x=>Math.abs(x)<.001 && x!==0 ? x.toExponential(2):x.toFixed(4);
const domains={bulk:"Scalar",odd:"Odd",even:"Even"};
const angles={90:"Square",45:"Rhombic",120:"Hexagonal"};
const caption=c=>domains[c.kind]+" · "+angles[c.angle]+" lattice";
const key=c=>c.kind+c.angle;
const labels={primary:"Above onset · +1.2%",below:"Below onset · −1.2%",stronger:"Higher gain · +2.4%",
  time:"Half time step",space:"Finer spatial grid",orientation:"48 orientations",finite:"Finite angular interval",
  larger:"Three times wider",late:"Long run · 12,000 units"};
const families={roll:"Roll",rhombus:"Rhombus",hexagonal:"Hexagonal",square:"Square",mixed:"Mixed directions",
  unresolved:"Below threshold","off-star":"Other modes dominate"};
const metricNames={radial_profile_error:"Radial error",angular_profile_error:"Angular error",active_fraction_error:"Coverage error",
  edge_density_error:"Edge density error",lattice_angle_error_degrees:"Angle error (°)",edge_overlap:"Edge overlap"};
const panelNames=["Square","Roll","Rhombus","Hexagon","Even square","Even roll","Odd square","Odd roll",
  "Even rhombus","Even roll","Odd rhombus","Odd roll","Even π hexagon","Even zero hexagon","Odd triangle","Odd zero hexagon"];
function table(where,columns,rows){
  const t=document.createElement("table");
  [columns,...rows].forEach((xs,i)=>{
    const row=t.insertRow();
    xs.forEach(x=>{
      const cell=document.createElement(i?"td":"th");
      cell.textContent=x;
      row.append(cell);
    });
  });
  id(where).replaceChildren(t);
}
function details(where,rows){
  const list=id(where);
  list.replaceChildren();
  rows.forEach(([label,value])=>{
    const a=document.createElement("dt"),b=document.createElement("dd");
    a.textContent=label;b.textContent=value;list.append(a,b);
  });
}
function mask(canvas,raw){
  const ctx=canvas.getContext("2d"),im=ctx.createImageData(192,192),s=atob(raw);
  if(s.length!==4608)throw Error("Invalid mask");
  for(let i=0;i<192*192;i++){
    const ink=s.charCodeAt(i>>3)&(128>>(i%8));
    im.data.set(ink?[25,33,36,255]:[239,235,219,255],4*i);
  }
  ctx.putImageData(im,0,0);
}
function field(canvas,c,r,project,local=false){
  const ctx=canvas.getContext("2d"),size=canvas.width,center=size/2,n=c.n;
  const raw=Int8Array.from(atob(r.field.xy_i8),s=>s.charCodeAt(0));
  if(raw.length!==2*n*n)throw Error("Unexpected field dimensions");
  const a=c.angle*Math.PI/180,cs=Math.cos(a),sn=Math.sin(a);
  const at=(i,j,k)=>raw[2*(((i%n+n)%n)*n+(j%n+n)%n)+k]/127;
  function sample(x,y){
    const u=n*x/c.cells,v=n*(cs*x+sn*y)/c.cells;
    const i=Math.floor(u),j=Math.floor(v),dx=u-i,dy=v-j;
    function component(k){
      return (1-dx)*((1-dy)*at(i,j,k)+dy*at(i,j+1,k))
          +dx*((1-dy)*at(i+1,j,k)+dy*at(i+1,j+1,k));
    }
    return [component(0),component(1)];
  }
  ctx.fillStyle="#0a1013";ctx.fillRect(0,0,size,size);
  if(r.family==="unresolved"){
    ctx.fillStyle="#b6c4c0";ctx.font="18px system-ui";ctx.textAlign="center";
    ctx.fillText("RMS below 0.001",center,center);return;
  }
  const tau=Math.PI*2;
  if(c.kind==="bulk"&&!local){
    const im=ctx.getImageData(0,0,size,size);
    for(let i=0;i<size;i++)for(let j=0;j<size;j++){
      const x=(j+.5-center)/center,y=(center-i-.5)/center,radius=Math.hypot(x,y);
      if(project&&(radius>1||radius<.035))continue;
      const [v]=project ? sample(12*Math.log(radius)/tau,12*Math.atan2(y,x)/tau):sample(2.5*x,2.5*y);
      const b=.5+.5*Math.tanh(v*4);
      im.data.set([10+184*b,16+218*b,19+190*b,255],(i*size+j)*4);
    }
    ctx.putImageData(im,0,0);return;
  }
  function mark(x,y,p,q,rotation,length){
    const [re,im]=sample(p,q);
    const strength=Math.min(1,Math.hypot(re,im));
    if(strength<.1)return;
    const phi=.5*Math.atan2(im,re)+rotation;
    const dx=Math.cos(phi)*length/2,dy=Math.sin(phi)*length/2;
    ctx.strokeStyle=(local?"rgba(255,202,128,":"rgba(167,240,217,")+(.04+.96*strength)+")";
    ctx.lineWidth=Math.max(.6,length*.25);ctx.beginPath();
    ctx.moveTo(x-dx,y+dy);ctx.lineTo(x+dx,y-dy);ctx.stroke();
  }
  ctx.lineCap="round";
  if(project){
    for(let i=0;i<=115;i++){
      const p=-i/15,radius=center*.974*Math.exp(p*tau/15);
      for(let j=0;j<225;j++){
        const theta=tau*j/225;
        mark(center+radius*Math.cos(theta),center-radius*Math.sin(theta),p,j/15,theta,radius*.031);
      }
    }
  }else{
    for(let i=0;i<60;i++)for(let j=0;j<60;j++)
      mark((j+.5)*7,(i+.5)*7,(j-29.5)/12,(29.5-i)/12,0,7.6);
  }
}
function graph(r){
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 430 165");svg.setAttribute("aria-label","Spatial RMS over time");
  function draw(name,attrs,value){
    const e=document.createElementNS(svg.namespaceURI,name);
    Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));
    if(value!=null)e.textContent=value;
    svg.append(e);
  }
  const x=t=>51+350*t/r.times.at(-1),y=v=>12-15*Math.log10(Math.max(1e-8,v));
  const label=(x,y,v)=>draw("text",{x,y,"font-size":13,"text-anchor":"middle",fill:"#b3bebc"},v);
  for(const a of [0,-2,-4,-6,-8]){
    const h=y(10**a);
    draw("line",{x1:51,y1:h,x2:403,y2:h,stroke:"#364347"});label(21,h+4,"1e"+a);
  }
  [0,r.times.at(-1)/2,r.times.at(-1)].forEach(t=>label(x(t),155,t));
  draw("polyline",{points:r.times.map((t,i)=>x(t)+","+y(r.rms[i])).join(" "),fill:"none",stroke:"#93dfc6","stroke-width":2});
  r.times.forEach((t,i)=>draw("circle",{cx:x(t),cy:y(r.rms[i]),r:3.3,fill:"#93dfc6"}));
  id("trace").replaceChildren(svg);
}
function title(trial){
  const c=trial.domain;
  if(trial.test==="asymmetry")return "Response bias "+(c.bias>0?"+":"")+c.bias;
  if(trial.test==="detuned")return "Finite interval · q × "+c.scale;
  return labels[trial.test];
}
function twoStrong(r){
  const amps=r.amplitudes.slice().sort((a,b)=>a-b);
  return amps.length===3&&amps[0]<.02*amps[2]&&amps[1]>.98*amps[2]&&r.family==="mixed";
}
function noise(data,late){
  const first=data.trials.filter(t=>t.test==="primary");
  const options=[...data.trials,...late.trials.filter(t=>t.domain.n===9&&t.domain.bias===0)
    .map(t=>({...t,test:"late",dt:late.dt,excess:late.excess}))];
  const domain=id("domain"),study=id("study"),seed=id("seed");
  first.forEach(t=>domain.add(new Option(caption(t.domain),key(t.domain))));
  domain.value="odd45";
  function changeDomain(){
    study.replaceChildren();
    options.forEach((t,i)=>{if(key(t.domain)===domain.value)study.add(new Option(title(t),i));});
    study.value=String(options.findIndex(t=>key(t.domain)===domain.value&&t.test==="primary"));
    changeStudy();
  }
  function changeStudy(){
    const prev=seed.value;
    seed.replaceChildren();
    const t=options[+study.value];
    t.runs.forEach(r=>seed.add(new Option(r.seed,r.seed)));
    if(t.runs.some(r=>r.seed===+prev))seed.value=prev;
    redraw();
  }
  function redraw(){
    const t=options[+study.value],c=t.domain,r=t.runs[seed.selectedIndex];
    field(id("cortex"),c,r,false);field(id("retina"),c,r,true);
    const two=twoStrong(r);
    text("family",two?"Two strong modes":families[r.family]);
    const tip=t.test==="below"?"Small spatial perturbations decay.":t.test==="larger"?"The wider domain allows additional waves to compete.":
      two?"Two amplitudes nearly coincide. The third is below 2% of the strongest.":
      c.angle===90?"The square domain allows rolls and squares. It does not force both waves to grow.":
      c.angle===45?"The domain admits two critical wave directions 45° apart.":
      "This lattice permits three equal-frequency waves. Their amplitudes and relative phase determine the pattern.";
    text("compare",tip);
    details("readout",[["Critical gain",c.critical_mu.toFixed(5)],["Applied gain",(c.critical_mu*(1+t.excess)).toFixed(5)],
        ["Target wavenumber",(c.critical_q*c.scale).toFixed(4)],["Early growth",fmt(r.early_rate)],["Final spatial RMS",fmt(r.rms.at(-1))],
        ["Leading mode",r.dominant.mode.join(", ")],["Orientation",r.dominant.parity]]);
    text("convention",c.n+" × "+c.n+" sites · "+c.m+" channel"+(c.m===1?"":"s")+" · time step "+t.dt+" · "+r.times.at(-1).toLocaleString("en-US")+" time units");
    text("display",r.family==="unresolved"?"Small signals are suppressed in both views. The measured amplitude is shown below.":
      "Same simulated field in two coordinate systems. "+(c.kind==="bulk"?"Brightness shows scalar activity.":"Strokes show the preferred local axis. Brightness shows the strength of the orientation signal.")+" Contrast is scaled separately for each run.");
    graph(r);
    id("waves").replaceChildren();
    r.amplitudes.forEach((v,i)=>{
      const b=document.createElement("div"),bar=document.createElement("span");
      b.className="bar";bar.style.width=100*v/Math.max(1e-30,...r.amplitudes)+"%";b.append(bar);
      id("waves").append("Wave "+(i+1)+"  ·  "+fmt(v),b);
    });
    text("shares","The tested modes account for "+(100*r.star_share).toFixed(1)+"% of spatial power. Bars are relative to the strongest tested direction."+
      (r.phase_deg==null?"":" The phase sum is "+r.phase_deg.toFixed(1)+"°."));
    table("seeds",["Seed","Pattern","Early rate","Final RMS","Mode share"],t.runs.map(s=>[s.seed,
      twoStrong(s)?"Two strong modes":families[s.family],fmt(s.early_rate),fmt(s.rms.at(-1)),(s.star_share*100).toFixed(1)+"%"]));
  }
  domain.onchange=changeDomain;study.onchange=changeStudy;seed.onchange=redraw;
  changeDomain();
  const total=data.trials.reduce((n,t)=>n+t.runs.length,0);
  text("population",total+" onset, control and refinement runs plus "+late.trials.reduce((n,t)=>n+t.runs.length,0)+
    " longer hexagonal trials. The table shows the four baseline seeds in each domain.");
  table("outcomes",["Domain","Roll","Rhombus","Mixed"],first.map(t=>[caption(t.domain),
    ...["roll","rhombus","mixed"].map(k=>t.runs.filter(r=>r.family===k).length)]));
  const error=Math.max(...first.flatMap(t=>t.runs.map(r=>Math.abs(r.early_rate-t.excess))));
  text("onset","At 1.2% above threshold, all 36 primary simulations grow. The largest initial rate error is "+error.toExponential(2)+
       " per model time unit. All 36 below threshold decay. The classification is unchanged in the paired time, spatial and angular refinement checks.");
}
function figures(report){
  const selector=id("panel"),rows=report.panels;
  function select(index){
    selector.selectedIndex=index;
    redraw();
  }
  function redraw(){
    const i=selector.selectedIndex,p=rows[i],a=p.independent,b=p.registered;
    mask(id("fixed"),p.independent_mask);mask(id("fitted"),p.generated_mask);
    text("pair","Figures "+p.cortical_figure+" → "+p.retinal_figure);
    text("title",panelNames[i]);text("score",b.passed_metric_count+" of 6 checks pass after fitting.");
    details("scores",[["Fixed Dice",a.pixel_dice.toFixed(3)],["Fitted Dice",b.pixel_dice.toFixed(3)],
      ["Fitted edge overlap",b.edge_overlap.toFixed(3)],["Spectral similarity",b.spectral_cosine.toFixed(3)]]);
    text("exception",p.retinal_figure==="34b"?"These scores use the journal version. The author manuscript has a different 34b. Compare the two under Figures 34 & 38.":
      p.retinal_figure==="29b"?"The 24-bin angle test cannot resolve 36 rays. The fitted 36th harmonic is within 0.03° of the source phase.":
      "The six thresholds are identical for the two reconstructions.");
    table("criteria",["Metric","Fixed","Fitted","Limit","Fitted result"],Object.entries(report.limits).map(([k,v])=>
      [metricNames[k],a[k].toFixed(3),b[k].toFixed(3),(k==="edge_overlap"?"≥ ":"≤ ")+v,b.failed_metrics.includes(k)?"Review":"Pass"]));
    Array.from(id("gallery").children).forEach((el,j)=>el.setAttribute("aria-pressed",String(i===j)));
  }
  rows.forEach((p,i)=>{
    selector.add(new Option(p.cortical_figure+" → "+p.retinal_figure+" · "+panelNames[i],i));
    const b=document.createElement("button"),canvas=document.createElement("canvas");
    canvas.width=canvas.height=192;
    mask(canvas,p.generated_mask);b.append(canvas,p.retinal_figure);b.onclick=()=>select(i);
    id("gallery").append(b);
  });
  selector.onchange=redraw;
  id("prev").onclick=()=>select((selector.selectedIndex+rows.length-1)%rows.length);
  id("next").onclick=()=>select((selector.selectedIndex+1)%rows.length);
  select(4);
  text("registration","Across all 16 images, mean foreground Dice is "+mean(rows.map(p=>p.independent.pixel_dice)).toFixed(3)+
    " with fixed conventions and "+mean(rows.map(p=>p.registered.pixel_dice)).toFixed(3)+" after fitting. "+
    rows.filter(p=>p.registered.passed_metric_count===6).length+" fitted images pass all six checks. Fitting and scoring use the same targets.");
}
function shells(run,q,band){
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 440 210");
  svg.setAttribute("aria-label","Power from half to one and a half times the predicted frequency");
  function draw(name,attrs,value){
    const node=document.createElementNS(svg.namespaceURI,name);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    if(value!=null)node.textContent=value;
    svg.append(node);
  }
  const x=v=>48+370*(v-.5),y=v=>170-146*v;
  const label=(x,y,v)=>draw("text",{x,y,"font-size":13,"text-anchor":"middle",fill:"#b3bebc"},v);
  draw("rect",{x:x(1-band),y:24,width:740*band,height:146,fill:"#26413f"});
  for(const a of [0,.25,.5,.75,1]){
    draw("line",{x1:48,x2:418,y1:y(a),y2:y(a),stroke:"#455357"});
    label(22,y(a)+4,a*100+"%");
    label(x(.5+a),193,(.5+a)+"×");
  }
  draw("line",{x1:x(1),x2:x(1),y1:18,y2:170,stroke:"#f3f0e5","stroke-dasharray":"3 4"});
  for(const [freq,power] of run.radial_q_share){
    const f=freq/q;
    if(f<.5||f>1.5||power<1e-5)continue;
    draw("rect",{x:x(f)-4,y:y(power),width:8,height:146*power,
      fill:Math.abs(f-1)<=band?"#93dfc6":"#ffca80"});
  }
  id("shells").replaceChildren(svg);
}
function larger(data,stability,extended){
  const domain=id("wideDomain"),seed=id("wideSeed"),band=id("band");
  const percent=v=>v>0&&v<.0005?"<0.05%":(100*v).toFixed(1)+"%";
  data.trials.forEach((t,i)=>domain.add(new Option(caption(t.domain),i)));
  domain.selectedIndex=data.trials.findIndex(t=>key(t.domain)==="odd90");
  function redraw(){
    const long=extended.trials[domain.selectedIndex],history=long.runs[seed.selectedIndex].trace;
    const trial=id("wideTime").value==="12000"?long:data.trials[domain.selectedIndex];
    const c=trial.domain,r=trial.runs[seed.selectedIndex];
    const last=r.trace.at(-1),q=c.critical_q;
    const bins=last.angular_share.map((power,i)=>({power,angle:data.angular_centers_deg[i]}))
      .sort((a,b)=>b.power-a.power).slice(0,2);
    const share=last[{5:"narrow_share",10:"ring_share",15:"wide_share"}[band.value]];
    field(id("wideField"),c,r,false);
    field(id("wideAxes"),c,{field:{xy_i8:r.local_xy_i8}},false,true);
    text("bandPower",percent(share));
    id("bandBar").style.width=(share*100)+"%";
    details("wideStats",[["Original modes",percent(last.star_share)],["Peak / predicted",(last.peak.q/q).toFixed(3)+"×"],
      ["Peak direction",last.peak.azimuth_deg.toFixed(1)+"°"],["Local coherence",fmt(last.local_coherence)],
      ["Change over last 200 units",percent(r.last_change)]]);
    shells(r,q,+band.value/100);
    table("wideHistory",["Time",...(c.angle===90?["0°","90°"]:["0°","120°","60°"]),"Original power","Change"],
      history.map(t=>[t.time,...t.amplitudes.map(a=>a.toFixed(4)),percent(t.star_share),percent(t.last_change)]));
    text("bandTip","This run has "+percent(last.narrow_share)+" of its spatial power within ±5% and "+
      percent(last.ring_share)+" within ±10%. "+(c.angle===90?
        "Two nearby frequencies on this square grid lie 5.7% below and 5.4% above the predicted peak.":
        "The hexagonal grid admits three wave directions at the predicted peak.")+
      " Across all frequencies, the two strongest 15° direction bins are "+
      bins.map(b=>b.angle+"° ("+percent(b.power)+")").join(" and ")+".");
  }
  function choose(){
    const prev=seed.value;
    seed.replaceChildren();
    const runs=data.trials[domain.selectedIndex].runs;
    runs.forEach(r=>seed.add(new Option(r.seed,r.seed)));
    if(runs.some(r=>String(r.seed)===prev))seed.value=prev;
    redraw();
  }
  domain.onchange=choose;seed.onchange=band.onchange=id("wideTime").onchange=redraw;choose();
  const fields=stability.fields;
  table("stabilityTable",["Repeated cells",...fields.map(f=>domains[f.kind]+" rate")],
    fields[0].scan.map((r,i)=>[r.cells+" × "+r.cells,...fields.map(f=>f.scan[i].leading.toExponential(3))]));
  const samples=fields.flatMap(f=>f.long_waves);
  const errors=fields.flatMap(f=>f.probes.map(p=>p.absolute_error));
  text("stabilityResult","We checked all new wave combinations on these grids. "+
    (samples.every(s=>s.rate<0)?"Five selected disturbances also decayed on each of the 12, 24, 48 and 96 cell grids. ":"")+
    "In "+errors.length+" direct time integrations the largest growth rate error was "+Math.max(...errors).toExponential(2)+
    " per model time unit. Other domain sizes and gains remain open.");
}
function episodes(data){
  const kinds=id("episodeField"),times=id("episodeFrame");
  const trials=data.trials.filter(t=>t.test==="primary");
  const percent=v=>(100*v).toFixed(1)+"%";
  trials.forEach((t,i)=>kinds.add(new Option(domains[t.domain.kind]+" · seed "+t.example.seed,i)));
  kinds.selectedIndex=trials.findIndex(t=>t.domain.kind==="odd");
  function paint(){
    const t=trials[kinds.selectedIndex],r=t.example.frames[times.selectedIndex];
    field(id("episodeCortex"),t.domain,r,false);
    field(id("episodeRetina"),t.domain,r,true);
    text("episodeBalance",percent(r.balance));
    id("episodeFill").style.width=percent(r.balance);
    details("episodeStats",[["Pattern",r.family==="square"?"Square-like":families[r.family]],
      ["Model time",r.time],["Spatial RMS",fmt(r.rms)],["Two-mode power",percent(r.star_share)]]);
  }
  function choose(){
    times.replaceChildren();
    trials[kinds.selectedIndex].example.frames.forEach((r,i)=>{
      times.add(new Option(["First sample","Middle sample","Last square sample","Final state"][i]+" · "+r.time,i));
    });
    times.selectedIndex=1;paint();
  }
  id("episodeNext").onclick=()=>{times.selectedIndex=(times.selectedIndex+1)%times.length;paint();};
  times.onchange=paint;kinds.onchange=choose;choose();
  const sum=(rows,k)=>rows.reduce((s,t)=>s+t.summary[k],0);
  text("episodeSummary","At +1.2% gain, "+sum(trials,"ever")+" of 96 starts passed through a square. "+
    sum(trials,"rolls")+" ended as stripes. The same seeds were used at both higher and lower gains.");
  table("episodeTable",["Field","Gain","Reached square","Median span","Ended square"],
    data.trials.map(t=>[domains[t.domain.kind],(t.excess>0?"+":"")+(t.excess*100).toFixed(1)+"%",
      t.summary.ever+" / "+t.runs.length,t.summary.ever?t.summary.median_longest_span:"—",t.summary.through_end]));
  text("episodeSensitivity","Requiring 90% balance instead of 80% reduces the primary count to "+
    sum(trials,"ever_balance_90")+" of 96. The median uses the longest sampled episode per qualifying start, in model time units.");
}

function toPreview(c){
  const {m,n,field:values}=c,count=n*n;
  if(values.length!==m*count||!values.every(Number.isFinite))throw Error("Invalid field");
  const xy=new Float64Array(2*count),avg=new Float64Array(m);
  let peak=1e-30,power=0;
  for(let i=0;i<count;i++){
    for(let a=0;a<m;a++){
      const v=values[i*m+a],theta=2*Math.PI*a/m;
      avg[a]+=v/count;
      xy[2*i]+=v*Math.cos(theta)/m;
      xy[2*i+1]+=v*Math.sin(theta)/m;
    }
    peak=Math.max(peak,Math.hypot(xy[i*2],xy[i*2+1]));
  }
  for(let j=0;j<values.length;j++)power+=(values[j]-avg[j%m])**2;
  const rms=Math.sqrt(power/values.length),encoded=Uint8Array.from(xy,v=>Math.round(127*v/peak));
  return {rms,field:{xy_i8:btoa(String.fromCharCode(...encoded))},family:rms<.001?"unresolved":"active"};
}
function enableLive(primary){
  const form=id("liveForm"),button=id("runSpectral");
  primary.forEach((t,i)=>id("liveDomain").add(new Option(caption(t.domain),i)));
  id("liveDomain").selectedIndex=primary.findIndex(t=>key(t.domain)==="odd45");
  form.onsubmit=async e=>{
    e.preventDefault();
    const params=new URLSearchParams(new FormData(form));
    const domain=primary[+params.get("domain")].domain;
    params.delete("domain");params.set("kind",domain.kind);params.set("angle",domain.angle);
    button.disabled=true;id("liveOutput").hidden=true;
    text("liveFeedback","Integrating the field…");
    try{
      const response=await fetch("/api/spectral?"+params);
      if(!response.ok)throw Error(response.status===404?"Start the updated Rust server to run this experiment.":"Request failed ("+response.status+").");
      const c=await response.json(),r=toPreview(c);
      field(id("liveField"),c,r,false);field(id("liveRetina"),c,r,true);
      text("liveRms",fmt(r.rms));
      details("liveStats",[["Gain",fmt(c.mu)],["Target wavenumber",fmt(c.q)],["Spatial grid",c.n+" × "+c.n],["Orientations",c.m]]);
      text("liveFeedback",caption(c)+" · seed "+c.seed+" · time "+c.steps+" · "+c.cells+" × "+c.cells+" cells · "+
        (100*Number(params.get("excess"))).toFixed(1)+"% relative to onset");
      id("liveOutput").hidden=false;
    }catch(error){text("liveFeedback",error.message);}
    finally{button.disabled=false;}
  };
  id("liveLab").hidden=false;
}

function solvers(bridge,matched){
  const selector=id("matchTrial"),display=id("matchProjection");
  const names={...labels,angles:"48 orientations",bias:"Response bias +0.12",tripled:"Three cells per side"};
  bridge.trials.forEach((t,i)=>selector.add(new Option(caption(t.domain)+" · "+names[t.test],i)));
  selector.selectedIndex=bridge.trials.findIndex(t=>t.test==="primary"&&key(t.domain)==="even120");
  function paint(){
    const t=bridge.trials[selector.selectedIndex],visual=display.value==="visual";
    for(const [where,solver] of [["refField","python"],["rustField","rust"]]){
      field(id(where),t.domain,{field:t[solver],family:t[solver+"_rms"]<.001?"unresolved":"active"},visual);
    }
    text("matchError",t.relative_l2.toExponential(3));
    details("matchStats",[["Max absolute error",t.max_abs.toExponential(2)],["Python RMS",fmt(t.python_rms)],
      ["Rust RMS",fmt(t.rust_rms)],["Seed",t.seed],["Time",t.end],["Step size",t.dt]]);
  }
  selector.onchange=display.onchange=paint;paint();
  text("bridgeSummary","The largest relative difference across "+bridge.trials.length+" matched runs was "+
    Math.max(...bridge.trials.map(t=>t.relative_l2)).toExponential(2)+". Both solvers use the same predicted frequency and critical gain. This checks how they evolve the field.");
  table("matchedStates",["Field","Seed","At 1,800","At 12,000"],matched.trials.flatMap(t=>t.runs.map(r=>
    [domains[t.domain.kind],r.seed,...[r.trace[0],r.trace.at(-1)].map(p=>(100*p.relative_l2).toFixed(3)+"%")])));
}
function sensitivity(period,episodes,rates,competition,oblique,alignment,third){
  const controls=["periodFactor","periodKind","periodView","periodSeed"].map(id);
  const pct=x=>(100*x).toFixed(3)+"%";
  function draw(){
    const [factor,kind,view,seed]=controls.map(el=>el.value);
    const selected=t=>t.kind===kind&&t.period_factor===Number(factor);
    const run=t=>t.runs.find(r=>r.seed===Number(seed));
    const pair=[9,13].map(n=>period.trials.find(t=>selected(t)&&t.n===n));
    pair.forEach((t,i)=>field(id(i?"periodFine":"periodCoarse"),t.domain,run(t),view==="visual"));
    const [coarse,fine]=pair.map(t=>run(t).trace);
    const end=fine.at(-1),rate=rates.trials.find(t=>selected(t)&&t.n===16);
    text("periodError",pct(end.relative_l2));
    details("periodStats",[["Coarse grid distance",pct(coarse.at(-1).relative_l2)],
      ["Off-cell fraction",pct(end.off_cell_l2)],["Within-cell growth",rate.shape_rate.toExponential(3)],
      ["Across-cell growth",rate.side_rate.toExponential(3)]]);
    table("periodTrace",["Time","27 × 27 error","39 × 39 error","Fine off-cell"],fine.map((p,i)=>
      [p.time,pct(coarse[i].relative_l2),pct(p.relative_l2),pct(p.off_cell_l2)]));
    const longer=competition.trials.find(selected);
    id("periodExtension").hidden=!longer;
    const second=oblique.trials.find(t=>selected(t)&&t.domain.n===39);
    id("oblique").hidden=!second;
    if(second){
      const late=run(alignment.trials.find(t=>t.kind===kind&&t.domain.n===39));
      const early=run(alignment.trials.find(t=>t.kind===kind&&t.domain.n===27));
      field(id("longField"),longer.domain,late,view==="visual");
      field(id("secondField"),second.domain,{field:late.target},view==="visual");
      const final=late.trace.at(-1);
      text("secondError",pct(final.relative_l2));
      details("secondStats",[["Remaining waves",pct(final.other_bins_l2)],
        ["Reference change",pct(final.reference_delta)],
        ["Shape growth rate",second.stability.leading.toExponential(3)]]);
      table("alignedTrace",["Time","27 × 27 error","39 × 39 error","Other waves · 39²"],
        late.trace.map((p,i)=>[p.time,pct(early.trace[i].relative_l2),pct(p.relative_l2),pct(p.other_bins_l2)]));
    }
    const show=Number(factor)===third.period_factor&&kind===third.domain.kind&&Number(seed)===third.seed;
    id("thirdCase").hidden=!show;
    id("showThird").hidden=show;
    if(show){
      field(id("thirdField"),third.domain,third,view==="visual");
      field(id("thirdTarget"),third.domain,{field:third.target},view==="visual");
      const last=third.trace.at(-1);
      text("thirdError",pct(last.relative_l2));
      details("thirdStats",[["Third wave",pct(last.peaks[2].share)],["Off-cell fraction",pct(last.off_cell_l2)],
        ...third.trials.map(t=>["Shape rate · "+t.domain.n+"²",t.stability.leading.toExponential(3)])]);
      table("thirdTrace",["Time","Third wave","Shape error","Off-cell"],third.trace.map(p=>
        [p.time,pct(p.peaks[2].share),pct(p.relative_l2),pct(p.off_cell_l2)]));
    }
    if(longer){
      table("periodWaves",["Time","Angle","First","Second","Third"],run(longer).trace.map(p=>
        [p.time,p.separation_deg.toFixed(1)+"°",...p.peaks.slice(0,3).map(w=>(100*w.share).toFixed(2)+"%")]));
    }
  }
  id("showThird").onclick=()=>{
    controls[0].value=String(third.period_factor);controls[1].value=third.domain.kind;
    controls[3].value=String(third.seed);draw();id("thirdCase").scrollIntoView();
  };
  controls.forEach(el=>el.onchange=draw);
  draw();
  const names={primary:"Original · 9²",refined:"Original · 13²",shorter:"−5% · 9²",longer:"+5% · 9²"};
  table("episodeGrid",["Period · grid","Square","End rolls","Median span"],Object.entries(names).map(([k,label])=>{
    const s=episodes.totals[k];
    return [label,s.ever+"/"+s.count,s.rolls+"/"+s.count,s.median_longest_span];
  }));
}
function paperChecks(retinal,editions,exchange,hexagon){
  const {author,journal}=retinal.versions;
  const fit=editions.author_fit["34b"];
  const degrees=x=>x.toFixed(3)+"°";
  id("authorFit").src="data:image/png;base64,"+fit.preview_png;
  id("journalFit").src="data:image/png;base64,"+editions.journal_33b_png;
  text("editionAngle",degrees(retinal.cross_version["34b"].mean_axial_difference_deg));
  details("editionStats",[["Matched centers",retinal.cross_version["34b"].matched_centers],
    ["Author · 33b vs 34b",degrees(author.pair.mean_axial_difference_deg)],
    ["Journal · 33b vs 34b",degrees(journal.pair.mean_axial_difference_deg)]]);
  table("editionTable",["Pair","Author error","Journal error","Between versions"],
    Object.keys(author.panels).map(k=>[author.panels[k].cortical_panel+" → "+k,
      degrees(author.panels[k].mean_axial_error_deg),degrees(journal.panels[k].mean_axial_error_deg),
      degrees(retinal.cross_version[k].mean_axial_difference_deg)]));
  const score=fit.scores.at(-1);
  text("editionFit","Using the cortical directions and fitting radial position, stroke length and thickness to the manuscript gives "+
    score.pixel_dice.toFixed(3)+" foreground Dice and "+score.passed_metric_count+
    " of 6 checks for 34b. This is a fit to that version. The journal benchmark stays unchanged.");
  const selector=id("exchangeKind");
  function draw(){
    const scalar=selector.value==="bulk";
    const chosen=r=>r.n===33&&r.bias===.01&&(scalar?r.kind==="bulk":r.kind==="even"&&r.kernel===selector.value);
    const rows=exchange.rows.filter(chosen),cross=exchange.crossings.find(chosen);
    const rate=x=>(x>0?"+":"")+x.toExponential(3);
    text("rateTitle",scalar?"The scalar roll gains stability":"A growing disturbance remains");
    table("exchangeTable",["Above onset","Leading rate","Second rate","Roll shape"],rows.map(r=>
      [Number((100*r.excess).toFixed(5))+"%",rate(r.transverse_rate),rate(r.paired_rate),
       r.transverse_rate>0?"Unstable":"Stable"]));
    const at=(100*cross.excess).toFixed(5)+"%";
    const same=r=>r.n===(scalar?25:19)&&r.kind===cross.kind&&r.kernel===cross.kernel;
    const root=hexagon.crossings.find(same);
    text("hexNote","The hexagon loses stability near "+(100*root.excess).toFixed(5)+
      "% above onset as its three waves become unequal. "+(scalar?
      "The scalar roll has already gained stability by then. Both shapes resist small disturbances over part of this range.":
      "The contoured roll still has a growing disturbance at the sampled gains on both sides. The predicted transfer of stability to stripes is missing here."));
    table("hexTable",["Above onset","Cubic estimate","Full equation","Hexagon shape"],
      hexagon.rows.filter(same).map(r=>[(100*r.excess).toFixed(5)+"%",rate(r.cubic_rate),rate(r.leading_rate),
        r.leading_rate>0?"Unstable":"Stable"]));
    id("rectangles").hidden=selector.value!=="finite";
    text("exchangeNote",scalar?"The leading rate crosses downward at "+at+" above onset. Both rates are negative just above the crossing.":
      "The smaller rate crosses upward at "+at+" above onset. The leading rate there is "+rate(cross.transverse_rate)+
      ". All 72 tested contoured rolls retain a growing disturbance across two grids, two kernels and three response biases.");
  }
  selector.onchange=draw;draw();
}
function rectangularStates(rectangle,hexagon){
  const root=hexagon.crossings.find(r=>r.kind==="even"&&r.kernel==="finite"&&r.n===19);
  const rows=rectangle.rows.filter(r=>r.kind==="even"&&r.n===17).sort((a,b)=>a.ratio-b.ratio);
  const chart=id("rectanglePlot"),selector=id("rectangleRatio");
  function add(tag,attrs,label){
    const el=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [key,value] of Object.entries(attrs))el.setAttribute(key,value);
    if(label!=null)el.textContent=label;
    chart.append(el);return el;
  }
  const gains=rows.map(r=>r.excess*100);
  const lo=Math.floor(Math.min(...gains)*1000)/1000-.002;
  const hi=Math.ceil(Math.max(...gains)*1000)/1000+.002;
  const top=Math.ceil((rows.at(-1).ratio+.1)*2)/2;
  const x=g=>61+(g-lo)*415/(hi-lo),y=r=>244-r*216/top;
  for(let i=0;i<=4;i++){
    const g=lo+(hi-lo)*i/4,k=i*top/4;
    add("line",{x1:61,x2:476,y1:y(k),y2:y(k),stroke:"#354144"});
    add("text",{x:51,y:y(k)+4,"text-anchor":"end"},k.toFixed(2));
    add("text",{x:x(g),y:263,"text-anchor":"middle"},g.toFixed(3));
  }
  add("text",{x:268,y:287,"text-anchor":"middle"},"Gain above onset (%)");
  add("text",{x:61,y:18},"Wave ratio");
  const guide={stroke:"#829491","stroke-dasharray":"4 4"};
  add("line",{...guide,x1:x(root.excess*100),x2:x(root.excess*100),y1:28,y2:244});
  add("line",{...guide,x1:61,x2:476,y1:y(1),y2:y(1)});
  add("polyline",{points:rows.map(r=>x(100*r.excess)+","+y(r.ratio)).join(" "),fill:"none",stroke:"#829491"});
  const ring=add("circle",{r:10,fill:"none",stroke:"#fff","stroke-width":1.5});
  rows.forEach((r,i)=>{
    const cx=x(100*r.excess),cy=y(r.ratio);
    selector.add(new Option(String(r.ratio),String(i)));
    if(r.leading_rate<0)add("circle",{cx,cy,r:4.5,fill:"#93dfc6"});
    else add("path",{d:"M"+(cx-4)+" "+(cy-4)+"l8 8m-8 0l8 -8",stroke:"#ffca80","stroke-width":2.5});
    const hit=add("circle",{cx,cy,r:7,fill:"transparent",class:"plot-point"});
    hit.onclick=()=>{selector.value=String(i);draw();};
  });
  function draw(){
    const r=rows[Number(selector.value)];
    ring.setAttribute("cx",x(100*r.excess));ring.setAttribute("cy",y(r.ratio));
    const results=[["Above onset",(100*r.excess).toFixed(5)+"%"],
      ["Leading rate",r.leading_rate.toExponential(3)],["One cell",r.leading_rate<0?"Stable":"Unstable"]];
    if(r.hexagon_rate!=null)results.push(["Hexagon rate",r.hexagon_rate.toExponential(3)],["Roll rate",r.roll_rate.toExponential(3)]);
    details("rectangleStats",results);
  }
  selector.value=String(rows.findIndex(r=>r.ratio===.5));selector.onchange=draw;draw();
  text("rectangleNote","On one cell at a ratio of 0.5 the unequal pattern and the regular hexagon both resist small shape changes. At 0.25 only the unequal pattern does. On much larger domains both unequal patterns have growing disturbances. See Robustness for the measured rates.");
}
function robustness(basin,multicell,bias,continuation){
  const gain=r=>(r.excess*100).toFixed(5)+"%";
  const branch=kind=>continuation.tracks.filter(t=>t.kind===kind).sort((a,b)=>b.n-a.n)[0];
  const even=branch("even"),bulk=branch("bulk");
  table("branchTable",["Field","Roll meeting","Gain turn","Equal hexagon"],[
    ["Scalar",gain(bulk.roll),"—",bulk.hexagons.map(gain).join(" and ")],
    ["Contoured · X < 0",gain(even.roll),"—","—"],
    ["Contoured · X > 0","Unresolved",gain(even.fold),gain(even.hexagons[0])]
  ]);
  function draw(){
    const ratio=Number(id("fieldRatio").value);
    const field=multicell.fields.find(f=>f.ratio===ratio);
    const probes=field.long_waves.filter(r=>r.n===19&&r.m===48&&r.residue.join()==="2,1");
    const label=v=>v<0?"Decay":"Growth";
    table("growthTable",["Cells per side","Rate per time unit","Effect"],probes.map(r=>
      [r.cells,r.rate.toExponential(4),label(r.rate)]));
    id("growthTable").querySelectorAll("tr").forEach((row,i)=>{
      if(i&&probes[i-1].rate>0)row.classList.add("growing");
    });
    const slow=probes.find(p=>p.cells===96);
    text("growthNote","This direction switches sign between "+field.bracket.join(" and ")+
      " cells. At 96 cells the disturbance takes about "+(1/slow.rate/1e6).toFixed(1)+
      " million model time units to grow by a factor of 2.72. A nonlinear check at 129 cells confirms initial growth.");
    const selected=r=>r.ratio===ratio&&r.kernel==="finite"&&r.m===48;
    const rows=bias.rows.filter(r=>selected(r)&&bias.common_biases.includes(r.bias));
    table("biasTable",["Offset","Unequal","Hexagon","Roll"],rows.map(r=>
      [r.bias,label(r.leading_rate),label(r.hexagon_rate),label(r.roll_rate)]));
    const bracket=rate=>bias.crossings.find(r=>selected(r)&&r.rate===rate).bracket.join(" and ");
    text("biasNote","As the offset increases, the unequal pattern gains stability between "+
      bracket("leading_rate")+". The equal hexagon loses stability between "+bracket("hexagon_rate")+".");
  }
  function counts(){
    const time=Number(id("basinTime").value);
    const rows=basin.trials.filter(t=>t.m===24&&!t.shift);
    const periods=[...new Set(rows.map(t=>t.period_factor))];
    const families=periods.map(p=>rows.filter(t=>t.period_factor===p)
      .flatMap(t=>t.runs.map(r=>r.trace.find(x=>x.time===time).family)));
    table("basinTable",["Period","40.89°","60°","Mixed","Other"],families.map((fs,i)=>{
      const count=k=>fs.filter(f=>f===k).length;
      return [+(100*periods[i]).toFixed(1)+"%",count("oblique"),count("regular"),count("mixed"),count("other")+count("single")];
    }));
    const switches=families[0].filter((f,i)=>f!==families[periods.indexOf(1)][i]).length;
    text("basinNote","At time "+time.toLocaleString("en-US")+", shortening the period by 5% changes "+
      switches+" of 12 matched classifications.");
  }
  id("fieldRatio").onchange=draw;draw();
  id("basinTime").onchange=counts;counts();
}
function limits(first,curvature,beyond,rollLimit){
  const chart=id("directionPlot"),ratio=id("fieldRatio"),gain=id("beyondGain");
  function add(tag,attrs,label){
    const el=document.createElementNS(chart.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    if(label!=null)el.textContent=label;
    chart.append(el);
  }
  function directions(){
    const r=Number(ratio.value);
    const f=first.fields.find(v=>v.ratio===r),c=curvature.rows.find(v=>v.ratio===r&&v.m===48);
    const cx=240,cy=186,R=161;
    const point=(a,radius=R)=>[cx+radius*Math.cos(a*Math.PI/180),cy-radius*Math.sin(a*Math.PI/180)];
    const sector=(a,b,color)=>add("path",{d:"M240 186L"+point(a)+"A161 161 0 0 0 "+point(b)+"Z",fill:color});
    chart.replaceChildren();
    sector(0,180,"#2c393e");
    for(const [a,b] of c.growing_deg)sector(a,b,"#236955");
    for(let i=0;i<=180;i+=30){
      const [x,y]=point(i),[u,v]=point(i,R+16);
      add("line",{x1:cx,y1:cy,x2:x,y2:y,stroke:"#a5c1bd","stroke-opacity":.55,"stroke-dasharray":"3 4"});
      add("text",{x:u,y:v+5,"text-anchor":"middle"},(i>90?i-180:i)+"°");
    }
    for(const a of c.maxima_deg){
      const [x,y]=point(a);
      add("line",{x1:cx,y1:cy,x2:x,y2:y,stroke:"#ffca80","stroke-width":3});
    }
    add("circle",{cx,cy,r:4,fill:"#f3f0e5"});
    add("rect",{x:44,y:226,width:17,height:14,fill:"#236955"});
    add("text",{x:68,y:238},"Growth");
    add("rect",{x:156,y:226,width:17,height:14,fill:"#2c393e"});
    add("text",{x:180,y:238},"Decay");
    add("line",{x1:264,y1:233,x2:287,y2:233,stroke:"#ffca80","stroke-width":3});
    add("text",{x:296,y:238},"Fastest growth");
    const total=f.sizes.reduce((a,t)=>a+t.cells*t.cells-1,0);
    text("firstSize","The first growing disturbance appears at "+f.first+" × "+f.first+" cells. The search covers "+total.toLocaleString("en-US")+" nonzero sectors across the tested sizes, including opposite directions.");
    const [a,b]=c.growing_deg[0];
    const window=a===0?"less than "+b.toFixed(2)+"°":"between "+a.toFixed(2)+"° and "+b.toFixed(2)+"°";
    const description="Very long waves grow at angles "+window+" from the first wave on either side. The fastest directions are ±"+c.maxima_deg[0].toFixed(2)+"°. At 30° the growth coefficient reaches "+(100*c.at_30[0]/c.maximum).toFixed(1)+"% of the maximum.";
    text("firstAngle",description);
    chart.setAttribute("aria-label",description);
  }
  function arms(){
    const e=Number(gain.value),bySize=new Map();
    for(const t of beyond.tracks.filter(t=>t.m===48)){
      bySize.set(t.n,{small:t.small.find(v=>v.excess===e),large:t.large.find(v=>v.excess===e)});
    }
    for(const t of beyond.checks.filter(t=>t.m===48&&t.excess===e)){
      if(!bySize.has(t.n))bySize.set(t.n,{});
      bySize.get(t.n)[t.arm]=t;
    }
    const format=v=>v?.ratio==null?"—":v.ratio.toFixed(6);
    table("beyondTable",["Sites per side","Small X","Large X"],Array.from(bySize,([n,t])=>[n,format(t.small),format(t.large)]));
    text("beyondNote",e===.15?"The finer 63-site restart of the small wave did not converge at this gain. The available solutions cannot establish a branch endpoint.":"All rows use 48 orientations. A change with spatial resolution can persist even when each discrete equation is solved accurately.");
  }
  const rows=rollLimit.rows.filter(r=>r.excess===4&&r.n===41);
  table("rollLimitTable",["Orientations","Standard","Half-bin shift"],[24,48,72].map(m=>
    [m,...[0,.5].map(offset=>rows.find(r=>r.m===m&&r.offset===offset).transverse_rate.toFixed(5))]));
  ratio.addEventListener("change",directions);directions();
  gain.onchange=arms;arms();
}
function controlsStudy(angular,periodic){
  const size=id("angularSize"),protocol=id("periodicProtocol");
  const grids=[...new Set(angular.rows.map(row=>row.n))].sort((a,b)=>a-b);
  grids.forEach(n=>size.add(new Option(n+" × "+n,n)));
  size.value=String(grids.at(-1));
  const onset=v=>v.critical_mu==null?"None":v.critical_mu.toFixed(3);
  function sampling(){
    const rows=angular.references.map(r=>{
      const sample=angular.rows.find(a=>a.m===r.m&&a.n===Number(size.value));
      return [r.m,onset(sample.full),onset(sample.sampled),onset(r.integral),onset(r.fixed_subtraction)];
    });
    table("angularTable",["Channels","Full","441 modes","Integrated","Fixed term"],rows);
    const edge=angular.rows.find(a=>a.n===Number(size.value)&&a.full.critical_mu<a.sampled.critical_mu-1e-7);
    text("edgeNote",edge?"With "+edge.m+" channels, mode ("+edge.full.mode.join(", ")+") at the grid resolution limit grows first. The common set misses it.":
      "The full and restricted grids agree on the onset at all four orientation counts.");
  }
  function drive(){
    const rows=periodic.rows.filter(r=>r.kind==="even"&&r.excess>0&&r.dt===.03125&&r.protocol===protocol.value);
    table("periodicTable",["Period","Response peak","Predicted","Measured"],rows.map(r=>
      [r.period,r.orbit_peak.toFixed(4),r.predicted_rate.toFixed(6),r.observed_rate.toFixed(6)]));
    text("periodicNote",protocol.value==="fixed_input"?
      "The growth rate crosses zero near a period of "+periodic.crossing.period.toFixed(3)+". Slower inputs produce larger uniform responses and suppress spatial growth.":
      "Once the uniform response amplitude is matched, the predicted rate is independent of period. The small simulated differences decrease as the time step shrinks.");
  }
  size.onchange=sampling;sampling();
  protocol.onchange=drive;drive();
}
function people(center){
  const {drawings,interface:generated}=center.studies;
  const chart=id("centerPlot");
  const fmt=v=>v.toFixed(4).replace("-","−");
  function add(tag,attrs,label){
    const el=document.createElementNS(chart.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    if(label!=null)el.textContent=label;
    chart.append(el);
  }
  function draw(){
    const key=id("centerMetric").value;
    const rows=[["Model",{mean:center.model.means[key]}],["Freehand",drawings.pooled[key]],["Interface",generated.pooled[key]]];
    table("centerTable",["Set","Mean","95% interval"],rows.map(([k,v])=>[k,fmt(v.mean),v.ci95?v.ci95.map(fmt).join(" to "):"Fixed"]));
    chart.replaceChildren();
    const step={random:.004,near:.02,far:.075}[key]||.05;
    const x=v=>188+v*76/step;
    for(let i=-1;i<=4;i++){
      const pos=x(step*i);
      add("line",{x1:pos,x2:pos,y1:10,y2:147,stroke:i?"#354144":"#9fa9aa"});
      add("text",{x:pos,y:174,"text-anchor":"middle"},String(+(step*i).toFixed(3)));
    }
    rows.forEach(([name,r],i)=>{
      const y=31+49*i,color=i?"#93dfc6":"#ffca80";
      add("text",{x:4,y:y+5},name);
      if(r.ci95){
        const [a,b]=r.ci95.map(x);
        add("path",{d:"M"+a+" "+y+"H"+b+"m0 -6v12M"+a+" "+(y-6)+"v12",stroke:color,"stroke-width":3});
      }
      add("circle",{cx:x(r.mean),cy:y,r:6,fill:color});
    });
    chart.setAttribute("aria-label",id("centerMetric").selectedOptions[0].textContent+". "+rows.map(([name,r])=>name+" "+fmt(r.mean)).join(", "));
    text("centerNote",key==="random"?"Randomizing Fourier phases preserves the power spectrum. Both human intervals now include zero.":
      "The fixed model average exceeds both human averages. The advantage remains positive in both tasks after subtracting the randomized control.");
  }
  table("conditionTable",["Method","People","11 Hz","40 Hz","80 Hz"],[drawings,generated].map((s,i)=>
    [i?"Interface":"Freehand",s.participants,...s.conditions.map(r=>fmt(r.primary.mean))]));
  id("centerMetric").onchange=draw;draw();
}
async function start(){
  const data=id("atlasData");
  const list=["emergence","late","registration","domains","sidebands","relaxation","bridge","transients","match",
    "period","episode-grid","detuning","competition","oblique","alignment","third","retinal","editions","exchange","hexagon","rectangle",
    "center","basin","multicell","bias","continuation","angular","periodic","first","curvature","beyond","roll-limit"].map(s=>"bressloff-"+s);
  const [main,late,geometry,wide,stability,extended,bridge,squares,matched,period,grid,rates,competition,oblique,
    alignment,third,retinal,editions,exchange,hexagon,rectangle,center,basin,multicell,bias,continuation,angular,periodic,
    first,curvature,beyond,rollLimit]=data?JSON.parse(data.textContent):await Promise.all(list.map(async f=>{
    const response=await fetch("../reports/"+f+".json");
    if(!response.ok)throw Error(f+" returned "+response.status);
    return response.json();
  }));
  noise(main,late);figures(geometry);larger(wide,stability,extended);
  episodes(squares);solvers(bridge,matched);
  sensitivity(period,grid,rates,competition,oblique,alignment,third);
  paperChecks(retinal,editions,exchange,hexagon);
  rectangularStates(rectangle,hexagon);
  robustness(basin,multicell,bias,continuation);people(center);
  controlsStudy(angular,periodic);
  limits(first,curvature,beyond,rollLimit);
  if(!data)enableLive(main.trials.filter(t=>t.test==="primary"));
  const links=Array.from(id("tabs").querySelectorAll("button"));
  function open(page){
    links.forEach(b=>{
      const active=b.dataset.page===page;
      b.setAttribute("aria-pressed",String(active));id(b.dataset.page).hidden=!active;
    });
  }
  links.forEach(b=>b.onclick=()=>open(b.dataset.page));
  if(links.some(b=>b.dataset.page===location.hash.slice(1)))open(location.hash.slice(1));
  id("results").hidden=false;id("status").hidden=true;
}
start().catch(e=>text("status","Could not render the atlas. "+e.message));
