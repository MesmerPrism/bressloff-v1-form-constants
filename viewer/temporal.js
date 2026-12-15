"use strict";

const byId = id => document.getElementById(id);
const show = (id, value) => { byId(id).textContent = value; };
const mean = xs => xs.reduce((a,b) => a+b,0)/xs.length;
const names = { baseline:"Original pulses", weak:"Weak feedback · exploratory", retinal:"Low-pass", adaptation:"Adaptation",
  relay_10:"Relay · 10 Hz", cascade:"Combined filters", relay_8:"Relay · 8 Hz",
  relay_9:"Relay · 9 Hz", relay_11:"Relay · 11 Hz", relay_12:"Relay · 12 Hz" };

function table(id,labels,rows) {
  const el=document.createElement("table");
  [labels,...rows].forEach((values,i) => {
    const row=el.insertRow();
    for(const text of values) {
      const cell=document.createElement(i ? "td":"th");
      cell.textContent=text;
      row.append(cell);
    }
  });
  byId(id).replaceChildren(el);
}

function plot(id,hz,values,color,min,max,dc) {
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 420 224");
  svg.setAttribute("aria-hidden","true");
  function mark(tag,attrs,label) {
    const item=document.createElementNS(svg.namespaceURI,tag);
    for(const [key,val] of Object.entries(attrs)) item.setAttribute(key,val);
    if(label!=null) item.textContent=label;
    svg.append(item);
  }
  const x=f => 41+354*Math.log(f/hz[0])/Math.log(hz.at(-1)/hz[0]);
  const y=v => 182-156*(v-min)/(max-min);
  const label=(x,y,t)=>mark("text",{x,y,"font-size":13,"text-anchor":"middle",fill:"#bcc8c5"},t);
  const step = min<0 ? 10:(max-min)/4;
  for(let tick=min; tick<=max; tick+=step) {
    mark("line",{x1:40,x2:399,y1:y(tick),y2:y(tick),stroke:tick===0?"#85918d":"#394542"});
    label(17,y(tick)+4,tick);
  }
  if(dc!=null) mark("line",{x1:40,x2:399,y1:y(dc),y2:y(dc),stroke:"#d3d9d6","stroke-dasharray":"5 5"});
  mark("polyline",{points:hz.map((f,i)=>x(f)+","+y(values[i])).join(" "),stroke:color,fill:"none","stroke-width":2.5});
  const peak=Math.max(...values);
  hz.forEach((f,i)=>{
    label(x(f),205,f);
    mark("circle",{cx:x(f),cy:y(values[i]),r:values[i]===peak?6:4,stroke:color,fill:values[i]===peak?color:"#1b2121","stroke-width":2});
  });
  label(220,222,"Hz");
  byId(id).replaceChildren(svg);
}

function charts(data, controls, people, transfer) {
  const picker=byId("mechanism"),control=byId("control");
  for(const [key,label] of Object.entries(names)) picker.add(new Option(label,key));
  picker.value="cascade";
  function redraw() {
    const key=byId("dataset").value;
    const amaya=key==="geometry";
    const {hz,curves,observed}=data.datasets[amaya?"sves":"vhq"];
    const ratings=observed[key];
    const peak=hz[ratings.indexOf(Math.max(...ratings))];
    const weak=picker.value==="weak";
    control.disabled=picker.value==="baseline"||weak;
    if(control.disabled) control.value="native";
    const row=weak ? transfer.datasets[amaya?"sves":"vhq"] : curves[picker.value][control.value];
    const rates=row.points.map(x=>x.rate);
    const dc=weak ? row.dc_rate : controls.dc[amaya?2:1][1].rate;
    show("ratingLabel",amaya?"Geometry · 20 participants · 0 to 100":
      (key==="detail"?"Detail":"Geometry")+" · 51 participants · 1 to 5");
    plot("ratings",hz,ratings,"#80d9bf",amaya?0:1,amaya?100:5);
    plot("rates",hz,rates,"#f2bf75",Math.min(-10,10*Math.floor(Math.min(...rates)/10)),
      Math.max(10,10*Math.ceil(Math.max(...rates)/10)),dc);
    show("comparison","Ratings peak at "+peak+" Hz. Model growth peaks at "+row.peak_hz+
      " Hz. Rank correlation is "+row.rho[key].toFixed(2)+".");
    const explanations={native:"All inputs preserve the original mean. Filtering can change both shape and strength.",
      matched:"The filtered pulses have been rescaled to restore the original variation about the mean.",
      amplitude:"The original pulse shape is retained, with variation reduced or increased to match the filter."};
    const conditions=weak ? "This exploratory setting changes pulse height to 0.45, tonic input to 0.05 and orientation gain to 0.1. We chose it after inspecting the 11 and 40 Hz results." : explanations[control.value];
    show("explanation",conditions+" Constant input gives "+dc.toFixed(2)+
      " per second."+(amaya?" The pulses approximate 30% duty.":" The model uses its original pulse width. The study’s exact duty cycle is unknown."));
    table("numbers",["Hz","Rating","Growth / s","Mode","Step (ms)"],hz.map((f,i)=>{
      const p=row.points[i];
      return [f,ratings[i].toFixed(2),p.rate.toFixed(3),p.mode.join(", "),(1000/f/p.steps).toFixed(3)];
    }));
    show("refine","Halving the step changes growth by at most "+row.max_change.toExponential(2)+
      " per second. Sign changes across frequencies · "+row.flips+".");
    byId("individuals").hidden=amaya;
    if(!amaya) {
      const m=people.samples.included.metrics[key];
      show("individuals","At 16 Hz, "+m.individual_peaks.including_ties_count[4]+" of 51 participants gave a highest rating, including ties. Only "+
        m.individual_peaks.sole_count[4]+" rated it uniquely highest. Resampling participants gives 16 Hz "+
        (100*m.group_peak_bootstrap.fractional_mass[4]).toFixed(1)+"% of the group peak weight, splitting ties equally.");
    }
  }
  for(const id of ["dataset","mechanism","control"]) byId(id).addEventListener("change",redraw);
  redraw();
}

function fields(data) {
  for(const [key,hz,label] of [["constant",11,"Constant"],["baseline",11,"Original · 11 Hz"],
      ["retinal",11,"Low-pass · 11 Hz"],["retinal",40,"Low-pass · 40 Hz"]]) {
    const row=data.checks.filter(r=>r.case===key && r.hz===hz).sort((a,b)=>a.dt_ms-b.dt_ms)[0];
    const figure=document.createElement("figure");
    const caption=document.createElement("figcaption");
    caption.textContent=label;
    const canvas=document.createElement("canvas");
    canvas.width=canvas.height=32;
    canvas.setAttribute("aria-label",label+" simulated excitation");
    const ctx=canvas.getContext("2d"),im=ctx.createImageData(32,32);
    const flat=atob(row.first_seed_e_at_start_u8);
    if(flat.length!==1024) throw Error("Unexpected field dimensions");
    for(let i=0;i<flat.length;i++) {
      const v=flat.charCodeAt(i)/255;
      im.data.set([15+150*v,22+230*v,31+177*v,255],4*i);
    }
    ctx.putImageData(im,0,0);
    const sub=document.createElement("span");
    sub.textContent="SD "+mean(row.sd).toFixed(5);
    figure.append(caption,canvas,sub);
    byId("frames").append(figure);
  }
  const runs=data.checks.filter(x=>x.case!=="constant"&&x.hz===11);
  show("fieldSummary","At 11 Hz, "+runs.filter(r=>r.resolved).length+" of "+runs.length+
    " tests across five input models and two time steps reach the SD threshold of 0.001 in every seed. At 40 Hz, the low-pass response is close to the steady-input result.");
}

function other(controls,people,eeg) {
  const fmt=x=>x.toFixed(2);
  table("rhythms",["10 Hz","Regular","Jittered","Paired"],
    [["Ratings",...Array.from("RNF",m=>fmt(controls.observed_10_hz[m]))],
    ...Object.entries(controls.cases).map(([k,c])=>[names[k],...Array.from("RNF",m=>fmt(c.rhythms[m].mean))])]);
  const diff=k=>people.samples.included.metrics[k].waveform_11_square_minus_sine;
  const interval=k=>fmt(diff(k).mean)+" (95% interval "+diff(k).paired_ci95.map(fmt).join(" to ")+")";
  show("waveform","At 11 Hz, the average square-wave minus sine-wave rating was "+interval("geometric")+
       " for geometry and "+interval("detail")+" for detail. The model comparison depends on the assumed mean drive.");
  const p=eeg.primary;
  show("eegSummary","Across "+(eeg.participants*eeg.trials_per_target*eeg.frequency_hz.length).toLocaleString("en-US")+
    " EEG trials, the largest mean attended response occurred at "+p.peak_hz+
    " Hz. The oscillator fits the full set best. A simple trend better predicts omitted frequency bands.");
  table("fits",["Curve","Full fit error","Held-out band error"],
    [["constant","Constant"],["linear_trend","Linear trend"],["single_pole","Low-pass"],["resonance","Oscillator"]].map(([k,name])=>
      [name,p.models[k].all_points_rmse.toFixed(3),p.models[k].blocked.rmse.toFixed(3)]));
}

async function start() {
  const embedded=byId("studyData");
  const files=["temporal","temporal-controls","temporal-observations","temporal-fields","physiology","gain-transfer"];
  const [data, controls, people, frames, eeg, transfer]=embedded ? JSON.parse(embedded.textContent) :
    await Promise.all(files.map(async file=>{
      const r=await fetch("../reports/"+file+".json");
      if(!r.ok) throw Error(file+" returned "+r.status);
      return r.json();
    }));
  charts(data,controls,people,transfer);
  fields(frames);
  other(controls,people,eeg);
  byId("results").hidden=false;
  byId("status").hidden=true;
}
start().catch(e=>show("status","Could not render the results. "+e.message));
