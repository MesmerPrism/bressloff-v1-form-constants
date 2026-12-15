"use strict";
(() => {
  const {Field,mechanisms,moments,project}=window.V1Coupling;
  const {renderer,quantize}=window.V1Display;
  const get=id=>document.getElementById(id);
  const write=(id,value)=>{ get(id).textContent=value; };
  const names={
    coupled:"Second-order differences of smoothed activity drive two orientation components. They feed back into excitation.",
    adaptation:"Activity above the initial level gradually inhibits excitation over 140 ms.",
    relay:"A simplified relay returns average activity after a 24 ms delay and an 18 ms filter.",
    boundary:"The experimental field reflects activity at its edges. The control wraps around.",
    pinwheel:"A periodic map of preferred orientations changes the local response to edges.",
    variation:"The seed changes both population time constants by the same factor between 0.8 and 1.2.",
    opponent:"Two differently driven responses compete through a slow opponent signal. The colors still show excitation.",
    context:"A slower layer integrates the broad spatial average and returns it to excitation."
  };
  if(location.pathname.includes("/assets/")) get("home").href="/projects/bressloff-v1-form-constants.html";
  const canvases=[...document.querySelectorAll("canvas")];
  const displays=canvases.slice(0,2).map(renderer);
  const menu=get("mechanism");
  for(const [name,label] of Object.entries(mechanisms)) if(name!=="rule") menu.add(new Option(label,name));
  const options=()=>({name:menu.value,frequency:+get("frequencyInput").value,drive:+get("drive").value,
                       gain:+get("gain").value,seed:+get("seed").value,dt:+get("dt").value});
  let fields=[],running=false,job=0,frame=0,last=0;
  function paint() {
    const stats=fields.map(f=>moments(f.e));
    const scale=Math.max(.02,...stats.map(s=>2*s.sd));
    const visual=get("projection").value==="retinal";
    fields.forEach((f,j)=>{
      const values=visual?project(f.e,32,256):f.e;
      displays[j].paint(quantize(values,stats[j].mean,scale),visual?256:32);
      write(j?"variant":"baseline","SD "+stats[j].sd.toFixed(5)+(stats[j].sd<.001?" · weak":""));
    });
    write("state",fields[0].t+" ms simulated · "+(running?"running":"paused")+" · "+displays[0].engine+" display");
  }
  function stop() {
    running=false;
    job++;
    cancelAnimationFrame(frame);
    write("run","Run");
    get("settle").disabled=false;
  }
  function reset() {
    stop();
    const opt=options();
    fields=[new Field({...opt,name:"rule"}),new Field(opt)];
    write("hz",opt.frequency+" Hz");
    write("amplitude",opt.drive.toFixed(2));
    write("coupling",opt.gain.toFixed(2));
    write("second",mechanisms[menu.value]);
    write("description",names[menu.value]);
    paint();
  }
  function advance(ms) {for(const f of fields) f.advance(ms/f.options.dt);}
  function tick(now) {
    if(!running)return;
    if(now-last>70) {
      last=now;
      advance(2);
      paint();
    }
    frame=requestAnimationFrame(tick);
  }
  function settle() {
    stop();
    const token=job;
    if(fields[0].t>=2000) {
      const opt=options();
      fields=[new Field({...opt,name:"rule"}),new Field(opt)];
    }
    get("settle").disabled=true;
    function chunk() {
      if(token!==job)return;
      const start=performance.now();
      do {advance(Math.min(10,2000-fields[0].t));}
      while(fields[0].t<2000 && performance.now()-start<25);
      if(fields[0].t<2000) {
        write("state","Calculating · "+fields[0].t+" / 2000 ms");
        frame=requestAnimationFrame(chunk);
      } else {
        get("settle").disabled=false;
        paint();
      }
    }
    chunk();
  }
  get("controls").addEventListener("reset",()=>setTimeout(reset,0));
  get("controls").addEventListener("input",event=>{
    if(event.target.id==="projection") {paint();return;}
    reset();
  });
  get("controls").addEventListener("submit",event=>event.preventDefault());
  get("run").onclick=()=>{
    if(running) {stop();paint();return;}
    stop();
    running=true;write("run","Pause");
    frame=requestAnimationFrame(tick);
  };
  get("step").onclick=()=>{stop();advance(5);paint();};
  get("settle").onclick=settle;
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden&&running) {stop();paint();}
  });
  get("save").onclick=()=>{
    stop();paint();
    const data={format:"v1-field-pair-v1",model_family:"rule_orientation_reduced_hybrid",
      implementation_status:"experimental",source_key:"coupled_protocol_v1",rights_status:"generated",
      public_claim_level:"diagnostic",projection:get("projection").value,
      pair:fields.map(f=>({params:f.options,t_ms:f.t,n:f.n,e:[...f.e],i:[...f.i],a:[...f.a],b:[...f.b]}))};
    const url=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
    const link=document.createElement("a");
    link.href=url;link.download="fields-"+menu.value+"-"+options().frequency+"Hz.json";
    link.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
  };
  function element(tag,text) {
    const el=document.createElement(tag); if(text!=null) el.textContent=text; return el;
  }
  function frequency(rows) {
    const max=Math.max(...rows.flatMap(row=>[row.rule,row.coupled]));
    for (const row of rows) {
      const button=element("button");
      const bars=element("span");bars.className="bars";
      const tip=row.hz+" Hz · control "+row.rule.toFixed(5)+" · orientation "+row.coupled.toFixed(5);
      button.title=tip;button.setAttribute("aria-label",tip);
      for(const value of [row.rule,row.coupled]) {
        const bar=element("i");bar.style.height=100*value/max+"%";bars.append(bar);
      }
      button.append(bars,document.createTextNode(row.hz+" Hz"));
      button.onclick=()=>{
        get("frequencyInput").value=row.hz;
        get("drive").value=.8;get("gain").value=2;get("seed").value=1;get("dt").value=1;
        menu.value="coupled";reset();settle();
        get("field").scrollIntoView();
      };
      get("chart").append(button);
    }
    write("sweepNote","The tallest bar is "+max.toFixed(3)+". Hover or focus a bar for its values. Selecting a frequency loads seed 1 at 2 s. The bars summarize four seeds across phases.");
    get("chart").addEventListener("focusin",e=>{if(e.target.title)write("sweepNote",e.target.title);});
  }
  function atlas(panels) {
    const choice=get("formChoice");
    for(const panel of panels) choice.add(new Option(panel.label));
    function update() {
      const panel=panels[choice.selectedIndex];
      for(const [index,bytes] of [panel.original,panel.transfer].entries()) {
        const bits=atob(bytes);
        const ctx=canvases[index+2].getContext("2d");
        const img=ctx.createImageData(192,192);
        for(let i=0;i<192*192;i++) {
          const bit=bits.charCodeAt(i>>3)&(128>>(i%8));
          img.data.set(bit?[230,230,210,255]:[12,21,24,255],i*4);
        }
        ctx.putImageData(img,0,0);
      }
      const scores=key=>panel.before[key].toFixed(3)+" → "+panel.after[key].toFixed(3);
      write("accuracy","Frequency similarity "+scores("spectral_cosine")+" · pixel overlap "+scores("pixel_dice"));
    }
    choice.onchange=update;update();
  }
  function evidence(data) {
    const percent=n=>(100*n).toFixed(1);
    function row(values) {
      const line=element("div");line.className="row";
      for(const v of values) line.append(element("span",v));
      get("scores").append(line);
    }
    row(["Method","11 Hz","40 Hz","80 Hz","95% interval"]);
    for(const [key,label] of [["drawings","Freehand"],["interface","Generative"]]) {
      const s=data.observations[key].fine12;
      row([label,...s.means.map(v=>percent(v)+"%"),s.ci95.map(percent).join(" to ")]);
    }
    write("finding",data.finding);
    for(const trial of data.registry) {
      const line=element("div");line.className="entry";
      const link=element("a",trial.title+" ↗");
      link.href=trial.url;link.target="_blank";link.rel="noopener noreferrer";
      const label=element("div");label.append(link,element("small",trial.label));
      line.append(label,element("p",trial.result));
      get("register").append(line);
    }
  }
  reset();
  // Initial static preview. No playback starts on page load.
  advance(600);paint();
  fetch("laboratory.json").then(res=>{
    if(!res.ok) throw Error("report unavailable");return res.json();
  }).then(data=>{
    frequency(data.sweep);atlas(data.panels);evidence(data);
  }).catch(()=>write("error","The comparison data could not load. Open this page through the lab server."));
})();
