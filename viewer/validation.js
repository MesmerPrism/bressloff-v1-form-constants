"use strict";

const byId = id => document.getElementById(id);
const show = (id, value) => { byId(id).textContent = value; };
const modes = ["Periodic", "Jittered", "Paired"];
const colors = ["#7fd2bf", "#ecb764", "#c5a5ef"];
const small = n => n.toExponential(2);

function table(id, labels, rows) {
  const el = document.createElement("table");
  for (const [i, values] of [labels, ...rows].entries()) {
    const row = el.insertRow();
    for (const value of values) {
      const cell = document.createElement(i ? "td" : "th");
      cell.textContent = value;
      row.append(cell);
    }
  }
  byId(id).replaceChildren(el);
}

function chart(id, values, ymax) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 360 200");
  svg.setAttribute("aria-hidden", "true");
  function mark(name, attrs, value) {
    const node = document.createElementNS(ns, name);
    for (const [key, val] of Object.entries(attrs)) node.setAttribute(key, val);
    if (value != null) node.textContent = value;
    svg.append(node);
  }
  function label(x, y, value) {
    mark("text", {x, y, fill:"#c3c3c3", "text-anchor":"middle", "font-size":12}, value);
  }
  for (let i = 0; i <= 4; i++) {
    const y = 168-i*38;
    mark("line", {x1:50, x2:350, y1:y, y2:y, stroke:"#424242"});
    label(22, y+4, +(i*ymax/4).toFixed(3));
  }
  [3, 8, 10, 18].forEach((hz, i) => label(87+i*75, 190, hz+" Hz"));
  values.forEach((v, i) => {
    const h = v/ymax*152;
    const mode = Math.floor(i/4);
    mark("rect", {x:62+75*(i%4)+17*mode, y:168-h, width:14, height:h, fill:colors[mode]});
  });
  byId(id).replaceChildren(svg);
}

function empirical(data) {
  const {observed, probes} = data.amaya;
  const cells = observed.cells;
  const choices = byId("probe");
  for (const p of probes) choices.add(new Option("Drive "+p.effective_drive+" · "+p.dt_ms+" ms steps"));
  modes.forEach((name, i) => {
    const key = document.createElement("span");
    key.style.color = colors[i];
    key.textContent = "■ "+name+"  ";
    byId("legend").append(key);
  });
  chart("human", cells.map(c => c.score), 100);
  function refresh() {
    const p = probes[choices.selectedIndex];
    chart("model", p.mean_contrast, Math.max(.16, ...p.mean_contrast));
    const max = p.mean_contrast.indexOf(Math.max(...p.mean_contrast));
    show("agreement", "Rank correlation "+p.rank_correlation.toFixed(2)+" across 12 conditions. Ratings peak at 10 Hz. Model contrast peaks at "+cells[max].hz+" Hz. Very small simulated differences can affect ranks.");
    table("cells", ["Condition", "Hz", "Rating ± SEM", "Contrast"],
          cells.map((c, i) => [modes[Math.floor(i/4)], c.hz,
            c.score.toFixed(1)+" ± "+c.sem.toFixed(1), small(p.mean_contrast[i])]));
  }
  choices.addEventListener("change", refresh);
  refresh();
  show("mouse", "Reported mouse peaks at "+data.mouse.reported_hz.join(", ")+" Hz. Ring peaks at "+data.mouse.ring_resonances_hz.join(", ")+" Hz in the 2–50 Hz scan.");
}

function rule(data) {
  const d = data.figure8d;
  const count = d.rows.reduce((sum, r) => sum+r.width_unit_errors.length, 0);
  show("rule", "Across "+count+" boundaries at "+d.rows.length+" periods, β RMS error falls from "+d.rms.legacy_errors.toFixed(5)+" to "+d.rms.width_unit_errors.toFixed(5)+" with the scale 4π/32.");
  table("cycles", ["Figure 7 input", "Response cycle", "Depth"],
        data.figure7.map(r => [r.period_ms+" ms", r.response_periods+"T", r.depth.toFixed(4)]));
  const select = byId("period");
  data.figure2.forEach(r => select.add(new Option(r.period_ms+" ms")));
  function draw() {
    const r = data.figure2[select.selectedIndex];
    const raw = atob(r.data_base64);
    const canvas = byId("field");
    canvas.width = r.width;
    canvas.height = r.height;
    const ctx = canvas.getContext("2d");
    const pixels = ctx.createImageData(r.width, r.height);
    if (raw.length !== pixels.data.length/4) throw Error("Unexpected field dimensions");
    for (let i = 0; i < raw.length; i++) {
      const v = raw.charCodeAt(i)/255;
      pixels.data.set([24+110*v, 20+195*v, 32+156*v, 255], i*4);
    }
    ctx.putImageData(pixels, 0, 0);
    show("phase", r.height*r.sample_interval_ms+" ms window · spatial correlation at T = "+r.corr_t.toFixed(3)+" and at 2T = "+r.corr_2t.toFixed(3)+". Color is normalized within each run.");
  }
  select.addEventListener("change", draw);
  draw();
}

function other(b, n, localized, images) {
  const methods = [["Freehand", images.drawings], ["Generative", images.interface]];
  table("recreations", ["Method", "Hz", "Contrast", "Orientation"],
        methods.flatMap(([label, study]) => images.frequency_order_hz.map((hz, i) =>
          [label+" (n="+study.participants+")", hz, study.metrics.contrast.means[i].toFixed(3),
            study.metrics.ring_bias.means[i].toFixed(3)])));
  const biases = images.generated.map(row => row.ring_bias);
  show("recreationRange", "For comparison, the "+biases.length+" generated Bressloff presets span "+
    Math.min(...biases).toFixed(3)+" to "+Math.max(...biases).toFixed(3)+
    " on the orientation measure. These presets have no assigned flicker rate.");
  const pairs = b.panels.filter(p => p.mean_axial_error_deg != null);
  const close = pairs.filter(p => p.mean_axial_error_deg < .25);
  const worst = pairs.reduce((a, v) => a.mean_axial_error_deg > v.mean_axial_error_deg ? a : v);
  show("axes", close.length+" of "+pairs.length+" contour pairs agree within 0.25° on average. The largest error is "+worst.mean_axial_error_deg.toFixed(2)+"° in "+worst.retinal_figure+".");
  table("pairs", ["Cortical → retinal", "Transported", "Without transport"],
        pairs.map(p => [p.cortical_figure+" → "+p.retinal_figure,
          p.mean_axial_error_deg.toFixed(3)+"°", p.without_transport_deg.toFixed(3)+"°"]));
  const runs = n.nicks.figure10.baseline;
  show("nicks", "The largest final RMS across "+runs.length+" baseline runs is "+small(Math.max(...runs.map(r => r.final_rms)))+".");
  table("stationary", ["Tamekue figure", "Iterations", "Residual", "Orthogonal RMS"],
        [...n.localized.table1, n.localized.figure13_fine_long_run].map(r =>
          [r.figure, r.iterations, small(r.fixed_point_defect), small(r.orthogonal_rms)]));
  const {figure5, figure8} = localized.bolelli;
  show("poles", "The independent pole calculation and Rust agree within "+small(Math.max(...figure5.map(r => r.max_absolute_error)))+". The third Figure 5 curve still differs from its printed scale. All simulations here use the printed value.");
  table("closures", ["Transfer law", "Grid", "Closure", "Converged"],
        figure8.map(r => [r.law+(r.initialization === "cycle_average" ? " · warm" : ""),
          r.nx+" × "+r.ny, small(r.closure), r.converged ? "Yes" : "No"]));
}

async function start() {
  const files = ["empirical-validation", "rule-independent-validation", "bressloff-holdout",
                 "nicks-independent-validation", "localized-validation", "recreation-checks"];
  const [e, r, ...others] = await Promise.all(files.map(async file => {
    const res = await fetch("../reports/"+file+".json");
    if (!res.ok) throw Error(file+" returned "+res.status);
    return res.json();
  }));
  empirical(e);
  rule(r);
  other(...others);
  byId("status").hidden = true;
  byId("results").hidden = false;
}

start().catch(e => show("status", "Could not read the validation reports. "+e.message));
