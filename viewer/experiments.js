"use strict";
const storageKey = "v1.saved-frames.v1";
function decodePixels(data, width, height, channels = 1) {
  const raw = atob(data);
  if (![1,3].includes(channels) || raw.length !== width * height * channels)
    throw new Error("Frame dimensions do not match the data.");
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i=0, j=0; i<raw.length; i+=channels, j+=4) {
    pixels[j] = raw.charCodeAt(i);
    pixels[j+1] = raw.charCodeAt(i + (channels === 3 ? 1 : 0));
    pixels[j+2] = raw.charCodeAt(i + channels - 1);
    pixels[j+3] = 255;
  }
  return pixels;
}

function historyWithRun(history, run) {
  return [run, ...history.slice(0, 3)];
}

function runUrl(params) {
  return "index.html?" + new URLSearchParams(params);
}

function savedRuns() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function downloadReport(value, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(value)], {type:"application/json"}));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

function reportRows(key, data) {
  const row = (label, image, metrics, note, params) =>
    ({label, image, metrics, note, params, report:key, model_family:data.model_family});
  switch (key) {
    case "exploratory-fields":
      return data.examples.map(x => ({...row(x.label,x,x.metrics,x.note),model_family:x.model_family}));
    case "figure-targets/bressloff-generated-stills":
      return data.stills.map(x=>row(x.preset.label, {...x.image,width:x.width,height:x.height},
        {geometry:x.geometry,comparison:x.source_comparison,acceptance:x.acceptance},
        "Visual-field mask. The fit uses the same target as the score. Open the original preset to explore its baseline.",
        {paper_preset:x.preset.id,view:"retinal"}));
    case "rule-2011-sweep":
      return data.points.map(x=>row(`Rule · ${x.period_ms} ms · A ${x.amplitude}`,x.thumbnail,
        {family:x.spatial_family,response:x.response_mode,period_ms:x.period_ms,amplitude:x.amplitude,
          strength:x.pattern_strength,seed:x.seed_pattern},x.classification_note));
    case "mackay-localized-input":
      return data.examples.map(x=>row(x.label,x.output_thumbnail,{solver:x.fixed_point,...x.metrics},x.expected_behavior));
    case "bolelli-time-periodic-input":
      return data.examples.map(x=>row(x.label,x.amplitude_thumbnail,{...x.metrics,comparison:x.source_target},
        "One-dimensional response amplitude across the field."));
    case "nicks-orthogonal-response":
      return data.examples.map(x=>row(x.label,x.retinal_response_thumbnail,x.metrics,x.expected_behavior));
  }
}

async function compareRuns() {
  const message = document.querySelector("#message");
  const keys = ["figure-targets/bressloff-generated-stills","exploratory-fields",
    "rule-2011-sweep","mackay-localized-input","bolelli-time-periodic-input","nicks-orthogonal-response"];
  const rows = savedRuns();
  const failed = [];
  const results = await Promise.allSettled(keys.map(async key => {
    const response = await fetch(`../reports/${key}.json`);
    if (!response.ok) throw new Error(key);
    return reportRows(key,await response.json());
  }));
  results.forEach((result,i) => {
    if (result.status === "fulfilled") rows.push(...result.value);
    else failed.push(keys[i]);
  });
  message.textContent = failed.length ? "Unavailable reports — " + failed.join(", ") :
    "Each panel uses its own intensity scale. A close visual match alone cannot establish calibration.";
  if (!rows.length) return;
  const panels = [...document.querySelectorAll("article")];
  const selection = () => panels.map(panel => rows[panel.querySelector("select").selectedIndex]);
  panels.forEach((panel,index) => {
    const selector = panel.querySelector("select");
    rows.forEach((row,i)=>selector.add(new Option(row.label,String(i))));
    selector.selectedIndex = Math.min(index,rows.length-1);
    function render() {
      const current = rows[selector.selectedIndex];
      const {width,height,data_base64,channels} = current.image;
      const canvas = panel.querySelector("canvas");
      canvas.width = width;
      canvas.height = height;
      canvas.classList.toggle("profile", height===1);
      canvas.setAttribute("aria-label",current.label);
      canvas.getContext("2d").putImageData(new ImageData(decodePixels(data_base64,width,height,channels),width,height),0,0);
      panel.querySelector("h2").textContent = current.model_family.replaceAll("_"," ");
      panel.querySelector("p").textContent = current.note;
      panel.querySelector("pre").textContent = JSON.stringify(current.metrics,null,2);
      const link = panel.querySelector("a");
      link.hidden = !current.params;
      if (current.params) link.href = runUrl(current.params);
    }
    selector.onchange = render;
    render();
  });
  document.querySelector("#download").onclick = () => downloadReport({format:"v1-comparison-1",runs:selection()},"v1-comparison.json");
  const clear = document.querySelector("#clear");
  clear.hidden = !savedRuns().length;
  clear.onclick = () => { localStorage.removeItem(storageKey); location.reload(); };
}
if (typeof module !== "undefined") module.exports = {decodePixels,historyWithRun,runUrl,reportRows};
else if (document.querySelector("#comparison")) compareRuns().catch(e=>{document.querySelector("#message").textContent=e.message;});
