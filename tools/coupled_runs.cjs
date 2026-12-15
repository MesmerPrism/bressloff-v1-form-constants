// Stream generated fields only. This stage never opens the empirical archives.
const { Field, mechanisms, project, moments } = require("../viewer/coupled-core.js");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const digest = name => crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname, "..", name))).digest("hex");
const protocol = digest("docs/COUPLED_PROTOCOL.md");
const core = digest("viewer/coupled-core.js");
const studies = Object.keys(mechanisms);
for (const name of studies) {
  const primary = ["rule","coupled"].includes(name);
  for (const dt of primary ? [1,.5] : [1]) {
    const frequencies = [11,40,80,18];
    if (primary && dt === 1) frequencies.push(3,8,10,15,20,25,30,33);
    for(const frequency of frequencies) for(let seed=1;seed<=4;seed++) {
      const field = new Field({name,frequency,seed,dt});
      const frames=[];
      const period=1000/frequency;
      const start=Math.ceil(2000/period-1e-10);
      let previous=null;
      for(let k=0;k<4;k++) {
        const at=Math.round((start+k/4)*period/dt);
        field.advance(at-Math.round(field.t/dt));
        const projection = Float32Array.from(project(field.e,32,192));
        const {mean,sd}=moments(field.e);
        const change=previous?Math.sqrt(previous.reduce((v,x,i)=>v+(field.e[i]-x)**2,0)/previous.length):null;
        frames.push({time_ms:field.t, mean,sd,change,
          image:Buffer.from(projection.buffer).toString("base64")});
        previous=field.e.slice();
      }
      process.stdout.write(JSON.stringify({protocol,core, ...field.options, rate:field.rate,frames})+"\n");
    }
  }
  console.error("Forward fields complete", name);
}
