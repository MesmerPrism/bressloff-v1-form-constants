// Additional resolution checks following the planned half-step comparison.
const { Field, moments }=require("../viewer/coupled-core.js");
const rows=[];
for(const hz of [11,40,80]) for(const dt of [.25,.125]) for(const seed of [1,2]) {
  const f=new Field({name:"coupled",frequency:hz,seed,dt});
  f.advance(2000/dt);
  let sd=0;
  for(let i=0;i<4;i++) {
    const at=Math.round((2000+i*250/hz)/dt);
    f.advance(at-f.t/dt);
    sd+=moments(f.e).sd/4;
  }
  rows.push({hz,dt,seed,sd});
}
const report={format:"coupled-time-refinement-v1",model_family:"rule_orientation_reduced_hybrid",
  source_key:"coupled_protocol_v1",implementation_status:"time_step_sensitivity",
  public_claim_level:"diagnostic",rights_status:"generated_metrics_only",calibration_claim_allowed:false,
  checks:rows};
const json=JSON.stringify(report,null,2)+"\n";
if(process.argv[2]) require("node:fs").writeFileSync(process.argv[2],json);
else process.stdout.write(json);
