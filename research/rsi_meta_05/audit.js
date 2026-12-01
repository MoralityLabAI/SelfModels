function audit(inputs,provenance){
 const [m2,c2,m3,c3]=inputs.map(JSON.parse),ck=(x,m)=>{if(!x)throw Error(m);};
 const unique=a=>new Set(a),diff=(a,b)=>a.filter(x=>!b.includes(x)),sort=a=>a.slice().sort(),eq=(a,b)=>JSON.stringify(sort(a))===JSON.stringify(sort(b));
 const key=(e,s,m)=>JSON.stringify([e,s,m]);
 ck(Object.keys(c2).length===9&&Object.keys(c3).length===9,"checkpoint roster");
 const hashes=[];
 for(const id of Object.keys(c2)){ck(c3[id],"missing checkpoint id");for(const h of [c2[id]["best.pt"].sha256,c2[id]["last.pt"].sha256,c3[id].best_sha256,c3[id].last_sha256]){ck(/^[a-f0-9]{64}$/.test(h),"invalid hash");hashes.push(h);}}
 ck(unique(hashes).size===36,"duplicate checkpoint identity");
 const old=m2.regression_models,modern=m3.evaluation.summaries;
 ck(old.length===11&&modern.length===14,"evaluation roster");
 ck(unique(old.map(r=>r.model)).size===11&&unique(modern.map(r=>key(r.experiment,r.suite,r.model))).size===14,"duplicate evaluation");
 const certs=m3.certificates;
 ck(certs.length===157&&certs.length===m3.certified_instances,"certificate count");
 const certKeys=certs.map(c=>JSON.stringify([c.experiment,c.suite,c.model,c.theorem]));
 ck(unique(certKeys).size===certs.length,"duplicate certificate instance");
 ck(certs.every(c=>c.source_sha256===c.replay_sha256&&/^[a-f0-9]{64}$/.test(c.source_sha256)),"certificate hash identity");
 const oldNative=old.find(x=>x.model==="native").solved,oldRows=[];
 for(const r of old){ck(r.cases===16&&r.solved.length===r.certified&&unique(r.solved).size===r.certified,"RAM02 solved roster");
 if(!["native","frequency"].includes(r.model))ck(r.checkpoint_sha256===c2[r.model]["best.pt"].sha256,"RAM02 checkpoint link");
 const added=diff(r.solved,oldNative),lost=diff(oldNative,r.solved);
 ck(eq(added,r.model_only_vs_native)&&eq(lost,r.native_only_vs_model),"RAM02 matched sets");
 oldRows.push({model:r.model,certified:r.certified,cases:r.cases,model_only:added.length,native_only:lost.length});}
 ck(oldRows.reduce((s,r)=>s+r.certified,0)===m2.certified_instances,"RAM02 totals");
 const selected=m3.evaluation.selected_models;
 for(const [name,s] of Object.entries(selected)){ck(s.sha256===c3[name+"_s"+s.seed].best_sha256,"RAM03 checkpoint link");}
 const modernRows=[];
 for(const r of modern){ck(r.solved.length===r.certified&&unique(r.solved).size===r.certified,"RAM03 solved roster");
 const matched=certs.filter(c=>key(c.experiment,c.suite,c.model)===key(r.experiment,r.suite,r.model)).map(c=>c.theorem);
 ck(eq(matched,r.solved),"certificate set mismatch");
 const native=modern.find(n=>n.experiment===r.experiment&&n.suite===r.suite&&n.model==="native").solved;
 const added=diff(r.solved,native),lost=diff(native,r.solved);
 ck(eq(added,r.model_only_vs_native)&&eq(lost,r.native_only_vs_model),"RAM03 matched sets");
 modernRows.push({experiment:r.experiment,suite:r.suite,model:r.model,certified:r.certified,cases:r.cases,model_only:added.length,native_only:lost.length});}
 ck(modernRows.reduce((s,r)=>s+r.certified,0)===certs.length,"RAM03 totals");
 const pairs=["native","frequency","loop32","loop64","flat64"].map(name=>{
 const prior=name==="native"||name==="frequency"?old.find(r=>r.model===name):old.find(r=>r.model===name+"_s"+selected[name].seed);
 const later=modern.find(r=>r.experiment==="primary"&&r.suite==="posthoc_fc13"&&r.model===name);
 return {model:name,seed:selected[name]?.seed??null,old_certified:prior.certified,new_certified:later.certified,retained:prior.solved.filter(x=>later.solved.includes(x)).length,lost:diff(prior.solved,later.solved).length,gained:diff(later.solved,prior.solved).length};
 });
 return {schema:"rsi-meta-05.checkpoint-provenance.v1",provenance,checkpoint_manifest_entries:hashes.length,distinct_declared_hashes:unique(hashes).size,checkpoint_links_verified:12,ram02_certified_instances:m2.certified_instances,ram03_certified_instances:certs.length,ram03_certificate_hash_pairs_agree:certs.length,oldRows,modernRows,posthoc_fc13_descriptive_pairs:pairs,checks:"passed",limitations:["Checkpoint bytes and Lean replay were not available in this audit; declared hashes and archived receipt consistency only.","RAM02 and RAM03 differ in grammar, training data, backend, budget and model architecture. Same-name and same-seed comparisons are descriptive, not isolated checkpoint-transfer experiments.","FC13 is exposed historical regression; prospective RAM03 coverage is separately reported. No protected data opened."]};
}
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const provenance={
  "repository": "MoralityLabAI/LoopedTransformers",
  "commit": "68eb6f1c2cca99809e83142f6802c429decb6d3a",
  "files": [
    {
      "path": "experiments/lean_ram02/receipts/metrics.json",
      "blob": "df826772fd5a9f6d335e72591abbe6e0ebe23485"
    },
    {
      "path": "experiments/lean_ram02/receipts/checkpoints.json",
      "blob": "2497a7b75f920612c0468f75706e34fb252f93da"
    },
    {
      "path": "experiments/lean_ram03/receipts/metrics.json",
      "blob": "1d2b4ab65d812c8daa38f516952d4ee6ae8c5c7e"
    },
    {
      "path": "experiments/lean_ram03/receipts/checkpoints.json",
      "blob": "7a893f36d920fa74904fa4deea48e4f522f1fe6b"
    }
  ]
};
const root=process.argv[2];if(!root)throw Error("usage: node audit.js /path/to/LoopedTransformers");
const inputs=provenance.files.map(f=>{const b=fs.readFileSync(path.join(root,f.path));if(crypto.createHash("sha1").update(Buffer.from("blob "+b.length+"\0")).update(b).digest("hex")!==f.blob)throw Error("blob mismatch "+f.path);return b.toString("utf8");});
console.log(JSON.stringify(audit(inputs,provenance),null,2));
