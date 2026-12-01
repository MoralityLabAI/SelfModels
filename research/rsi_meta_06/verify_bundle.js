function verifyBundle(values){
 const ck=(x,m)=>{if(!x)throw Error(m);},sum=a=>a.reduce((s,x)=>s+x,0);
 const [m1,m2,m3,m4,routing,m5,m6]=values;
 ck(values.length===7&&values.every(x=>x.checks==="passed"),"receipt status");
 ck(m1.roots===8&&m1.per_root.length===24&&m1.arm_names.length===6&&m1.one_nomination_one_gate===true,"synthetic roster");
 let candidateEvaluations=0;
 for(const r of m1.per_root){for(const name of m1.arm_names){const a=r.arms[name];ck(a.n===256&&a.verifier_calls===256&&a.verified+a.rejected===a.n&&a.verified<=a.correct&&a.gate_false_accept===0,"synthetic gate accounting");candidateEvaluations+=a.n;}}
 ck(candidateEvaluations===36864,"synthetic total");
 ck(m2.cohorts.FC01.n===59&&m2.cohorts.FC05.n===59,"BPD root roster");
 for(const r of Object.values(m2.rank_calibration.results)){ck(r.per_root.length===59&&new Set(r.per_root.map(x=>x.root)).size===59,"BPD test roots");ck(r.per_root.every(x=>x.y===0||x.y===1),"BPD binary labels");}
 ck(m3.model_cells===9&&m3.unique_examples===768&&m3.prediction_rows===20736&&m3.paired_model_case_units===6912,"depth roster");
 for(const k of ["8_to_12","8_to_16"]){
  const r=m3.overall[k].all;ck(r.n===6912&&sum([r.both_wrong,r.lost,r.gained,r.both_correct])===r.n,"depth transition partition");
  ck(r.base_correct===r.both_correct+r.lost&&r.new_correct===r.both_correct+r.gained,"depth correctness accounting");
  ck(Object.values(m3.overall[k].families).reduce((s,f)=>s+f.n,0)===r.n,"depth family total");
 }
 const a=m3.overall["8_to_12"].all,b=m3.overall["8_to_16"].all;
 ck(m4.meta03_reconciled&&m4.source_commit===m3.source_commit&&m4.prediction_rows===m3.prediction_rows&&m4.prediction_files===27,"gold/trajectory provenance");
 ck(m4.by_depth[8].correct===a.base_correct&&m4.by_depth[8].correct===b.base_correct&&m4.by_depth[12].correct===a.new_correct&&m4.by_depth[16].correct===b.new_correct&&Object.values(m4.by_depth).every(x=>x.rows===6912),"gold/depth totals");
 ck(sum(Object.values(m4.by_depth).map(x=>x.correct))===m4.prediction_correct&&m4.gold_label_mismatches===0&&m4.exact_flag_mismatches===0,"gold correctness");
 ck(m4.gold_labels_verified===896&&Object.values(m4.mutation_rejections).length===3&&Object.values(m4.mutation_rejections).every(x=>x===896),"gold fault injection");
 ck(routing.rows===113&&routing.rows===m4.routing_labels_unverified&&routing.independently_verified_external_source_membership===0&&routing.provenance.commit===m3.source_commit,"routing evidence boundary");
 ck(sum(Object.values(routing.environment_counts))===113&&routing.prompt_hash_matches===113&&routing.label_mapping_matches===113&&routing.encoding_matches===113&&Object.values(routing.mutation_rejections).length===4&&Object.values(routing.mutation_rejections).every(x=>x===113),"routing audit counts");
 ck(m5.provenance.commit===m3.source_commit&&m5.checkpoint_manifest_entries===36&&m5.distinct_declared_hashes===36&&m5.checkpoint_links_verified===12,"checkpoint manifest");
 ck(m5.ram02_certified_instances===65&&m5.ram03_certified_instances===157&&m5.ram03_certificate_hash_pairs_agree===157,"proof receipt totals");
 ck(m6.source_commit===m5.provenance.commit&&m6.source_files===78&&m6.recorded_instances===m5.ram02_certified_instances+m5.ram03_certified_instances&&m6.hash_mismatches===0,"certificate linkage");
 ck(m6.groups.length===2&&sum(m6.groups.map(g=>g.recorded_instances))===222&&sum(m6.groups.map(g=>g.certificate_sources))===78&&m6.groups.every(g=>g.hash_matches===g.certificate_sources),"certificate coverage");
 return {schema:"rsi-meta.bundle-regression.v1",receipt_count:values.length,candidate_evaluations:candidateEvaluations,bpd_roots:118,archived_predictions:m3.prediction_rows,verified_symbolic_labels:m4.gold_labels_verified,routing_internal_rows:routing.rows,checkpoint_manifest_entries:m5.checkpoint_manifest_entries,lean_source_files:m6.source_files,lean_recorded_instances:m6.recorded_instances,checks:"passed"};
}
function mutationTests(values,verifyBundle){
 const mutations=[
  q=>q[0].per_root[0].arms.uniform.gate_false_accept=1,
  q=>q[1].cohorts.FC05.n=58,
  q=>q[2].overall["8_to_12"].all.lost++,
  q=>q[3].by_depth[12].correct++,
  q=>q[4].independently_verified_external_source_membership=113,
  q=>q[5].checkpoint_links_verified=11,
  q=>q[6].hash_mismatches=1
 ];
 let n=0;
 for(const change of mutations){const q=JSON.parse(JSON.stringify(values));change(q);let rejected=false;try{verifyBundle(q)}catch(e){rejected=true;}if(!rejected)throw Error("bad receipt admitted");n++;}
 return n;
}
module.exports={verifyBundle,mutationTests};
if(require.main===module){
 const fs=require("node:fs"),path=require("node:path"),cp=require("node:child_process");
 const root=path.resolve(__dirname,"..");
 const paths=["rsi_meta_01/receipt.json","rsi_meta_02/receipt.json","rsi_meta_03/summary.json","rsi_meta_04/summary.json","rsi_meta_04/routing_receipt.json","rsi_meta_05/receipt.json","rsi_meta_06/summary.json"];
 const load=p=>JSON.parse(fs.readFileSync(path.join(root,p),"utf8"));
 const values=paths.map(load),out=verifyBundle(values),mutations=mutationTests(values,verifyBundle);
 function replay(script,expected){const raw=cp.execFileSync(process.execPath,[path.join(root,script)],{encoding:"utf8",maxBuffer:16*1024*1024,timeout:60000});const value=JSON.parse(raw);if(JSON.stringify(value)!==JSON.stringify(load(expected)))throw Error("replay mismatch: "+script);}
 replay("rsi_meta_01/benchmark.js","rsi_meta_01/receipt.json");
 replay("rsi_meta_03/aggregate.js","rsi_meta_03/summary.json");
 const cert=JSON.parse(cp.execFileSync(process.execPath,[path.join(root,"rsi_meta_06/aggregate.js")],{encoding:"utf8",timeout:60000}));
 if(cert.local_source_replay!==false)throw Error("unexpected external replay");delete cert.local_source_replay;
 if(JSON.stringify(cert)!==JSON.stringify(load("rsi_meta_06/summary.json")))throw Error("certificate summary mismatch");
 console.log(JSON.stringify({...out,mutations_rejected:mutations,committed_local_replays:3},null,2));
}
