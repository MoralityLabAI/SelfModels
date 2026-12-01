function aggregate(roster,batches){
 const ck=(x,m)=>{if(!x)throw Error(m);};
 ck(roster.groups.length===2&&batches.length===7,"roster");
 const groups=[];
 for(const g of roster.groups){
  const expected=g.campaign==="lean_ram02"?{hashes:12,instances:65}:{hashes:66,instances:157};
  ck(g.hashes.length===expected.hashes&&g.instances===expected.instances&&g.replay_hashes_match,"index counts");
  const bs=batches.filter(b=>b.campaign===g.campaign).sort((a,b)=>a.start-b.start);
  let end=0;const rows=[];
  for(const b of bs){
   ck(b.source_commit===roster.commit&&b.start===end&&b.end-b.start===b.rows.length&&b.all_match,"batch coverage");
   rows.push(...b.rows);end=b.end;
  }
  ck(end===expected.hashes,"source coverage");
  rows.forEach((r,i)=>ck(r.expected_sha256===g.hashes[i]&&r.actual_sha256===g.hashes[i]&&r.matches===true&&r.path===`experiments/${g.campaign}/certificates/${g.hashes[i]}.lean`&&/^[0-9a-f]{40}$/.test(r.blob),"source hash mismatch"));
  groups.push({campaign:g.campaign,index_blob:g.index_blob,certificate_sources:rows.length,recorded_instances:g.instances,hash_matches:rows.length});
 }
 ck(new Set(roster.groups.map(g=>g.campaign)).size===2,"duplicate campaign");
 return {schema:"rsi-meta-06.source-integrity.v1",source_commit:roster.commit,groups,source_files:groups.reduce((n,g)=>n+g.certificate_sources,0),recorded_instances:groups.reduce((n,g)=>n+g.recorded_instances,0),hash_mismatches:0,checks:"passed",scope:"Recomputed SHA256 of UTF-8 certificate source text from pinned GitHub blobs. No fresh Lean execution."};
}
module.exports={aggregate};
if(require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const load=n=>JSON.parse(fs.readFileSync(path.join(__dirname,n),"utf8"));
 const roster=load("roster.json"),batches=["ram02-000.json","ram03-000.json","ram03-012.json","ram03-024.json","ram03-036.json","ram03-048.json","ram03-060.json"].map(load);
 const out=aggregate(roster,batches);
 if(JSON.stringify(out)!==JSON.stringify(load("summary.json")))throw Error("summary mismatch");
 if(process.argv[2]){
  const root=process.argv[2];
  const sha=b=>crypto.createHash("sha256").update(b).digest("hex");
  const blob=b=>crypto.createHash("sha1").update(Buffer.from("blob "+b.length+"\0")).update(b).digest("hex");
  for(const g of roster.groups){const b=fs.readFileSync(path.join(root,"experiments",g.campaign,"certificates","index.json"));if(blob(b)!==g.index_blob)throw Error("index blob mismatch");const j=JSON.parse(b);if(j.length!==g.instances||JSON.stringify([...new Set(j.map(r=>r.source_sha256))].sort())!==JSON.stringify(g.hashes)||j.some(r=>r.source_sha256!==(r.replay_sha256??r.independent_replay_sha256)))throw Error("index roster mismatch");}
  for(const batch of batches)for(const row of batch.rows){const b=fs.readFileSync(path.join(root,row.path));if(sha(b)!==row.expected_sha256||blob(b)!==row.blob)throw Error("source mismatch "+row.path);}
 }
 console.log(JSON.stringify({...out,local_source_replay:!!process.argv[2]},null,2));
}
