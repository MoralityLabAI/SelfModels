// Offline audit of archived LSAD A2 calibration predictions.
function caseDigest(s){let h=0xcbf29ce484222325n;for(let i=0;i<s.length;i++)h=BigInt.asUintN(64,(h^BigInt(s.charCodeAt(i)))*0x100000001b3n);return s.length+":"+h.toString(16).padStart(16,"0");}
function auditGroup(cells,inputs,sources) {
 const ck=(x,m)=>{if(!x)throw Error(m);};
 const depths=[8,12,16],families=["modular_recurrence","pointer_chase","rewrite_normalization"];
 ck(cells.length===3&&inputs.length===3&&sources.length===3,"three cells required");
 ck(cells.map(c=>c.seed).sort((a,b)=>a-b).join(",")==="401,409,419","seed roster");
 ck(new Set(cells.map(c=>c.proposal_id)).size===1,"proposal roster");
 const empty=()=>({n:0,both_wrong:0,lost:0,gained:0,both_correct:0,prediction_changed:0});
 const add=(s,a,b)=>{s.n++;if(a.exact&&b.exact)s.both_correct++;else if(a.exact)s.lost++;else if(b.exact)s.gained++;else s.both_wrong++;s.prediction_changed+=+(a.prediction_token!==b.prediction_token);};
 const finish=s=>({...s,base_correct:s.both_correct+s.lost,new_correct:s.both_correct+s.gained,delta:(s.gained-s.lost)/s.n,retention:s.both_correct+s.lost?s.both_correct/(s.both_correct+s.lost):null});
 const combine=rs=>{const s=empty();for(const r of rs)for(const k of Object.keys(s))s[k]+=r[k];return finish(s);};
 function parse(raw){
  const lines=raw.trim().split(/\r?\n/).map(JSON.parse),map=new Map(),counts={};
  ck(lines.length===768,"prediction count");
  for(const a of lines){
   ck(typeof a.example_id==="string"&&typeof a.fingerprint==="string"&&a.split==="calibration"&&families.includes(a.family),"schema/split");
   ck(a.exact===0||a.exact===1,"exact binary");
   ck(Number.isInteger(a.prediction_token)&&Number.isInteger(a.target_token)&&a.exact===+(a.prediction_token===a.target_token),"exact recomputation");
   ck(!map.has(a.example_id),"duplicate example");map.set(a.example_id,a);counts[a.family]=(counts[a.family]||0)+1;
  }
  ck(families.every(f=>counts[f]===256),"family count");return map;
 }
 function same(a,b){return a.example_id===b.example_id&&a.fingerprint===b.fingerprint&&a.target_token===b.target_token&&a.family===b.family&&a.difficulty===b.difficulty&&a.split===b.split;}
 const rows=[];let reference=null;
 for(let i=0;i<cells.length;i++){
  const c=cells[i],r=JSON.parse(inputs[i][0]);
  ck(c.allow_locked_evaluation===false&&c.token_visit_budget===2097152&&c.scale_rung==="S0","scope");
  ck(c.cell_id===sources[i].cell_id&&c.cell_id===r.cell_id&&c.proposal_id===r.proposal_id&&c.proposal_hash===r.proposal_hash&&c.seed===r.seed,"cell identity");
  ck(r.status==="completed"&&r.integrity_passed===true&&r.stage==="A2"&&r.train_visits===8&&r.token_visit_exposures===c.token_visit_budget,"result admission");
  const maps=depths.map((d,j)=>parse(inputs[i][j+1])),a=maps[0];if(!reference)reference=a;
  for(const [id,x] of a){ck(reference.has(id)&&same(x,reference.get(id)),"cross-cell mismatch");for(const b of maps.slice(1))ck(b.has(id)&&same(x,b.get(id)),"cross-depth mismatch");}
  for(let j=0;j<depths.length;j++){
   const d=depths[j],mm=r.depth_metrics[String(d)],pm=r.prediction_artifacts[String(d)];
   ck(pm.rows===768&&pm.path===sources[i].files[j+1].path,"prediction provenance");
   for(const f of families){const n=[...maps[j].values()].filter(x=>x.family===f&&x.exact).length;ck(n===mm.correct_by_family[f]&&mm.total_by_family[f]===256,"result count mismatch");}
   ck(Math.abs([...maps[j].values()].reduce((s,x)=>s+x.exact,0)/768-mm.macro_exact)<1e-12,"macro exact");
  }
  const comparisons={};
  for(let j=1;j<depths.length;j++){
   const all=empty(),groups=Object.fromEntries(families.map(f=>[f,empty()]));
   for(const [id,x] of a){const y=maps[j].get(id);add(all,x,y);add(groups[x.family],x,y);}
   comparisons["8_to_"+depths[j]]={all:finish(all),families:Object.fromEntries(families.map(f=>[f,finish(groups[f])]))};
  }
  rows.push({cell_id:c.cell_id,proposal:c.proposal_id,role:c.role,seed:c.seed,comparisons});
 }
 const summary=Object.fromEntries(["8_to_12","8_to_16"].map(k=>[k,{all:combine(rows.map(r=>r.comparisons[k].all)),families:Object.fromEntries(families.map(f=>[f,combine(rows.map(r=>r.comparisons[k].families[f]))]))}]));
 return {schema:"rsi-meta-03.lsad-depth-audit.v1",sources,proposal:cells[0].proposal_id,unique_examples:reference.size,model_cells:rows.length,prediction_rows:rows.length*3*reference.size,case_identity:caseDigest(JSON.stringify([...reference.values()].map(a=>[a.example_id,a.fingerprint,a.family,a.target_token,a.difficulty,a.split]).sort((a,b)=>a[0].localeCompare(b[0])))),summary,per_cell:rows,checks:"passed"};
}
module.exports={auditGroup};
if(require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 if(process.argv.length!==4)throw Error("usage: node audit.js /path/to/pinned/LoopedTransformers group-receipt.json");
 const root=process.argv[2],receipt=JSON.parse(fs.readFileSync(process.argv[3],"utf8"));
 function read(e){const b=fs.readFileSync(path.join(root,e.path));const h=crypto.createHash("sha1").update(Buffer.from("blob "+b.length+"\0")).update(b).digest("hex");if(h!==e.blob)throw Error("blob mismatch "+e.path);return b;}
 const manifest=JSON.parse(read(receipt.manifest));
 const cells=manifest.cells.filter(c=>c.proposal_id===receipt.proposal);
 const inputs=receipt.sources.map(c=>{const b=c.files.map(read),r=JSON.parse(b[0]);for(let j=1;j<b.length;j++){const d=[8,12,16][j-1];if(crypto.createHash("sha256").update(b[j]).digest("hex")!==r.prediction_artifacts[d].sha256)throw Error("SHA256 mismatch");}return b.map(x=>x.toString("utf8"));});
 const out=auditGroup(cells,inputs,receipt.sources);
 // Case identity checksum is a cross-proposal comparison aid; input bytes verified above.
 console.log(JSON.stringify(out,null,2));
}
