function auditRouting(raw,manifestText,sha,utf8){
 const ck=(x,m)=>{if(!x)throw Error(m);};
 const canonical=v=>Array.isArray(v)?"["+v.map(canonical).join(",")+"]":v!==null&&typeof v==="object"?"{"+Object.keys(v).sort().map(k=>JSON.stringify(k)+":"+canonical(v[k])).join(",")+"}":JSON.stringify(v);
 const manifest=JSON.parse(manifestText),envs=["alphabet_sort","arc_challenge","arc_easy","gsm8k","intellect_3_logic","intellect_3_math","mbpp","wiki_search"];
 ck(sha(raw)===manifest.files.calibration.sha256&&manifest.files.calibration.sha256==="6baee020635a9bc1a8d5a4029b76bbe81d814e1252f909fd4b50b3d9047fd88c","archive digest");
 ck(manifest.sequence_length===64&&manifest.vocabulary_size===2048,"manifest encoding");
 const rows=raw.trimEnd().split("\n").map(JSON.parse).filter(r=>r.family==="routing");
 ck(rows.length===113&&new Set(rows.map(r=>r.example_id)).size===113,"roster");
 function checkRow(r){
  const m=r.metadata,i=envs.indexOf(m.env_id);ck(i>=0&&r.split==="calibration"&&r.family==="routing","environment/split");
  ck(typeof m.source_text==="string"&&m.source_text.trim().length>0,"source text");
  ck(typeof m.source==="string"&&m.source.split(/[\\/]/).pop()===m.env_id+".jsonl"&&/^[a-f0-9]{64}$/.test(manifest.source_files[m.source]||""),"source reference");
  const h=sha(m.source_text);ck(h===m.source_sha256,"prompt digest");
  const semantic={prompt_sha256:h,env_id:m.env_id},fp=sha(canonical({family:"routing",semantic}));
  ck(sha(canonical(semantic))===m.semantic_hash&&fp===r.fingerprint&&r.example_id==="routing-calibration-"+fp.slice(0,16),"identity");
  ck(r.target_token===960+i,"label mapping");
  const bytes=utf8(m.source_text);ck(r.difficulty===bytes.length,"length");
  const payload=bytes.length<=61?bytes:bytes.slice(0,30).concat(bytes.slice(-31));
  const t=[1,12,...payload.map(x=>x+32)];while(t.length<63)t.push(0);t.push(2);
  ck(JSON.stringify(t)===JSON.stringify(r.tokens),"input encoding");
  return {env:m.env_id,id:r.example_id,length:bytes.length,truncated:bytes.length>61,prompt_hash:h,input_key:JSON.stringify(t)};
 }
 const data=rows.map(checkRow),counts=Object.fromEntries(envs.map(e=>[e,data.filter(r=>r.env===e).length])),mutations={wrong_label:0,changed_prompt:0,wrong_payload:0,wrong_source:0};
 for(const r of rows){
  const m=r.metadata,other=envs[(envs.indexOf(m.env_id)+1)%8];
  const tests=[["wrong_label",{...r,target_token:960+(envs.indexOf(m.env_id)+1)%8}],["changed_prompt",{...r,metadata:{...m,source_text:m.source_text+"!"}}],["wrong_payload",{...r,tokens:r.tokens.map((x,i)=>i===2?(x===32?33:32):x)}],["wrong_source",{...r,metadata:{...m,source:m.source.replace(m.env_id+".jsonl",other+".jsonl")}}]];
  for(const [k,t] of tests){let rejected=false;try{checkRow(t)}catch(e){rejected=true;}ck(rejected,"mutation accepted "+k);mutations[k]++;}
 }
 function duplicates(key){
  const groups=new Map();for(const r of data){const k=r[key];if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r);}
  const repeated=[...groups.values()].filter(g=>g.length>1);
  const conflicts=repeated.filter(g=>new Set(g.map(r=>r.env)).size>1);
  return {unique:groups.size,duplicate_groups:repeated.length,duplicate_rows:repeated.reduce((s,g)=>s+g.length,0),cross_environment_groups:conflicts.length,cross_environment_rows:conflicts.reduce((s,g)=>s+g.length,0),minimum_errors_from_label_conflict:[...groups.values()].reduce((s,g)=>s+g.length-Math.max(...envs.map(e=>g.filter(r=>r.env===e).length)),0)};
 }
 const sorted=data.map(r=>r.length).sort((a,b)=>a-b);
 return {schema:"rsi-meta-04.routing-internal-audit.v1",scope:"archive-internal environment-label and encoding audit; external source files unavailable",rows:data.length,environment_counts:counts,prompt_hash_matches:data.length,label_mapping_matches:data.length,encoding_matches:data.length,manifest_source_references:data.length,independently_verified_external_source_membership:0,utf8_length:{min:sorted[0],median:sorted[Math.floor(sorted.length/2)],max:sorted[sorted.length-1]},truncated_rows:data.filter(r=>r.truncated).length,retained_byte_fraction:data.reduce((s,r)=>s+Math.min(61,r.length),0)/data.reduce((s,r)=>s+r.length,0),full_prompt_duplicates:duplicates("prompt_hash"),encoded_input_duplicates:duplicates("input_key"),mutation_rejections:mutations,checks:"passed"};
}
const fs=require("node:fs"),crypto=require("node:crypto");
const sha=s=>crypto.createHash("sha256").update(s,"utf8").digest("hex");
const utf8=s=>Array.from(Buffer.from(s,"utf8"));
if(process.argv.length!==4)throw Error("usage: node routing_audit.js calibration.jsonl manifest.json");
console.log(JSON.stringify(auditRouting(fs.readFileSync(process.argv[2],"utf8"),fs.readFileSync(process.argv[3],"utf8"),sha,utf8),null,2));
