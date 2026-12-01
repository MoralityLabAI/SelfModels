function requireCheck(ok,code){if(!ok)throw new Error(code);}

function routingMembership(spec,prompts,archived,sha,utf8){
  requireCheck(prompts.length<=80,"source_prefix_limit");
  const byHash=new Map();
  for(const p of prompts)byHash.set(sha(p),p);
  const hashes=[...byHash.keys()].sort();
  requireCheck(hashes.length>=3,"insufficient_unique_prompts");
  const trainEnd=Math.max(1,Math.floor(hashes.length*0.6));
  const calEnd=Math.min(hashes.length-1,Math.max(trainEnd+1,Math.floor(hashes.length*0.8)));
  const calibration=hashes.slice(trainEnd,calEnd);
  requireCheck(archived.length===calibration.length,"calibration_count");
  const expected=new Set(calibration);
  for(const r of archived){
    const m=r.metadata,h=m.source_sha256;
    requireCheck(expected.delete(h),"calibration_membership");
    requireCheck(r.family==="routing"&&r.split==="calibration"&&m.env_id===spec.env&&m.source===spec.original_path,"source_identity");
    const prompt=byHash.get(h);
    requireCheck(prompt===m.source_text,"source_prompt");
    const semantic={env_id:spec.env,prompt_sha256:h};
    const semanticHash=sha(JSON.stringify(semantic)),fp=sha(JSON.stringify({family:"routing",semantic}));
    requireCheck(m.semantic_hash===semanticHash&&r.fingerprint===fp&&r.example_id==="routing-calibration-"+fp.slice(0,16),"semantic_identity");
    const bytes=utf8(prompt);
    requireCheck(r.difficulty===bytes.length&&r.target_token===960+spec.index,"encoding_label");
    const payload=bytes.length<=61?bytes:bytes.slice(0,30).concat(bytes.slice(-31));
    const tokens=[1,12,...payload.map(x=>x+32)];
    while(tokens.length<63)tokens.push(0);
    tokens.push(2);
    requireCheck(JSON.stringify(tokens)===JSON.stringify(r.tokens),"encoding_tokens");
  }
  requireCheck(expected.size===0,"missing_calibration_rows");
  return {source_prefix_valid_prompts:prompts.length,unique_source_prompts:hashes.length,calibration_rows:archived.length,verified_rows:archived.length};
}

function checkpointStatus(spec,digest,bytes){
  if(digest!==spec.sha256)return "hash_mismatch";
  if(spec.bytes!==null&&bytes!==spec.bytes)return "size_mismatch";
  return "verified";
}

function selfTest(sha,utf8){
  const spec={env:"alphabet_sort",index:0,original_path:"fixture/alphabet_sort.jsonl"};
  const prompts=Array.from({length:80},(_,i)=>"fixture-"+(i%67)+"-".repeat(70));
  const byHash=new Map(prompts.map(p=>[sha(p),p])), sorted=[...byHash.keys()].sort();
  const archived=sorted.slice(Math.max(1,Math.floor(sorted.length*0.6)),Math.min(sorted.length-1,Math.max(Math.max(1,Math.floor(sorted.length*0.6))+1,Math.floor(sorted.length*0.8)))).map(h=>{
    const source_text=byHash.get(h),semantic={env_id:spec.env,prompt_sha256:h},fingerprint=sha(JSON.stringify({family:"routing",semantic}));
    const bytes=utf8(source_text),tokens=[1,12,...bytes.slice(0,30).concat(bytes.slice(-31)).map(x=>x+32),2];
    return {family:"routing",split:"calibration",example_id:"routing-calibration-"+fingerprint.slice(0,16),fingerprint,target_token:960,difficulty:bytes.length,tokens,metadata:{source_sha256:h,source_text,source:spec.original_path,env_id:spec.env,semantic_hash:sha(JSON.stringify(semantic))}};
  });
  const pass=routingMembership(spec,prompts,archived,sha,utf8);
  const muts=[
    r=>r.pop(),
    r=>r[0].metadata.source_sha256="0".repeat(64),
    r=>r[0].metadata.source="elsewhere",
    r=>r[0].metadata.source_text+="!",
    r=>r[0].target_token++,
    r=>r[0].tokens[2]++,
    r=>r[0].fingerprint="0".repeat(64),
    r=>r.push(r[0])
  ];
  let rejected=0;
  for(const m of muts){const x=JSON.parse(JSON.stringify(archived));m(x);let bad=false;try{routingMembership(spec,prompts,x,sha,utf8);}catch(e){bad=true;}requireCheck(bad,"mutation_accepted");rejected++;}
  requireCheck(checkpointStatus({sha256:"a",bytes:7},"a",7)==="verified","checkpoint_positive");
  requireCheck(checkpointStatus({sha256:"a",bytes:null},"a",7)==="verified","checkpoint_no_size");
  requireCheck(checkpointStatus({sha256:"a",bytes:7},"b",7)==="hash_mismatch","checkpoint_hash_negative");
  requireCheck(checkpointStatus({sha256:"a",bytes:7},"a",8)==="size_mismatch","checkpoint_size_negative");
  return {checks:"passed",synthetic_source_unique:pass.unique_source_prompts,synthetic_calibration_rows:pass.verified_rows,routing_mutations_rejected:rejected,checkpoint_status_tests:4};
}

// No model loading, network access, uploads, training, or evaluation-split reads.
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),readline=require("node:readline");
const sha=s=>crypto.createHash("sha256").update(s).digest("hex");
const utf8=s=>Array.from(Buffer.from(s,"utf8"));
const lock=JSON.parse(fs.readFileSync(path.join(__dirname,"input_lock.json"),"utf8"));
function pinnedRead(root,e){
  const raw=fs.readFileSync(path.join(root,e.path));
  const blob=crypto.createHash("sha1").update(Buffer.from("blob "+raw.length+"\0")).update(raw).digest("hex");
  requireCheck(blob===e.blob,"pinned_blob_mismatch");
  if(e.sha256)requireCheck(sha(raw)===e.sha256,"pinned_sha256_mismatch");
  return raw.toString("utf8");
}
const basename=s=>s.split(/[\\/]/).pop();
function validateLock(manifest,c2,c3){
  requireCheck(lock.routing.length===8&&Object.keys(manifest.source_files).length===8&&lock.checkpoints.length===36,"lock_roster");
  requireCheck(manifest.files.calibration.sha256===lock.calibration.sha256&&manifest.counts.routing.calibration===113,"calibration_manifest");
  const envs=["alphabet_sort","arc_challenge","arc_easy","gsm8k","intellect_3_logic","intellect_3_math","mbpp","wiki_search"];
  for(let i=0;i<envs.length;i++){
    const e=lock.routing[i];requireCheck(e.env===envs[i]&&e.index===i&&e.file===e.env+".jsonl"&&basename(e.original_path)===e.file&&manifest.source_files[e.original_path]===e.sha256,"routing_lock_mismatch");
  }
  requireCheck(Object.keys(c2).length===9&&Object.keys(c3).length===9,"checkpoint_manifests");
  const seen=new Set();
  for(const e of lock.checkpoints){
    requireCheck(["ram02","ram03"].includes(e.campaign)&&["best","last"].includes(e.kind)&&/^(loop32|loop64|flat64)_s(17|29|43)$/.test(e.id)&&e.file===e.id+"/"+e.kind+".pt","checkpoint_path");
    const key=e.campaign+"/"+e.file;requireCheck(!seen.has(key),"duplicate_checkpoint");seen.add(key);
    if(e.campaign==="ram02"){const x=c2[e.id][e.kind+".pt"];requireCheck(x.path===e.original_path&&x.sha256===e.sha256&&x.bytes===e.bytes,"checkpoint_lock_mismatch");}
    else{const x=c3[e.id];requireCheck(x[e.kind]===e.original_path&&x[e.kind+"_sha256"]===e.sha256&&e.bytes===null,"checkpoint_lock_mismatch");}
  }
}
async function hashFile(file){
  const h=crypto.createHash("sha256");let bytes=0;
  for await(const chunk of fs.createReadStream(file)){h.update(chunk);bytes+=chunk.length;}
  return {digest:h.digest("hex"),bytes};
}
const isPythonBlank=s=>/^[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*$/u.test(s);
async function readRoutingSource(file){
  const h=crypto.createHash("sha256"),prompts=[];let invalid=false;
  const stream=fs.createReadStream(file);
  stream.on("data",chunk=>h.update(chunk));
  const lines=readline.createInterface({input:stream,crlfDelay:Infinity});
  for await(const line of lines){
    if(prompts.length>=80||invalid)continue;
    try{
      const row=JSON.parse(line);
      const prompt=row.state_prompt;
      if(typeof prompt==="string"&&!isPythonBlank(prompt))prompts.push(prompt);
    }catch(e){invalid=true;}
  }
  return {digest:h.digest("hex"),prompts,invalid};
}
function fileError(e){return e&&e.code==="ENOENT"?"missing":"unreadable";}
function options(argv){
  const out={};
  for(let i=0;i<argv.length;i+=2){
    const key=argv[i],value=argv[i+1];
    requireCheck(["--looped","--routing-root","--ram02-root","--ram03-root","--out"].includes(key)&&value&&!value.startsWith("--")&&!out[key],"invalid_arguments");
    out[key]=value;
  }
  requireCheck(out["--looped"],"looped_checkout_required");
  requireCheck(out["--routing-root"]||out["--ram02-root"]||out["--ram03-root"],"external_root_required");
  return out;
}

async function ioSelfTest(){
  const os=require("node:os"),tmp=fs.mkdtempSync(path.join(os.tmpdir(),"rsi-meta08-"));
  try{
    const file=path.join(tmp,"route.jsonl");
    const data=[
      JSON.stringify({state_prompt:"\u0085\u2000"}),
      JSON.stringify({state_prompt:123}),
      ...Array.from({length:80},(_,i)=>JSON.stringify({state_prompt:"\u03bb-"+i})),
      "not-json-after-prefix"
    ].join("\r\n")+"\r\n";
    fs.writeFileSync(file,data);
    const s=await readRoutingSource(file),f=await hashFile(file);
    requireCheck(!s.invalid&&s.prompts.length===80&&s.prompts[0]==="\u03bb-0"&&s.prompts[79]==="\u03bb-79","source_stream_prefix");
    requireCheck(s.digest===sha(data)&&f.digest===s.digest&&f.bytes===Buffer.byteLength(data),"stream_digest");
    fs.writeFileSync(file,"invalid-before-prefix\n");
    requireCheck((await readRoutingSource(file)).invalid,"invalid_source_negative");
    let missing=false;
    try{await readRoutingSource(path.join(tmp,"absent.jsonl"));}catch(e){missing=fileError(e)==="missing";}
    requireCheck(missing,"missing_source_negative");
    const binary=Buffer.from([0,255,1,128,42]);
    fs.writeFileSync(file,binary);
    const b=await hashFile(file);
    requireCheck(checkpointStatus({sha256:sha(binary),bytes:binary.length},b.digest,b.bytes)==="verified","checkpoint_stream");
    fs.writeFileSync(file,Buffer.from([1,255,1,128,42]));
    const altered=await hashFile(file);
    requireCheck(checkpointStatus({sha256:sha(binary),bytes:binary.length},altered.digest,altered.bytes)==="hash_mismatch","checkpoint_stream_mutation");
    return {io_tests:6,checks:"passed"};
  }finally{fs.rmSync(tmp,{recursive:true,force:true});}
}

async function main(){
  if(process.argv.length===3&&process.argv[2]==="--self-test"){
    console.log(JSON.stringify({...selfTest(sha,utf8),...await ioSelfTest()},null,2));return;
  }
  const opt=options(process.argv.slice(2)),root=opt["--looped"];
  const manifest=JSON.parse(pinnedRead(root,lock.manifest));
  const archived=pinnedRead(root,lock.calibration).trimEnd().split(/\r?\n/).map(JSON.parse).filter(r=>r.family==="routing");
  const [c2,c3]=lock.checkpoint_manifests.map(e=>JSON.parse(pinnedRead(root,e)));
  validateLock(manifest,c2,c3);
  requireCheck(archived.length===113&&new Set(archived.map(r=>r.example_id)).size===113,"archived_routing_roster");
  const routing=[];
  for(const spec of lock.routing){
    const subset=archived.filter(r=>r.metadata.env_id===spec.env);
    const row={env:spec.env,archived_calibration_rows:subset.length,status:"not_requested",verified_rows:0};
    if(opt["--routing-root"]){
      let observed;
      try{observed=await readRoutingSource(path.join(opt["--routing-root"],spec.file));}
      catch(e){row.status=fileError(e);}
      if(observed){
        if(observed.digest!==spec.sha256)row.status="hash_mismatch";
        else if(observed.invalid)row.status="invalid_source";
        else{try{Object.assign(row,routingMembership(spec,observed.prompts,subset,sha,utf8));row.status="verified";}
          catch(e){row.status="membership_mismatch";row.reason=e.message;}}
      }
    }
    routing.push(row);
  }
  const checkpoints=[];
  for(const spec of lock.checkpoints){
    const row={campaign:spec.campaign,id:spec.id,kind:spec.kind,status:"not_requested"};
    const localRoot=opt["--"+spec.campaign+"-root"];
    if(localRoot){
      try{const f=await hashFile(path.join(localRoot,spec.file));row.status=checkpointStatus(spec,f.digest,f.bytes);}
      catch(e){row.status=fileError(e);}
    }
    checkpoints.push(row);
  }
  const routingRows=routing.reduce((s,r)=>s+r.verified_rows,0),checkpointCount=checkpoints.filter(r=>r.status==="verified").length;
  const all=[...routing,...checkpoints],failed=all.filter(r=>!["verified","not_requested","missing"].includes(r.status)).length;
  const complete=routingRows===113&&checkpointCount===36;
  const receipt={schema:"rsi-meta-08.local-input-audit.v1",source_commit:lock.commit,
    routing_sources_verified:routing.filter(r=>r.status==="verified").length,routing_rows_verified:routingRows,
    checkpoint_files_verified:checkpointCount,expected_routing_sources:8,expected_routing_rows:113,expected_checkpoint_files:36,
    verdict:complete?"complete":failed?"mismatch_or_unreadable":"incomplete",
    routing,checkpoints,scope:"Original external file SHA256, reconstructed calibration membership and checkpoint byte identity only; no checkpoint deserialization, model inference, evaluation-split reads or network calls."};
  const output=JSON.stringify(receipt,null,2)+"\n";
  if(opt["--out"])fs.writeFileSync(opt["--out"],output,{flag:"wx",mode:0o600});else process.stdout.write(output);
  process.exitCode=complete?0:failed?1:2;
}
main().catch(e=>{console.error("audit failed: "+(typeof e.message==="string"&&/^[a-z_]+$/.test(e.message)?e.message:"input_or_output_error"));process.exitCode=1;});
