// Independent, read-only LSAD calibration label audit. No model calls.
const provenance={repository:"MoralityLabAI/LoopedTransformers",commit:"68eb6f1c2cca99809e83142f6802c429decb6d3a",path:"experiments/loop_schedule_architecture_discovery_v1/datasets/calibration.jsonl",blob:"68f3875af078ad9913643a215cf2ea64c7b7d98a",sha256:"6baee020635a9bc1a8d5a4029b76bbe81d814e1252f909fd4b50b3d9047fd88c",task_spec_blob:"3eeab2646ec64b93664cf7c497aadae6c520bce7"};
const assert=(x,m)=>{if(!x)throw Error(m);};
function sha256Ascii(s){
 const K=[0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];
 const H=[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
 const b=new Uint8Array(Math.ceil((s.length+9)/64)*64);
 for(let i=0;i<s.length;i++){const x=s.charCodeAt(i);assert(x<128,"non-ASCII source");b[i]=x;}
 b[s.length]=128;const bitlen=s.length*8, dv=new DataView(b.buffer);dv.setUint32(b.length-8,Math.floor(bitlen/4294967296));dv.setUint32(b.length-4,bitlen>>>0);
 const rr=(x,n)=>(x>>>n)|(x<<(32-n)), W=new Uint32Array(64);
 for(let p=0;p<b.length;p+=64){
  for(let j=0;j<16;j++)W[j]=dv.getUint32(p+j*4);
  for(let j=16;j<64;j++){let x=W[j-15],y=W[j-2];W[j]=(W[j-16]+(rr(x,7)^rr(x,18)^(x>>>3))+W[j-7]+(rr(y,17)^rr(y,19)^(y>>>10)))>>>0;}
  let [a,c,d,e,f,g,h,i]=H;
  for(let j=0;j<64;j++){let t1=(i+(rr(f,6)^rr(f,11)^rr(f,25))+((f&g)^(~f&h))+K[j]+W[j])>>>0,t2=((rr(a,2)^rr(a,13)^rr(a,22))+((a&c)^(a&d)^(c&d)))>>>0;i=h;h=g;g=f;f=(e+t1)>>>0;e=d;d=c;c=a;a=(t1+t2)>>>0;}
  [a,c,d,e,f,g,h,i].forEach((x,j)=>H[j]=(H[j]+x)>>>0);
 }
 return H.map(x=>x.toString(16).padStart(8,"0")).join("");
}
function canonical(v){if(Array.isArray(v))return "["+v.map(canonical).join(",")+"]";if(v!==null&&typeof v==="object")return "{"+Object.keys(v).sort().map(k=>JSON.stringify(k)+":"+canonical(v[k])).join(",")+"}";return JSON.stringify(v);}
const digest=v=>sha256Ascii(canonical(v));
const spec={pointer_chase:[8,800,8],modular_recurrence:[9,832,17],rewrite_normalization:[10,896,6],sudoku:[11,928,4]};
function permutations(a){if(!a.length)return [[]];return a.flatMap((v,i)=>permutations(a.filter((_,j)=>j!==i)).map(r=>[v,...r]));}
const perms=permutations([1,2,3,4]);
const boards=[];
for(const a of perms)for(const b of perms)for(const c of perms)for(const d of perms){
 const g=[a,b,c,d];if([0,1,2,3].some(j=>new Set(g.map(r=>r[j])).size!==4))continue;
 if([0,2].some(i=>[0,2].some(j=>new Set([g[i][j],g[i][j+1],g[i+1][j],g[i+1][j+1]]).size!==4)))continue;
 boards.push(g.flat());
}
assert(boards.length===288,"4x4 grid count");
function verify(row){
 const [tag,base,size]=spec[row.family]||[];assert(tag!==undefined,"scope");
 const t=row.tokens;assert(row.split==="calibration"&&Array.isArray(t)&&t.length===64&&t.every(x=>Number.isInteger(x)&&x>=0&&x<2048)&&t[0]===1&&t[1]===tag&&t[63]===2,"framing");
 const end=t.indexOf(0,2);assert(end>=2&&t.slice(end,63).every(x=>x===0),"padding");
 const p=t.slice(2,end),m=row.metadata;assert(m&&typeof m==="object","metadata");
 const val=(x,b,lo,hi)=>{const n=x-b;assert(Number.isInteger(n)&&n>=lo&&n<=hi,"token range");return n;};
 const depth=x=>val(x,340,5,6);
 let semantic,target,difficulty;
 if(row.family==="pointer_chase"){
  assert(p.length===21&&p[0]===16&&p[17]===17&&p[19]===18,"pointer format");
  const mapping=new Array(8);for(let i=0;i<8;i++){const a=val(p[1+2*i],300,0,7),b=val(p[2+2*i],300,0,7);assert(mapping[a]===undefined,"duplicate source");mapping[a]=b;}
  assert(new Set(mapping).size===8,"nonpermutation");
  const start=val(p[18],300,0,7),hops=depth(p[20]),cycle=[start];let v=mapping[start];while(v!==start){assert(cycle.length<8,"cycle");cycle.push(v);v=mapping[v];}
  target=base+cycle[hops%cycle.length];semantic={mapping,start,hops};difficulty=hops;assert(m.hops===hops,"hops metadata");
 }else if(row.family==="modular_recurrence"){
  assert(p[0]===19&&p[2]===20&&p[3]===357&&(p.length-4)%3===0,"modular format");
  const start=val(p[1],340,0,16),steps=(p.length-4)/3;assert(steps===5||steps===6,"steps");
  let A=1,B=0;const operations=[];
  for(let i=4;i<p.length;i+=3){assert(p[i]===21,"operation marker");const a=val(p[i+1],340,1,16),b=val(p[i+2],340,0,16);operations.push([a,b]);A=a*A%17;B=(a*B+b)%17;}
  target=base+(A*start+B)%17;semantic={modulus:17,start,operations};difficulty=steps;assert(m.steps===steps,"steps metadata");
 }else if(row.family==="rewrite_normalization"){
  assert(p.length===29&&p[0]===22&&p[16]===24&&p[25]===25&&p[27]===26,"rewrite format");
  const sym=x=>val(x,400,0,5),rules=[];
  for(let i=1;i<16;i+=5){assert(p[i+2]===23,"rule marker");rules.push([[sym(p[i]),sym(p[i+1])],[sym(p[i+3]),sym(p[i+4])]]);}
  const state=p.slice(17,25).map(sym),steps=depth(p[26]),query=val(p[28],340,0,7);
  const original=state.slice();let applied=0;
  for(let i=0;i<steps;i++){
   const matches=[];for(let pos=0;pos<7;pos++)for(let r=0;r<3;r++)if(state[pos]===rules[r][0][0]&&state[pos+1]===rules[r][0][1])matches.push({pos,r});
   if(!matches.length)continue;matches.sort((a,b)=>a.pos-b.pos||a.r-b.r);const {pos,r}=matches[0];[state[pos],state[pos+1]]=rules[r][1];applied++;
  }
  target=base+state[query];semantic={rules,state:original,steps,query};difficulty=steps;
  assert(m.steps===steps&&m.query===query&&m.applied_rewrites===applied,"rewrite metadata");
 }else{
  assert(p.length===19&&p[0]===27&&p[17]===28,"sudoku format");
  const grid=p.slice(1,17).map(x=>val(x,440,0,4)),query=val(p[18],340,0,15);
  assert(grid[query]===0,"query not blank");const clues=grid.filter(Boolean).length;assert(clues>=7&&clues<=9,"clues");
  const solutions=boards.filter(b=>grid.every((x,i)=>x===0||x===b[i]));assert(solutions.length===1,"nonunique sudoku");
  const matrix=x=>Array.from({length:4},(_,i)=>x.slice(i*4,i*4+4)),solution=matrix(solutions[0]),puzzle=matrix(grid);
  target=base+solutions[0][query];semantic={puzzle,query};difficulty=16-clues;
  assert(m.query===query&&m.clues===clues&&canonical(m.solution)===canonical(solution)&&m.puzzle_id===digest({puzzle,solution}).slice(0,16),"sudoku metadata");
 }
 assert(row.difficulty===difficulty,"difficulty");assert(row.target_token===target,"wrong label");
 const fingerprint=digest({family:row.family,semantic});assert(m.semantic_hash===digest(semantic)&&row.fingerprint===fingerprint&&row.example_id===row.family+"-calibration-"+fingerprint.slice(0,16),"semantic identity");
 return {example_id:row.example_id,fingerprint,family:row.family,target_token:target,difficulty,split:row.split};
}
function readGold(raw){
 assert(sha256Ascii("")==="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","sha empty");
 assert(sha256Ascii("abc")==="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","sha abc");
 assert(sha256Ascii(raw)===provenance.sha256,"calibration source SHA256");
 const rows=raw.trimEnd().split("\n").map(JSON.parse);assert(rows.length===1009&&new Set(rows.map(x=>x.example_id)).size===1009,"archive roster");
 const counts={},gold=new Map(),symbolic=[];
 for(const row of rows){assert(row.split==="calibration","split");counts[row.family]=(counts[row.family]||0)+1;if(row.family==="routing")continue;const q=verify(row);assert(!gold.has(q.example_id),"duplicate");gold.set(q.example_id,q);symbolic.push(row);}
 assert(canonical(counts)===canonical({pointer_chase:256,modular_recurrence:256,rewrite_normalization:256,sudoku:128,routing:113}),"family counts");
 return {counts,gold,symbolic};
}
function audit(raw){
 const {counts,gold,symbolic}=readGold(raw), mutations={wrong_label:0,bad_framing:0,stale_semantic_hash:0};
 for(const row of symbolic){
  const [tag,base,size]=spec[row.family];const offset=row.family==="sudoku"?1:0;
  const wrong=base+offset+((row.target_token-base-offset+1)%size);
  const tests=[["wrong_label",{...row,target_token:wrong}],["bad_framing",{...row,tokens:[...row.tokens.slice(0,63),3]}],["stale_semantic_hash",{...row,metadata:{...row.metadata,semantic_hash:"0".repeat(64)}}]];
  for(const [name,test] of tests){let rejected=false;try{verify(test);}catch(e){rejected=true;}assert(rejected,"mutation accepted "+name);mutations[name]++;}
 }
 const lsad=[...gold.values()].filter(x=>x.family!=="sudoku").sort((a,b)=>a.example_id.localeCompare(b.example_id)).map(a=>[a.example_id,a.fingerprint,a.family,a.target_token,a.difficulty,a.split]);
 const s=JSON.stringify(lsad);let h=0xcbf29ce484222325n;for(let i=0;i<s.length;i++)h=BigInt.asUintN(64,(h^BigInt(s.charCodeAt(i)))*0x100000001b3n);
 return {schema:"rsi-meta-04.gold-audit.v1",provenance,counts,verified_labels:gold.size,excluded_routing:counts.routing,sudoku_solution_space:boards.length,lsad_identity_checksum:s.length+":"+h.toString(16).padStart(16,"0"),lsad_identity_sha256:sha256Ascii(s),mutation_rejections:mutations,checks:"passed"};
}
function verifyPredictionFile(raw,gold){
 const rows=raw.trimEnd().split("\n").map(JSON.parse);assert(rows.length===768,"prediction roster");
 const seen=new Set();let correct=0;
 for(const r of rows){const g=gold.get(r.example_id);assert(g&&g.family!=="sudoku"&&!seen.has(r.example_id),"unknown/duplicate prediction");seen.add(r.example_id);
 assert(r.fingerprint===g.fingerprint&&r.family===g.family&&r.target_token===g.target_token&&r.difficulty===g.difficulty&&r.split===g.split,"prediction gold mismatch");
 assert(Number.isInteger(r.prediction_token)&&r.prediction_token>=0&&r.prediction_token<2048,"prediction vocabulary");const exact=+(r.prediction_token===g.target_token);assert(r.exact===exact,"prediction exact flag");correct+=exact;}
 return {rows:rows.length,correct,incorrect:rows.length-correct,sha256:sha256Ascii(raw)};
}
module.exports={provenance,sha256Ascii,readGold,audit,verifyPredictionFile};
if(require.main===module){
 const fs=require("node:fs");const raw=fs.readFileSync(process.argv[2],"utf8");console.log(JSON.stringify(audit(raw),null,2));
}
