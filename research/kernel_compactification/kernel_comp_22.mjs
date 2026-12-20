// KC22: shared full-rank probe design and explicit GF(2) isolation receipts.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp22(){
 const widths=[6,8,10,12,16],pairs=[
 {name:"double-complement",l:[],r:["invert","invert"],equal:true},
 {name:"rotation-square",l:["rotL2"],r:["rotL1","rotL1"],equal:true},
 {name:"union-shift-commute",l:["orL1","orL2"],r:["orL2","orL1"],equal:true},
 {name:"union-intersection",l:["orL2","andR1"],r:["orL2","andR1","invert","invert"],equal:true},
 {name:"three-composition",l:["orL1","xorR2","andL1"],r:["orL1","xorR2","andL1","invert","invert"],equal:true},
 {name:"union-vs-xor",l:["orL1"],r:["xorL1"],equal:false},
 {name:"intersection-direction",l:["andL1"],r:["andR1"],equal:false}
 ];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function domain(w){
  const N=2**w,M=N-1,pc=new Uint8Array(N);for(let i=1;i<N;i++)pc[i]=pc[i>>>1]+(i&1);
  const z={deps:0,degree:0},v=i=>({deps:1<<i,degree:1});
  const bin=(a,b,kind)=>{const deps=a.deps|b.deps;return {deps,degree:Math.min(pc[deps],kind==="xor"?Math.max(a.degree,b.degree):a.degree+b.degree)}};
  function metadata(p){let f=Array.from({length:w},(_,j)=>v(j));for(const name of p){const get=j=>j<0||j>=w?z:f[j];f=Array.from({length:w},(_,j)=>{const a=get(j);switch(name){case "orL1":return bin(a,get(j-1),"or");case "orL2":return bin(a,get(j-2),"or");case "orR1":return bin(a,get(j+1),"or");case "xorL1":return bin(a,get(j-1),"xor");case "xorR2":return bin(a,get(j+2),"xor");case "andL1":return bin(a,get(j-1),"and");case "andR1":return bin(a,get(j+1),"and");case "rotL1":return get((j-1+w)%w);case "rotL2":return get((j-2+w)%w);case "invert":return a;default:throw Error(name)}})}return f}
  function evalProg(p,x){for(const name of p){switch(name){case "orL1":x=x|(x<<1);break;case "orL2":x=x|(x<<2);break;case "orR1":x=x|(x>>>1);break;case "xorL1":x=x^(x<<1);break;case "xorR2":x=x^(x>>>2);break;case "andL1":x=x&(x<<1);break;case "andR1":x=x&(x>>>1);break;case "rotL1":x=(x<<1)|(x>>>(w-1));break;case "rotL2":x=(x<<2)|(x>>>(w-2));break;case "invert":x=x^M;break;default:throw Error(name)}x&=M}return x}
  function dict(m){const out=[];for(let s=m.deps;;s=(s-1)&m.deps){if(pc[s]<=m.degree)out.push(s);if(s===0)break}return out.sort((a,b)=>a-b)}
  function transform(p){const a=Uint16Array.from({length:N},(_,x)=>evalProg(p,x));for(let i=1;i<N;i*=2)for(let x=0;x<N;x++)if(x&i)a[x]^=a[x^i];return a}
  function row(d,x){let r=0n;for(let k=0;k<d.length;k++)if((d[k]&x)===d[k])r|=1n<<BigInt(k);return r}
  function reduce(v,b){for(let k=b.length-1;k>=0;k--)if(((v>>BigInt(k))&1n)&&b[k])v^=b[k];return v}
  function insert(v,b){v=reduce(v,b);if(!v)return false;const k=v.toString(2).length-1;b[k]=v;return true}
  function rankOK(rows,ds,chosen){return ds.every((d,j)=>{const b=Array(d.length).fill(0n);let rank=0;for(const i of chosen)rank+=+insert(rows[i][j],b);return rank===d.length})}
  function design(ds,local,seed){
   const random=rng(seed),pool=Array.from(new Set([0,M,...local,...Array.from({length:128},()=>Math.floor(random()*N))]));
   const rows=pool.map(x=>ds.map(d=>row(d,x)));
   let best=null,scored=0;
   for(let attempt=0;attempt<3;attempt++){
    const b=ds.map(d=>Array(d.length).fill(0n)),need=sum(ds.map(d=>d.length)),chosen=[],used=new Set();let rank=0;
    while(rank<need){let idx=-1,bestGain=0;const start=Math.floor(random()*pool.length);
     for(let s=0;s<pool.length;s++){const i=(start+s)%pool.length;if(used.has(i))continue;let gain=0;for(let j=0;j<ds.length;j++)gain+=+(reduce(rows[i][j],b[j])!==0n);scored++;if(gain>bestGain){idx=i;bestGain=gain;if(gain===ds.length)break}}
     check(idx>=0,"rank greedy stalled");used.add(idx);chosen.push(idx);
     for(let j=0;j<ds.length;j++)rank+=+insert(rows[idx][j],b[j]);
    }
    for(let k=chosen.length-1;k>=0;k--){const rest=chosen.filter((_,i)=>i!==k);if(rankOK(rows,ds,rest))chosen.splice(k,1)}
    check(rankOK(rows,ds,chosen),"rank check");if(best===null||chosen.length<best.length)best=chosen;
    if(best.length===Math.max(...ds.map(d=>d.length)))break;
   }
   const probes=best.map(i=>pool[i]).sort((a,b)=>a-b);
   const specs=ds.map(d=>{
    const b=Array(d.length).fill(null);
    for(let i=0;i<probes.length;i++){let r=row(d,probes[i]),c=1n<<BigInt(i);
     for(let k=d.length-1;k>=0;k--)if((r>>BigInt(k))&1n){if(b[k]){r^=b[k].r;c^=b[k].c}else{b[k]={r,c};break}}}
    const witnesses=d.map((m,k)=>{let r=1n<<BigInt(k),c=0n;for(let j=d.length-1;j>=0;j--)if((r>>BigInt(j))&1n){check(b[j],"missing pivot");r^=b[j].r;c^=b[j].c}check(r===0n,"isolation failed");const rs=probes.filter((_,j)=>((c>>BigInt(j))&1n)!==0n);check(rs.reduce((a,x)=>a^row(d,x),0n)===(1n<<BigInt(k)),"isolation receipt");return [m,rs]});
    return {dict:d,witnesses}
   });
   return {probes,specs,pool_size:pool.length,scored};
  }
  const cases=pairs.map((p,i)=>{
   const l=metadata(p.l),r=metadata(p.r),ds=l.map((a,j)=>Array.from(new Set([...dict(a),...dict(r[j])])).sort((a,b)=>a-b));
   const ca=transform(p.l),cb=transform(p.r);
   const allowed=ds.map(d=>new Set(d));
   for(let x=0;x<N;x++)for(let j=0;j<w;j++){
    if((ca[x]>>>j)&1)check(allowed[j].has(x)&&(x&l[j].deps)===x&&pc[x]<=l[j].degree,"left metadata");
    if((cb[x]>>>j)&1)check(allowed[j].has(x)&&(x&r[j].deps)===x&&pc[x]<=r[j].degree,"right metadata");
   }
   const local=Array.from(new Set(ds.flat())).sort((a,b)=>a-b),dmax=Math.max(...l.map(a=>a.degree),...r.map(a=>a.degree)),global=pc.reduce((s,x)=>s+ +(x<=dmax),0),lower=Math.max(...ds.map(d=>d.length));
   const designResult=design(ds,local,11903+w*1009+i*101);
   const {probes,specs}=designResult;
   const eq=ca.every((x,j)=>x===cb[j]),agreement=probes.every(x=>evalProg(p.l,x)===evalProg(p.r,x));
   check(eq===p.equal&&agreement===eq,"rank sufficiency disagreement");
   const counterexample=probes.find(x=>evalProg(p.l,x)!==evalProg(p.r,x))??null;
   return {...p,degree_bound:dmax,global_probes:global,local_probes:local.length,dimension_lower_bound:lower,rank_probes:probes.length,optimal_by_dimension:probes.length===lower,
    pool_size:designResult.pool_size,planning_candidates:designResult.scored,isolation_witnesses:sum(ds.map(d=>d.length)),witness_row_references:sum(specs.flatMap(s=>s.witnesses.map(x=>x[1].length))),counterexample,probes,
    specs:specs.map((s,j)=>({...s,leftDeps:l[j].deps,leftDegree:l[j].degree,rightDeps:r[j].deps,rightDegree:r[j].degree}))}
  });
  return {width:w,universe:N,cases}
 }
 return {schema:"kernel-comp-22/v1",scope:"offline structural Boolean polynomial probes",widths,domains:widths.map(domain)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp22();const r=process.argv.includes("--full")?full:({...full,domains:full.domains.map(d=>({...d,cases:d.cases.map(({specs,...c})=>c)}))});if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({width:d.width,cases:d.cases.map(c=>({name:c.name,lower:c.dimension_lower_bound,rank:c.rank_probes,optimal:c.optimal_by_dimension}))})),null,2));}
