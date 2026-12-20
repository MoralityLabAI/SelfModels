// KC23: exact repeated Boolean operator diagnostics and source-derived probe growth.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp23(){
 const widths=[8,12,16],depths=[1,2,4,8,16,32],families=[
  {name:"affine-xor",l:["xorL1"],r:["invert","invert","xorL1"]},
  {name:"union-expansion",l:["orL1"],r:["orL1","invert","invert"]},
  {name:"intersection-expansion",l:["andL1"],r:["invert","invert","andL1"]},
  {name:"union-commutation",l:["orL1","orL2"],r:["orL2","orL1"]},
  {name:"mixed-nonlinear",l:["orL1","xorR2","andL1"],r:["orL1","xorR2","andL1","invert","invert"]},
  {name:"rotation",l:["rotL2"],r:["rotL1","rotL1"]}
 ];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
 function domain(w){
  const N=2**w,M=N-1,pc=new Uint8Array(N),counts=Array(w+1).fill(0);
  for(let x=1;x<N;x++)pc[x]=pc[x>>>1]+(x&1);
  for(const d of pc)counts[d]++;
  const cumulative=counts.map((_,i)=>sum(counts.slice(0,i+1)));
  const step=(x,op)=>{switch(op){
   case "xorL1":return(x^(x<<1))&M;
   case "xorR2":return(x^(x>>>2))&M;
   case "orL1":return(x|(x<<1))&M;
   case "orL2":return(x|(x<<2))&M;
   case "andL1":return(x&(x<<1))&M;
   case "invert":return x^M;
   case "rotL1":return((x<<1)|(x>>>(w-1)))&M;
   case "rotL2":return((x<<2)|(x>>>(w-2)))&M;
   default:throw Error(op)
  }};
  const exec=(p,x)=>p.reduce(step,x);
  const initial=()=>Array.from({length:w},(_,i)=>({deps:1<<i,degree:1}));
  const zero={deps:0,degree:0};
  function binary(a,b,kind){const deps=a.deps|b.deps;return {deps,degree:Math.min(pc[deps],kind==="xor"?Math.max(a.degree,b.degree):a.degree+b.degree)}}
  function propagate(p,f){
   for(const op of p){const get=i=>i<0||i>=w?zero:f[i];f=Array.from({length:w},(_,j)=>{
    switch(op){
     case "xorL1":return binary(get(j),get(j-1),"xor");
     case "xorR2":return binary(get(j),get(j+2),"xor");
     case "orL1":return binary(get(j),get(j-1),"or");
     case "orL2":return binary(get(j),get(j-2),"or");
     case "andL1":return binary(get(j),get(j-1),"and");
     case "invert":return get(j);
     case "rotL1":return get((j+w-1)%w);
     case "rotL2":return get((j+w-2)%w);
     default:throw Error(op)
    }
   })}
   return f
  }
  function dictionary(a,b){
   const out=new Set();
   for(const q of [a,b])for(let m=q.deps;;m=(m-1)&q.deps){if(pc[m]<=q.degree)out.add(m);if(m===0)break}
   return out;
  }
  function metrics(l,r){
   const union=new Set(),sizes=[];
   for(let j=0;j<w;j++){const d=dictionary(l[j],r[j]);sizes.push(d.size);for(const m of d)union.add(m)}
   const d=Math.max(...l.map(x=>x.degree),...r.map(x=>x.degree));
   return {degree_bound:d,dependency_width:Math.max(...l.map((x,j)=>pc[x.deps|r[j].deps])),global_probes:cumulative[d],local_probes:union.size,rank_dimension_lower_bound:Math.max(...sizes),scalar_dictionary_terms:sum(sizes),probe_masks:union};
  }
  function anf(table){
   const a=table.slice();
   for(let k=1;k<N;k*=2)for(let x=0;x<N;x++)if(x&k)a[x]^=a[x^k];
   return a;
  }
  function exactStats(co,l,r){
   const deps=new Uint32Array(w),degrees=new Uint8Array(w);let terms=0,vec=0;
   for(let m=0;m<N;m++){
    let x=co[m];if(x)vec++;
    while(x){const j=31-Math.clz32(x&-x);x&=x-1;terms++;deps[j]|=m;degrees[j]=Math.max(degrees[j],pc[m]);
     check((m&l[j].deps)===m&&pc[m]<=l[j].degree,"left bound");
     check((m&r[j].deps)===m&&pc[m]<=r[j].degree,"right bound");
    }
   }
   return {exact_degree:Math.max(...degrees),exact_dependency_width:Math.max(...Array.from(deps,x=>pc[x])),scalar_terms:terms,nonzero_vector_terms:vec,exact_degree_oracle_probes:cumulative[Math.max(...degrees)]}
  }
  return {width:w,universe:N,families:families.map(f=>{
   const L=Uint16Array.from({length:N},(_,x)=>exec(f.l,x)),R=Uint16Array.from({length:N},(_,x)=>exec(f.r,x));
   check(L.every((y,x)=>y===R[x]),"local equivalence");
   const lm=propagate(f.l,initial()),rm=propagate(f.r,initial()),block=metrics(lm,rm);
   check([...block.probe_masks].every(x=>L[x]===R[x]),"block probe");
   const blockStats=exactStats(anf(L),lm,rm);
   const {probe_masks:_,...blockReceipt}=block;
   let a=Uint16Array.from({length:N},(_,x)=>x),b=a.slice(),ml=initial(),mr=initial(),flatComparisons=0;
   const records=[];
   for(let k=1;k<=depths.at(-1);k++){
    for(let x=0;x<N;x++){a[x]=L[a[x]];b[x]=R[b[x]];check(a[x]===b[x],"repeated semantic mismatch");flatComparisons++}
    ml=propagate(f.l,ml);mr=propagate(f.r,mr);
    if(!depths.includes(k))continue;
    const s=metrics(ml,mr),e=exactStats(anf(a),ml,mr);
    check([...s.probe_masks].every(x=>a[x]===b[x]),"flat probe disagreement");
    const {probe_masks:__,...m}=s;
    records.push({depth:k,left_instructions:k*f.l.length,right_instructions:k*f.r.length,...m,...e,
     direct_exhaustive_queries:N,cached_local_block_probes:block.local_probes,uncached_local_block_probes:k*block.local_probes,
     local_probe_ratio:m.local_probes/block.local_probes,global_probe_ratio:m.global_probes/block.local_probes})
   }
   // A false block pair must be rejected before transport. Perturb with an
   // extra invert; each finite state differs, including zero.
   const wrong=[...f.r,"invert"],counterexample={x:0,left:exec(f.l,0),right:exec(wrong,0)};
   check(counterexample.left!==counterexample.right,"negative receipt");
   return {...f,block:{...blockReceipt,...blockStats},records,flatComparisons,negative:{candidate:wrong,counterexample}}
  })};
 }
 return {schema:"kernel-comp-23/v1",scope:"offline exact compositional Boolean recurrent certificate propagation",widths,depths,domains:widths.map(domain)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp23();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({width:d.width,families:d.families.map(f=>({name:f.name,block:f.block,records:f.records}))})),null,2));}
