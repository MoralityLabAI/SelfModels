// KC20: bounded operator synthesis, semantic deduplication, active probes and exact finite verification.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp20(){
 const widths=[6,8],depths=[1,2,3],seeds=[20271,70001,130003,190027],looks=[1,2,4,8,16],budget=16;
 const arms=["natural-passive","uniform-passive","basis-first","natural-active","full-active"];
 const library=["orL1","orL2","orR1","xorL1","xorR2","andL1","andR1","shL1","shR2","rotL1","rotL2","invert","evenMask"];
 const targets=[
  {name:"identity",p:[]},{name:"union-shift",p:["orL2"]},{name:"xor-shift",p:["xorR2"]},{name:"intersection-shift",p:["andL1"]},{name:"rotation",p:["rotL2"]},{name:"complement",p:["invert"]},
  {name:"union-intersection",p:["orL2","andR1"]},{name:"xor-union",p:["xorL1","orR1"]},{name:"rotation-intersection",p:["rotL2","andL1"]},{name:"complement-union",p:["invert","orL1"]},
  {name:"three-composition-a",p:["orL1","xorR2","andL1"]},{name:"three-composition-b",p:["rotL2","xorL1","orR1"]},
  {name:"increment",special:"increment"},{name:"conjunction-broadcast",special:"conjunction"}
 ];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function shuffle(a,r){const b=a.slice();for(let i=b.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[b[i],b[j]]=[b[j],b[i]]}return b}
 function domain(w){
  const N=2**w,M=N-1,inputs=Array.from({length:N},(_,x)=>x);
  const ops={
   orL1:x=>x|(x<<1),orL2:x=>x|(x<<2),orR1:x=>x|(x>>>1),
   xorL1:x=>x^(x<<1),xorR2:x=>x^(x>>>2),andL1:x=>x&(x<<1),andR1:x=>x&(x>>>1),
   shL1:x=>x<<1,shR2:x=>x>>>2,rotL1:x=>(x<<1)|(x>>>(w-1)),rotL2:x=>(x<<2)|(x>>>(w-2)),
   invert:x=>x^M,evenMask:x=>x&85
  };
  const opTables=library.map(n=>Uint8Array.from(inputs,x=>ops[n](x)&M));
  const signature=v=>Array.from(v).join(",");
  const banks=[],all=[],unique=new Map();let enumerated=0;
  function register(p,table){
   enumerated++;const key=signature(table);if(!unique.has(key)){const id=all.length;unique.set(key,id);all.push({id,p,table,key})}
  }
  let frontier=[{p:[],table:Uint8Array.from(inputs)}];register([],frontier[0].table);
  for(let d=1;d<=3;d++){
   const next=[];
   for(const node of frontier)for(let i=0;i<library.length;i++){
    const p=[...node.p,library[i]],table=Uint8Array.from(node.table,x=>opTables[i][x]);register(p,table);next.push({p,table})
   }
   frontier=next;banks.push({depth:d,enumerated,ids:all.map(x=>x.id)});
  }
  const natural=new Set();function rec(x,n,start){natural.add(x);if(n===4)return;for(let a=start;a<=6;a++)rec((x|(x<<a))&M,n+1,a)}rec(1,0,1);
  const nat=Array.from(natural).sort((a,b)=>a-b),natSet=new Set(nat);
  const basis=[0,...Array.from({length:w},(_,i)=>2**i)];
  function target(t){
   let v;if(t.p){v=Uint8Array.from(inputs);for(const n of t.p)v=Uint8Array.from(v,x=>ops[n](x)&M)}
   else if(t.special==="increment")v=Uint8Array.from(inputs,x=>(x+1)&M);
   else v=Uint8Array.from(inputs,x=>(x&3)===3?M:0);
   const id=unique.get(signature(v))??null,minimumDepth=id===null?null:all[id].p.length;
   return {...t,table:v,id,minimumDepth}
  }
  const ts=targets.map(target);check(ts.filter(t=>t.special).every(t=>t.id===null),"special target aliases library");
  // Independently compute natural and basis indistinguishability for each bank.
  for(const b of banks){
   const countPartition=xs=>new Set(b.ids.map(i=>xs.map(x=>all[i].table[x]).join(","))).size;
   b.semantic_classes=b.ids.length;b.natural_classes=countPartition(nat);b.basis_classes=countPartition(basis);
  }
  function simulate(t,b,arm,seed){
   const random=rng(seed+1009*w+17*b.depth),order=shuffle(inputs,random),naturalOrder=order.filter(x=>natSet.has(x)),basisOrder=[...basis,...order.filter(x=>!basis.includes(x))];
   let version=b.ids.slice();const observed=new Map(),trace=[],snapshots=[];let firstCorrect=null,firstSingleton=null,firstEmpty=null,scoreEvaluations=0,partitionCandidates=0,stop=null;
   const choose=()=>{
    const pool=arm==="natural-passive"||arm==="natural-active"?naturalOrder:arm==="basis-first"?basisOrder:order;
    if(arm!=="natural-active"&&arm!=="full-active")return pool.find(x=>!observed.has(x));
    let best,bs=Infinity;
    const counts=new Int32Array(N);
    for(const x of pool){if(observed.has(x))continue;counts.fill(0);for(const id of version)counts[all[id].table[x]]++;
     let s=0;for(let y=0;y<N;y++)s+=counts[y]*counts[y];scoreEvaluations+=version.length;partitionCandidates++;
     if(s<bs){bs=s;best=x}
    }
    return best
   };
   function snapshot(n){
    const cand=version[0]??null,correct=cand!==null&&cand===t.id;
    return {look:n,queries:observed.size,remaining:version.length,candidate:cand,correct,contains_target:t.id!==null&&version.includes(t.id),stopped:stop}
   }
   for(let n=1;n<=budget;n++){
    if(!stop){
     const x=choose();
     if(x===undefined)stop="pool-exhausted";
     else{
      const y=t.table[x],before=version.length;observed.set(x,y);version=version.filter(i=>all[i].table[x]===y);
      trace.push({x,y,before,after:version.length});
      if(firstCorrect===null&&version[0]!==undefined&&version[0]===t.id)firstCorrect=observed.size;
      if(!version.length){firstEmpty=observed.size;stop="empty"}
      else if(version.length===1){firstSingleton=observed.size;stop="singleton"}
     }
    }
    if(looks.includes(n))snapshots.push(snapshot(n));
   }
   const cand=version[0]??null;let status="no-program",verifierQueries=0,counterexample=null;
   if(cand!==null){
    // Independent finite exhaustive verification; reuse charged observations.
    for(const x of inputs){
     const y=observed.has(x)?observed.get(x):t.table[x];if(!observed.has(x))verifierQueries++;
     if(all[cand].table[x]!==y){counterexample={x,expected:y,actual:all[cand].table[x]};break}
    }
    status=counterexample?"counterexample":"certified";
    check((status==="certified")===(cand===t.id),"verification disagreement");
    if(status==="certified")check(observed.size+verifierQueries===N,"full coverage cost");
   }
   const inBank=t.minimumDepth!==null&&t.minimumDepth<=b.depth;
   check(!inBank||version.includes(t.id),"lost true program");
   check(status!=="certified"||inBank,"out of bank certified");
   return {arm,seed,in_bank:inBank,queries:observed.size,remaining:version.length,stop:stop??"budget",firstCorrect,firstSingleton,firstEmpty,candidate:cand===null?null:all[cand].p,correct:cand!==null&&cand===t.id,wrong_singleton:version.length===1&&cand!==t.id,verifierQueries,paid_total:observed.size+verifierQueries,status,counterexample,scoreEvaluations,partitionCandidates,trace,snapshots}
  }
  const cells=[];
  for(const b of banks){
   const cases=[];
   for(const t of ts){
    const runs=[];for(const arm of arms)for(const seed of seeds)runs.push(simulate(t,b,arm,seed));
    cases.push({name:t.name,target_program:t.p??null,special:t.special??null,minimum_depth:t.minimumDepth,in_bank:t.minimumDepth!==null&&t.minimumDepth<=b.depth,runs});
   }
   const means=arms.map(arm=>{
    const rs=cases.flatMap(c=>c.runs.filter(r=>r.arm===arm)),inb=rs.filter(x=>x.in_bank),outb=rs.filter(x=>!x.in_bank),cert=inb.filter(x=>x.status==="certified"),single=inb.filter(x=>x.firstSingleton!==null);
    return {arm,in_bank_runs:inb.length,out_of_bank_runs:outb.length,certified:cert.length,mean_identification_queries_if_certified:cert.length?mean(cert.map(x=>x.queries)):null,unique_in_bank:single.length,mean_unique_queries:single.length?mean(single.map(x=>x.firstSingleton)):null,out_empty:outb.filter(x=>x.stop==="empty").length,out_false_singleton:outb.filter(x=>x.wrong_singleton).length,out_counterexample:outb.filter(x=>x.status==="counterexample").length,out_certified:outb.filter(x=>x.status==="certified").length,mean_verifier_queries:mean(rs.map(x=>x.verifierQueries)),mean_paid_total:mean(rs.map(x=>x.paid_total)),mean_planning_candidate_evaluations:mean(rs.map(x=>x.scoreEvaluations)),by_look:looks.map(n=>({n,correct:inb.filter(x=>x.snapshots.find(y=>y.look===n).correct).length,singleton:inb.filter(x=>x.snapshots.find(y=>y.look===n).remaining===1).length,out_empty:outb.filter(x=>x.snapshots.find(y=>y.look===n).remaining===0).length}))}
   });
   cells.push({depth:b.depth,enumerated_programs:b.enumerated,semantic_classes:b.semantic_classes,natural_classes:b.natural_classes,basis_classes:b.basis_classes,means,cases});
  }
  return {width:w,universe:N,natural_inputs:nat.length,basis_inputs:basis.length,targets:ts.map(({table,id,...t})=>t),cells}
 }
 return {schema:"kernel-comp-20/v1",scope:"offline finite compositional mathematical operator synthesis",widths,depths,seeds,looks,budget,arms,library,domains:widths.map(domain)}
}
export function compact20(r){return {...r,domains:r.domains.map(d=>({...d,cells:d.cells.map(c=>({...c,cases:c.cases.map(t=>({...t,runs:t.runs.map(({trace,snapshots,...s})=>({...s,checkpoint_candidates:snapshots.map(x=>x.candidate),checkpoint_remaining:snapshots.map(x=>x.remaining),checkpoint_queries:snapshots.map(x=>x.queries)}))}))}))}))}}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp20();const compact=compact20(full);const r=process.argv.includes("--full")?full:process.argv.includes("--compact")?compact:({...compact,domains:compact.domains.map(d=>({...d,cells:d.cells.map(c=>({...c,cases:c.cases.map(({runs,...t})=>t)}))})),receipt_counts:{positive:24,negative:45}});if(process.argv[2]&&process.argv[2]!=="--full")writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.domains.map(d=>({width:d.width,cells:d.cells.map(c=>({depth:c.depth,semantic_classes:c.semantic_classes,means:c.means}))})),null,2));}
