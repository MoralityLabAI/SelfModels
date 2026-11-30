// KC16: exact layered Moore quotient, checked transitions and distinguishing continuations.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp16(){
 const check=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),bits=n=>n<=1?0:Math.ceil(Math.log2(n)),horizons=[0,1,2,4,6];
 const cfg=[
  {name:"all-mask-small",kind:"arbitrary",q:[4,8],a:[1,3]},
  {name:"all-mask-wide",kind:"arbitrary",q:[5,8,12],a:[2,5]},
  {name:"attainable-small",kind:"multisets",q:[4,8],a:[1,3],weights:[1,2,3,4,5,6],max_length:4},
  {name:"attainable-sparse",kind:"multisets",q:[10,17,24],a:[3,7],weights:[2,3,5,7,11,13],max_length:5},
  {name:"attainable-clustered",kind:"multisets",q:[20,21,22,23,24],a:[1,2,3],weights:[2,3,5,7,11,13],max_length:5},
  {name:"sampled-clustered",kind:"sampled",q:Array.from({length:16},(_,i)=>160+i),a:[1,2,3]},
  {name:"sampled-sparse-high",kind:"sampled",q:[101,149,197,245,293,341,389,437],a:[7,13,29]}
 ];
 const seeds=[11,29,47,71,101,131,173,211],sizes=[8,12,16];
 const bit=(m,t)=>Number((m>>BigInt(t))&1n),output=(m,q)=>q.map(t=>bit(m,t)).join("");
 const support=w=>w.reduce((m,a)=>m|(m<<BigInt(a)),1n);
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function roots(p,mask){
  const r=new Map();let generated=0;
  const add=(m,w)=>{generated++;m&=mask;if(!r.has(m))r.set(m,w)};
  if(p.kind==="arbitrary"){for(let m=0n;m<=mask;m++)add(m,null)}
  else if(p.kind==="multisets"){
   function rec(w,i){add(support(w),w);if(w.length===p.max_length)return;for(let j=i;j<p.weights.length;j++)rec([...w,p.weights[j]],j)}
   rec([],0);
  }else{for(const n of sizes)for(const seed of seeds){const u=rng(seed+1009*n);const w=Array.from({length:n},()=>5+Math.floor(u()*96));add(support(w),w)}}
  return {generated,r};
 }
 function campaign(p){
  const maxQ=Math.max(...p.q),mask=(1n<<BigInt(maxQ+1))-1n,step=(m,a)=>(m|(m<<BigInt(a)))&mask;
  const {generated,r}=roots(p,mask),layers=[Array.from(r.keys())],cone=[Array.from(new Set(p.q)).sort((a,b)=>a-b)];
  for(let d=1;d<=horizons.at(-1);d++){
   const next=new Set();for(const m of layers[d-1])for(const a of p.a)next.add(step(m,a));layers.push(Array.from(next));
   const s=new Set(cone[d-1]);for(const t of cone[d-1])for(const a of p.a)if(t>=a)s.add(t-a);cone.push(Array.from(s).sort((a,b)=>a-b))
  }
  function solve(h){
   const parts=Array(h+1),stats=Array(h+1);let edges=0,outputs=0,projectionChecks=0,witnessChecks=0,exhaustivePairChecks=0,sampledPairChecks=0,maxWitness=0,quotientEdges=0,firstMerge=null;
   for(let depth=h;depth>=0;depth--){
    const remaining=h-depth,co=cone[remaining],items=layers[depth],next=parts[depth+1],classByMask=new Map(),bySignature=new Map(),classes=[],byProjection=new Map();
    const projection=m=>output(m,co);
    for(const m of items){
     const out=output(m,p.q),children=remaining?p.a.map(a=>{const c=next.classByMask.get(step(m,a));check(c!==undefined,"closure");return c}):[],signature=out+"|"+children.join(",");
     let id=bySignature.get(signature);
     if(id===undefined){id=classes.length;bySignature.set(signature,id);classes.push({id,out,children,rep:m,count:0,projection:projection(m)})}
     const c=classes[id];c.count++;classByMask.set(m,id);
     const pr=projection(m),old=byProjection.get(pr);
     if(old!==undefined)check(old===id,"cone projection must refine behavioral quotient");else byProjection.set(pr,id);
     if(depth===0&&!firstMerge&&c.projection!==pr){
      firstMerge={class_id:id,left_mask:c.rep.toString(),right_mask:m.toString(),left_weights:r.get(c.rep),right_weights:r.get(m),left_projection:c.projection,right_projection:pr,current_output:out};
     }
     projectionChecks++;
    }
    check(bySignature.size===classes.length&&sum(classes.map(c=>c.count))===items.length,"partition completeness");
    // Recheck each state against its quotient output and transitions.
    for(const m of items){const c=classes[classByMask.get(m)];check(output(m,p.q)===c.out,"output");outputs++;if(remaining)for(let i=0;i<p.a.length;i++){check(c.children[i]===next.classByMask.get(step(m,p.a[i])),"quotient transition");edges++}}
    if(remaining)quotientEdges+=classes.length*p.a.length;
    parts[depth]={classByMask,classes};
    stats[depth]={depth,remaining,distinct_masks:items.length,distinct_cone_projections:byProjection.size,cone_bits:co.length,classes:classes.length,packed_id_bits:bits(classes.length),dictionary_projection_id_bits:bits(byProjection.size),output_bits_per_class:p.q.length,transition_id_bits_per_edge:remaining?bits(next.classes.length):0,table_bits:classes.length*(p.q.length+(remaining?p.a.length*bits(next.classes.length):0))};
   }
   function witness(depth,a,b){
    check(a!==b,"same class");
    const left=parts[depth].classes[a],right=parts[depth].classes[b];
    if(left.out!==right.out){const i=Array.from(left.out).findIndex((v,j)=>v!==right.out[j]);return {path:[],target:p.q[i]}}
    check(depth<h,"distinct terminal classes share output");
    const i=left.children.findIndex((v,j)=>v!==right.children[j]);check(i>=0,"distinct classes share signature");
    const sub=witness(depth+1,left.children[i],right.children[i]);return {path:[p.a[i],...sub.path],target:sub.target}
   }
   for(let depth=0;depth<=h;depth++){
    const classes=parts[depth].classes,N=classes.length,pairs=N*(N-1)/2;
    const verify=(a,b)=>{const w=witness(depth,a,b);let m=classes[a].rep,n=classes[b].rep;for(const x of w.path){m=step(m,x);n=step(n,x)}check(w.path.length<=h-depth&&bit(m,w.target)!==bit(n,w.target),"invalid distinguishing witness");witnessChecks++;maxWitness=Math.max(maxWitness,w.path.length)};
    if(pairs<=16384){for(let a=0;a<N;a++)for(let b=a+1;b<N;b++){verify(a,b);exhaustivePairChecks++}}
    else{
     const random=rng(11831+depth+1009*h+maxQ),seen=new Set();
     // Every large-layer signature is independently unique; sample
     // pair witnesses for diagnosis, not as the basis of minimality.
     for(let i=0;i<Math.min(N-1,1024);i++){verify(i,i+1);seen.add(i+","+(i+1));sampledPairChecks++}
     while(seen.size<2048){let a=Math.floor(random()*N),b=Math.floor(random()*N);if(a===b)continue;if(a>b)[a,b]=[b,a];const k=a+","+b;if(seen.has(k))continue;seen.add(k);verify(a,b);sampledPairChecks++}
    }
   }
   if(firstMerge){const l=BigInt(firstMerge.left_mask),r=BigInt(firstMerge.right_mask);check(parts[0].classByMask.get(l)===parts[0].classByMask.get(r),"merge");}
   return {horizon:h,root:stats[0],layers:stats,checks:{outputs,edges,projectionChecks,witnessChecks,exhaustivePairChecks,sampledPairChecks,maxWitness,quotientEdges},shared_table_bits:sum(stats.map(x=>x.table_bits)),first_root_merge:firstMerge}
  }
  return {...p,generated_roots:generated,distinct_root_masks:r.size,dense_bits:maxQ+1,cells:horizons.map(solve)}
 }
 const families=cfg.map(campaign);
 // A concrete strictness witness for actual subset-sum supports:
 const a=support([2]),b=support([1,2]);check(bit(a,1)!==bit(b,1)&&bit(a,2)===bit(b,2)&&bit(a|(a<<1n),2)===bit(b|(b<<1n),2),"strictness");
 return {schema:"kernel-comp-16/v1",scope:"offline finite exact behavioral quotient of subset-sum supports",horizons,seeds,sizes,families,strict_actual_example:{q:[2],a:[1],horizon:1,left:[2],right:[1,2],cone:[1,2],different_coordinate:1,outputs:[1,1]}}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp16();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.families.map(f=>({name:f.name,cells:f.cells.map(c=>({horizon:c.horizon,root:c.root,shared_table_bits:c.shared_table_bits,checks:c.checks}))})),null,2));}
