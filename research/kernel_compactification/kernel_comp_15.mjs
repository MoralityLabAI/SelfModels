// KC15: packed backward-cone state, exact finite continuation DAG checks.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp15(){
 const policies=[
 {name:"low-grid",q:[8,16,24,32,40,48,56,64],a:[3,7]},
 {name:"sparse-high",q:[101,149,197,245,293,341,389,437],a:[7,13,29]},
 {name:"clustered",q:Array.from({length:16},(_,i)=>160+i),a:[1,2,3]},
 {name:"wide",q:[40,97,154,211,268,325,382,439],a:[5,17,31,47]}];
 const sizes=[8,12,16],seeds=[11,29,47,71,101,131,173,211],horizons=[0,1,2,4,6];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),bit=(m,t)=>Number((m>>BigInt(t))&1n);
 const step=(m,a)=>m|(m<<BigInt(a));
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function support(w){let m=1n;for(const a of w)m=step(m,a);return m}
 function project(m,coords){let p=0n;for(let i=0;i<coords.length;i++)if(bit(m,coords[i]))p|=1n<<BigInt(i);return p}
 function plan(from,to,a){const map=new Map(from.map((v,i)=>[v,i]));return to.map(t=>[map.get(t)??-1,t>=a?(map.get(t-a)??-1):-1])}
 function update(p,route){let m=0n;for(let i=0;i<route.length;i++){const [a,b]=route[i];if((a>=0&&bit(p,a))||(b>=0&&bit(p,b)))m|=1n<<BigInt(i)}return m}
 function geometry(p,h){
  const w0=new Map(p.q.map(t=>[t,{q:t,path:[]}]));
  const maps=[w0];
  for(let d=1;d<=h;d++){
   const w=new Map(maps[d-1]);
   for(const [t,v] of maps[d-1])for(const a of p.a)if(t>=a&&!w.has(t-a))w.set(t-a,{q:v.q,path:[a,...v.path]});
   maps.push(w)
  }
  const coords=maps.map(m=>Array.from(m.keys()).sort((a,b)=>a-b));
  let witnesses=0;
  for(let d=0;d<=h;d++)for(const [t,v] of maps[d]){
   check(v.path.length<=d&&p.q.includes(v.q)&&v.path.every(a=>p.a.includes(a))&&t+sum(v.path)===v.q,"cone witness");
   let m=1n<<BigInt(t),z=0n;for(const a of v.path){m=step(m,a);z=step(z,a)}
   check(bit(m,v.q)===1&&bit(z,v.q)===0,"coordinate necessity");
   witnesses++
  }
  const routes=coords.map((c,d)=>d? p.a.map(a=>plan(c,coords[d-1],a)):[]);
  for(let d=1;d<=h;d++)for(let k=0;k<p.a.length;k++)for(let i=0;i<coords[d-1].length;i++){
   const t=coords[d-1][i],[x,y]=routes[d][k][i];
   check(x>=0&&(t<p.a[k]||y>=0),"dependency missing");
  }
  return {coords,routes,witnesses,queryRoutes:p.a.map(a=>plan(coords[0],coords[0],a))}
 }
 function campaign(p,h){
  const g=geometry(p,h),maxQ=Math.max(...p.q),trunc=(1n<<BigInt(maxQ+1))-1n;
  const counts={roots:0,nodes:0,edges:0,query_checks:0,packed_mismatches:0,truncated_mismatches:0,naive_mismatches:0,naive_roots_failed:0,naive_nodes_failed:0,packed_bit_updates:0,truncated_bit_updates:0};
  const firstBySize=[],example=[];
  for(const size of sizes){
   const before={...counts};
   for(const seed of seeds){
    const random=rng(seed+1009*size),w=Array.from({length:size},()=>5+Math.floor(random()*96));
    const m=support(w),root={count:Array(p.a.length).fill(0),full:m,packed:project(m,g.coords[h]),truncated:m&trunc,naive:project(m,g.coords[0])};
    let level=new Map([[root.count.join(","),root]]),rootFailed=false;counts.roots++;
    for(let depth=0;depth<=h;depth++){
     const remaining=h-depth,co=g.coords[remaining],idx=new Map(co.map((t,i)=>[t,i])),next=new Map();
     for(const node of level.values()){
      counts.nodes++;
      check(node.packed===project(node.full,co),"packed node mismatch");
      let failed=false;
      for(let i=0;i<g.coords[0].length;i++){
       const t=g.coords[0][i],y=bit(node.full,t),a=bit(node.packed,idx.get(t)),b=bit(node.truncated,t),c=bit(node.naive,i);
       counts.query_checks++;
       counts.packed_mismatches+=+(a!==y);counts.truncated_mismatches+=+(b!==y);
       if(c!==y){counts.naive_mismatches++;failed=true;if(example.length<1)example.push({size,seed,weights:w,extension_counts:node.count,target:t,exact:y,naive:c})}
      }
      if(failed){counts.naive_nodes_failed++;rootFailed=true}
      if(!remaining)continue;
      for(let k=0;k<p.a.length;k++){
       const a=p.a[k],v=node.count.slice();v[k]++;const key=v.join(",");
       const full=step(node.full,a),packed=update(node.packed,g.routes[remaining][k]),truncated=step(node.truncated,a)&trunc,naive=update(node.naive,g.queryRoutes[k]);
       counts.edges++;counts.packed_bit_updates+=g.coords[remaining-1].length;counts.truncated_bit_updates+=maxQ+1;
       check(packed===project(full,g.coords[remaining-1]),"packed transition mismatch");
       check(truncated===(full&trunc),"truncated transition mismatch");
       const prev=next.get(key);
       if(prev)check(prev.full===full&&prev.packed===packed&&prev.truncated===truncated,"commuting exact DAG paths");
       else next.set(key,{count:v,full,packed,truncated,naive});
      }
     }
     level=next;
    }
    if(rootFailed)counts.naive_roots_failed++
   }
   firstBySize.push({size,...Object.fromEntries(Object.keys(counts).map(k=>[k,counts[k]-before[k]]))});
  }
  check(counts.packed_mismatches===0&&counts.truncated_mismatches===0,"query mismatch");
  return {horizon:h,query_count:p.q.length,truncated_bits:maxQ+1,cone_bits:g.coords.map(x=>x.length),initial_packed_bytes:Math.ceil(g.coords[h].length/8),truncated_bytes:Math.ceil((maxQ+1)/8),shared_coordinate_entries:sum(g.coords.map(x=>x.length)),shared_route_pairs:g.routes.flat().reduce((n,r)=>n+r.length,0),coordinate_necessity_witnesses:g.witnesses,counts,by_size:firstBySize,naive_counterexample:example[0]??null}
 }
 const families=policies.map(p=>({...p,cells:horizons.map(h=>campaign(p,h))}));
 const actual={q:2,a:1,left:[],right:[1],before:[bit(support([]),2),bit(support([1]),2)],after:[bit(step(support([]),1),2),bit(step(support([1]),1),2)]};
 check(actual.before[0]===actual.before[1]&&actual.after[0]!==actual.after[1],"actual support counterexample");
 return {schema:"kernel-comp-15/v1",scope:"finite policy-relative subset-sum support compression",sizes,seeds,horizons,families,actual_support_counterexample:actual}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp15();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.families.map(f=>({name:f.name,cells:f.cells.map(c=>({horizon:c.horizon,cone_bits:c.cone_bits,counts:c.counts}))})),null,2));}
