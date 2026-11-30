// KC27: checked interval abstraction and universal eventual observation entry.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp27(prev){
 const N=256,widths=[256,64,16,4,1],depths=[16,64,256,1024],modes=["symmetric","signed"];
 const fns={
 "fast-interior":x=>Math.floor((4*x+4*176)/8),
 "slow-interior":x=>Math.floor((7*x+176)/8),
 "alternating":x=>Math.floor((-4*x+12*160)/8),
 "threshold-near":x=>Math.floor((4*x+4*129)/8),
 "drifting":x=>x+1,
 "extrapolation-shift":x=>x<=95?Math.floor(x/2)+110:Math.floor(x/4)+134
 };
 const check=(x,m)=>{if(!x)throw Error(m)},clamp=x=>Math.max(0,Math.min(N-1,x)),obs=x=>Math.floor(x/64),sum=xs=>xs.reduce((a,b)=>a+b,0);
 function certify(adj,F){
  // Greatest safe set: iteratively delete a state that has a successor
  // outside its own observation's currently surviving region.
  let safe=Array(N).fill(true),sweeps=0;
  while(true){
   const next=safe.map((v,x)=>v&&adj[x].every(y=>safe[y]&&obs(y)===obs(x)));sweeps++;
   if(next.every((v,x)=>v===safe[x]))break;
   safe=next;check(sweeps<=N+1,"safe termination");
  }
  for(let x=0;x<N;x++)if(safe[x])check(adj[x].every(y=>safe[y]&&obs(y)===obs(x)),"unsafe invariant");
  // Least fixed point of universal entry into a stable observation region.
  // Each depth's label is the guaranteed common observation of all possible
  // states at that depth and all subsequent depths.
  let labels=safe.map((s,x)=>s?obs(x):-1),entry=labels.map(v=>v<0?-1:0),rounds=0;
  while(true){
   const next=labels.map((v,x)=>{
    if(v>=0)return v;const l=labels[adj[x][0]];
    return l>=0&&adj[x].every(y=>labels[y]===l)?l:-1;
   });rounds++;
   if(next.every((v,x)=>v===labels[x]))break;
   for(let x=0;x<N;x++)if(labels[x]<0&&next[x]>=0)entry[x]=rounds;
   labels=next;check(rounds<=N+1,"entry termination");
  }
  let accepted=0,checks=0;
  for(let x=0;x<N;x++){
   if(entry[x]<0)continue;accepted++;
   let y=x;for(let i=0;i<entry[x];i++)y=F[y];
   for(let i=0;i<=N;i++){check(obs(y)===labels[x],"unsound eventual certificate");y=F[y];checks++}
   if(entry[x]>0)check(adj[x].every(y=>labels[y]===labels[x]&&entry[y]<entry[x]),"entry witness");
  }
  return {safe_states:safe.filter(Boolean).length,accepted,checks,sweeps,rounds,entry,labels,
   results:depths.map(n=>{const xs=entry.filter(t=>t>=0&&t<=n);return {depth:n,accepted:xs.length,coverage:xs.length/N,mean_entry:xs.length?sum(xs)/xs.length:null,mean_requested_or_entry:sum(entry.map(t=>t>=0&&t<=n?t:n))/N}})};
 }
 return {schema:"kernel-comp-27/v1",scope:"offline finite calibrated transition abstraction",N,widths,depths,modes,
 families:prev.families.map(f=>{
  const F=Array.from({length:N},(_,x)=>clamp(fns[f.name](x)));
  const oracle=certify(F.map(y=>[y]),F);
  const runs=f.runs.filter(r=>r.budget===32).map(r=>{
   const G=F.map((_,x)=>clamp(Math.floor((2*(r.slope_num*x+r.intercept_num)+r.denominator)/(2*r.denominator))));
   const err=F.map((y,x)=>y-G[x]);check(Math.max(...err.map(Math.abs))===r.epsilon,"model mismatch");
   const cells=[];
   for(const width of widths)for(const mode of modes){
    const buckets=[];
    for(let x=0;x<N;x+=width){const e=err.slice(x,x+width),lo=Math.min(...e),hi=Math.max(...e),radius=Math.max(Math.abs(lo),Math.abs(hi));buckets.push(mode==="signed"?[lo,hi]:[-radius,radius])}
    const adj=G.map((y,x)=>{const [lo,hi]=buckets[Math.floor(x/width)],a=clamp(y+lo),b=clamp(y+hi);return Array.from({length:b-a+1},(_,i)=>a+i)});
    check(F.every((y,x)=>adj[x].includes(y)),"calibration contract");
    const c=certify(adj,F);
    check(c.entry.every((t,x)=>t<0||(oracle.entry[x]>=0&&t>=oracle.entry[x]&&c.labels[x]===oracle.labels[x])),"oracle dominance");
    if(width===1&&mode==="signed")check(c.entry.every((t,x)=>t===oracle.entry[x]),"exact abstraction limit");
    cells.push({width,mode,buckets,logical_metadata_bits:buckets.length*(mode==="signed"?18:8),verified_calibration_labels:N,edges:sum(adj.map(a=>a.length)),...c});
   }
   return {seed:r.seed,epsilon:r.epsilon,cells};
  });
  const means=[];
  for(const width of widths)for(const mode of modes){
   const cs=runs.map(r=>r.cells.find(c=>c.width===width&&c.mode===mode));
   for(const n of depths){const rs=cs.map(c=>c.results.find(r=>r.depth===n)),accepted=sum(rs.map(r=>r.accepted));
    means.push({width,mode,depth:n,accepted,roots:N*rs.length,coverage:accepted/(N*rs.length),mean_entry:accepted?sum(rs.map(r=>(r.mean_entry??0)*r.accepted))/accepted:null,mean_requested_or_entry:sum(rs.map(r=>r.mean_requested_or_entry))/rs.length,metadata_bits:cs[0].logical_metadata_bits})
   }
  }
  return {name:f.name,oracle,runs,means};
 })};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const prev=JSON.parse(readFileSync(new URL("./summary_25.json",import.meta.url),"utf8"));const full=kernelComp27(prev);const r=process.argv.includes("--full")?full:({...full,families:full.families.map(f=>({...f,oracle:((({entry,labels,...o})=>o)(f.oracle)),runs:f.runs.map(run=>({...run,cells:run.cells.map(({entry,labels,...c})=>c)}))}))});if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.families.map(f=>({name:f.name,means:f.means.filter(m=>m.depth===256)})),null,2));}
