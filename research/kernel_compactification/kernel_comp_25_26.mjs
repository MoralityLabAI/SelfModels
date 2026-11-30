// KC25-26: approximate recurrence certificates and exact robust switched invariants.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp25(){
 const N=256,D=8,thresholds=[64,128,192],seeds=[20271,70001,130003,190027],budgets=[8,32],depths=[16,64,256,1024];
 const families=[
 {name:"fast-interior",a:4,f:x=>Math.floor((4*x+4*176)/8),trainMax:255},
 {name:"slow-interior",a:7,f:x=>Math.floor((7*x+176)/8),trainMax:255},
 {name:"alternating",a:4,f:x=>Math.floor((-4*x+12*160)/8),trainMax:255},
 {name:"threshold-near",a:4,f:x=>Math.floor((4*x+4*129)/8),trainMax:255},
 {name:"drifting",a:8,f:x=>x+1,trainMax:255},
 {name:"extrapolation-shift",a:4,f:x=>x<=95?Math.floor(x/2)+110:Math.floor(x/4)+134,trainMax:95}
 ];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),clamp=x=>Math.max(0,Math.min(N-1,x)),obs=x=>thresholds.filter(t=>x>=t).length;
 const rng=seed=>{let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}};
 const ceilDiv=(n,d)=>Math.floor((n+d-1)/d);
 function fit(F,seed,budget,max){
  const r=rng(seed),xs=Array.from({length:budget},()=>Math.floor(r()*(max+1))),ys=xs.map(x=>F[x]),n=xs.length,sx=sum(xs),sy=sum(ys),sxx=sum(xs.map(x=>x*x)),sxy=sum(xs.map((x,i)=>x*ys[i])),den=n*sxx-sx*sx;
  check(den>0,"degenerate fit");
  // Use exact integer sufficient statistics and rational coefficients.
  const slope=n*sxy-sx*sy,intercept=sy*den-slope*sx,scale=n*den;
  const G=Array.from({length:N},(_,x)=>clamp(Math.floor((2*(slope*n*x+intercept)+scale)/(2*scale))));
  const epsilon=Math.max(...F.map((y,x)=>Math.abs(y-G[x]))),empirical=Math.max(...xs.map(x=>Math.abs(F[x]-G[x])));
  return {xs,slope_num:slope*n,intercept_num:intercept,denominator:scale,G,epsilon,empirical};
 }
 function campaign(f){
  const F=Array.from({length:N},(_,x)=>clamp(f.f(x)));
  let slack=0,contractChecks=0;
  for(let x=0;x<N;x++)for(let y=0;y<N;y++){slack=Math.max(slack,D*Math.abs(F[x]-F[y])-f.a*Math.abs(x-y));contractChecks++}
  const traces=F.map((_,x)=>{let z=x,arr=[z];for(let n=1;n<=depths.at(-1)+N;n++){z=F[z];arr.push(z)}return arr});
  // True finite-domain dynamics: check future observation for N+1 steps
  // after any depth (determinism guarantees a repeat in a domain of N).
  function truthStable(x,t,label){for(let k=t;k<=t+N;k++)if(obs(traces[x][k])!==label)return false;return true}
  function run(seed,budget){
   const m=fit(F,seed,budget,f.trainMax),G=m.G;
   const policies=["naive-2","naive-4","model-fixed","certified","empirical-bound","oracle"];
   const rs=[];
   for(const depth of depths){
    const stats=Object.fromEntries(policies.map(p=>[p,{halts:0,wrong_at_depth:0,wrong_future:0,halting_passes:0,approximate_passes:0,exact_fallback_passes:0,first_wrong:null}]));
    for(let x=0;x<N;x++){
     let z=x,e=0,ee=0,last=obs(z),stable=0;
     const halt=new Map();
     function accept(p,t,label,radius=null){
      if(halt.has(p))return;
      halt.set(p,{t,label,radius});
     }
     function cert(p,t,eps,err){
      if(f.a>=D)return;
      const res=Math.abs(G[z]-z),R=Math.max(err,ceilDiv(slack+D*(eps+res),D-f.a));
      check(f.a*R+slack+D*(eps+res)<=D*R,"budget invariant");
      const lo=clamp(z-R),hi=clamp(z+R);
      if(obs(lo)===obs(hi))accept(p,t,obs(z),R);
     }
     for(let t=0;t<=depth;t++){
      check(Math.abs(traces[x][t]-z)<=e,"global error bound");
      cert("certified",t,m.epsilon,e);cert("empirical-bound",t,m.empirical,ee);
      if(t>=2&&stable>=2)accept("naive-2",t,obs(z));
      if(t>=4&&stable>=4)accept("naive-4",t,obs(z));
      if(G[z]===z)accept("model-fixed",t,obs(z));
      if(!halt.has("oracle")&&truthStable(x,t,obs(traces[x][t])))accept("oracle",t,obs(traces[x][t]));
      if(halt.size===policies.length||t===depth)break;
      z=G[z];const o=obs(z);stable=o===last?stable+1:0;last=o;
      e=ceilDiv(f.a*e+slack,D)+m.epsilon;ee=ceilDiv(f.a*ee+slack,D)+m.empirical;
     }
     for(const p of policies){const s=stats[p],h=halt.get(p);
      if(!h){if(p!=="oracle")s.approximate_passes+=depth;s.exact_fallback_passes+=depth;continue}
      s.halts++;s.halting_passes+=h.t;if(p!=="oracle")s.approximate_passes+=h.t;
      const wrong=h.label!==obs(traces[x][depth]),future=!truthStable(x,h.t,h.label);
      s.wrong_at_depth+=+wrong;s.wrong_future+=+future;
      if((wrong||future)&&s.first_wrong===null)s.first_wrong={x,depth,t:h.t,predicted:h.label,expected:obs(traces[x][depth]),radius:h.radius};
      if(p==="certified")check(!wrong&&!future,"certified halt unsafe");
     }
    }
    rs.push({depth,policies:Object.entries(stats).map(([policy,s])=>({policy,...s,coverage:s.halts/N,mean_halt_if_accepted:s.halts?s.halting_passes/s.halts:null,mean_approximate_passes:s.approximate_passes/N,mean_exact_fallback_passes:s.exact_fallback_passes/N,mean_total_passes:(s.approximate_passes+s.exact_fallback_passes)/N}))});
   }
   return {seed,budget,train_unique:new Set(m.xs).size,slope_num:m.slope_num,intercept_num:m.intercept_num,denominator:m.denominator,epsilon:m.epsilon,empirical_epsilon:m.empirical,results:rs}
  }
  const runs=[];for(const b of budgets)for(const s of seeds)runs.push(run(s,b));
  const means=[];
  for(const b of budgets)for(const depth of depths)for(const p of ["naive-2","naive-4","model-fixed","certified","empirical-bound","oracle"]){
   const a=runs.filter(r=>r.budget===b).map(r=>r.results.find(x=>x.depth===depth).policies.find(x=>x.policy===p)),halts=sum(a.map(x=>x.halts));
   means.push({budget:b,depth,policy:p,roots:N*a.length,halts,wrong_at_depth:sum(a.map(x=>x.wrong_at_depth)),wrong_future:sum(a.map(x=>x.wrong_future)),coverage:halts/(N*a.length),mean_halt:halts?sum(a.map(x=>x.halting_passes))/halts:null,mean_total_passes:sum(a.map(x=>x.mean_total_passes))/a.length,mean_approximate_passes:sum(a.map(x=>x.mean_approximate_passes))/a.length,mean_exact_fallback_passes:sum(a.map(x=>x.mean_exact_fallback_passes))/a.length});
  }
  return {name:f.name,a:f.a,scale:D,slack,contractChecks,training_max:f.trainMax,runs,means}
 }
 const output = {schema:"kernel-comp-25/v1",scope:"offline approximate scalar mathematical recurrence",N,D,thresholds,seeds,budgets,depths,families:families.map(campaign)};
 const sanitizeOracle = function sanitizeOracle(output){
 for(const f of output.families){
  for(const run of f.runs)for(const v of run.results)for(const p of v.policies)if(p.policy==="oracle"){
   for(const k of ["approximate_passes","exact_fallback_passes","mean_approximate_passes","mean_exact_fallback_passes","mean_total_passes"])p[k]=null;
  }
  for(const p of f.means)if(p.policy==="oracle")for(const k of ["mean_approximate_passes","mean_exact_fallback_passes","mean_total_passes"])p[k]=null;
 }
 return output;
};
 return sanitizeOracle(output)
}
export function kernelComp26(){
 const N=256,clamp=x=>Math.max(0,Math.min(N-1,x)),check=(b,m)=>{if(!b)throw Error(m)};
 const families=[
  {name:"aligned-attractors",actions:[x=>Math.floor((x+176)/2),x=>Math.floor((3*x+168)/4),x=>Math.floor((-x+3*180)/2)]},
  {name:"conflicting-attractors",actions:[x=>Math.floor((x+80)/2),x=>Math.floor((x+176)/2),x=>Math.floor((x+224)/2)]},
  {name:"slow-drift",actions:[x=>x,x=>x+1,x=>x-1]},
  {name:"piecewise-absorption",actions:[x=>x,x=>x<96?x+1:x<160?Math.min(x+1,144):x-1,x=>x<96?Math.max(0,x-1):x<160?Math.max(x-1,136):x+1]},
  {name:"boolean-switching",actions:[x=>x|(x<<1),x=>x^(x<<1),x=>x&(x<<1)],mask:true}
 ];
 const policies=[{name:"bins",o:x=>Math.floor(x/64)},{name:"high",o:x=>x>=128?1:0},{name:"low-bit",o:x=>x&1}];
 function analyze(adj,o){
  const back=Array.from({length:N},()=>[]),dist=new Int32Array(N),next=new Int32Array(N),act=new Int32Array(N);dist.fill(-1);next.fill(-1);act.fill(-1);
  const q=[];let edges=0,oneStepBad=0;
  for(let x=0;x<N;x++){
   for(const [a,ys] of adj[x].entries())for(const y of ys){
    edges++;back[y].push([x,a]);
    if(o(y)!==o(x)&&dist[x]===-1){dist[x]=1;next[x]=y;act[x]=a;q.push(x);oneStepBad++}
   }
  }
  for(let i=0;i<q.length;i++){const y=q[i];for(const [x,a] of back[y])if(dist[x]===-1&&o(x)===o(y)){dist[x]=dist[y]+1;next[x]=y;act[x]=a;q.push(x)}}
  let maxDepth=0,witnessChecks=0,safe=0,firstDelayed=null;
  const histogram={};
  for(let x=0;x<N;x++){
   if(dist[x]<0){safe++;for(const ys of adj[x])for(const y of ys)check(o(x)===o(y)&&dist[y]<0,"closure");continue}
   maxDepth=Math.max(maxDepth,dist[x]);histogram[dist[x]]=(histogram[dist[x]]??0)+1;
   let y=x;const path=[x],actions=[];
   for(let k=0;k<dist[x];k++){const a=act[y],z=next[y];check(a>=0&&adj[y][a].includes(z),"witness edge");if(k+1<dist[x])check(o(z)===o(x),"early mismatch");actions.push(a);path.push(z);y=z;witnessChecks++}
   check(o(y)!==o(x),"bad distinguishing witness");
   if(dist[x]>4&&firstDelayed===null)firstDelayed={x,steps:dist[x],actions,path};
  }
  // Verify shortest failure depths by independent synchronous backward recurrence.
  let old=Array(N).fill(true),rounds=0;
  while(true){const now=old.map((s,x)=>s&&adj[x].every(ys=>ys.every(y=>o(y)===o(x)&&old[y])));rounds++;
   check(now.every((v,x)=>v===(dist[x]<0||dist[x]>rounds)),"minimal depth cross-check");
   if(now.every((v,x)=>v===old[x]))break;old=now;check(rounds<=N+1,"fixed point");
  }
  return {safe,one_step_safe:N-oneStepBad,four_step_safe:Array.from(dist).filter(x=>x<0||x>4).length,one_step_false:N-oneStepBad-safe,four_step_false:Array.from(dist).filter(x=>x>4).length,max_failure_depth:maxDepth,edges,witnessChecks,rounds,histogram,firstDelayed,safe_states:Array.from(dist,(d,x)=>d<0?x:-1).filter(x=>x>=0),dist:Array.from(dist)}
 }
 return {schema:"kernel-comp-26/v1",scope:"offline switched finite mathematical dynamics",N,families:families.map(f=>{
  const F=Array.from({length:N},(_,x)=>f.actions.map(a=>f.mask?a(x)&255:clamp(a(x))));
  const approx=F.map(row=>row.map(y=>clamp(Math.round(y/4)*4)));
  const eps=f.actions.map((_,a)=>Math.max(...F.map((r,x)=>Math.abs(r[a]-approx[x][a]))));
  const adj=F.map(row=>row.map(y=>[y]));
  const robust=approx.map(row=>row.map((y,a)=>Array.from({length:clamp(y+eps[a])-clamp(y-eps[a])+1},(_,i)=>clamp(y-eps[a])+i)));
  check(F.every((r,x)=>r.every((y,a)=>robust[x][a].includes(y))),"envelope missing true edge");
  return {name:f.name,actions:f.actions.length,epsilon:eps,policies:policies.map(p=>{
   const exact=analyze(adj,p.o),uncertain=analyze(robust,p.o);
   check(uncertain.safe_states.every(x=>exact.dist[x]<0),"robust false admission");
   return {name:p.name,exact,robust:uncertain,robust_coverage_loss:exact.safe-uncertain.safe}
  })}
 })}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const a=kernelComp25(),b=kernelComp26();
 if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(a)+"\n");
 if(process.argv[3])writeFileSync(process.argv[3],JSON.stringify(b)+"\n");
 console.log(JSON.stringify({kc25:a.families.map(f=>({name:f.name,means:f.means.filter(m=>m.budget===32&&m.depth===256)})),kc26:b.families.map(f=>({name:f.name,policies:f.policies.map(p=>({name:p.name,exact:p.exact.safe,robust:p.robust.safe,one_step_false:p.exact.one_step_false,four_step_false:p.exact.four_step_false}))}))},null,2));
}
