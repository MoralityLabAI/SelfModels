// KC24: exact functional graphs, policy periods and skip verification.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp24(){
 const widths=[8,12,16],depths=[31,32,127,128,1023,1024,4095,4096,4097],families=[
  {name:"affine-xor",p:["xorL1"]},{name:"union-expansion",p:["orL1"]},{name:"intersection-expansion",p:["andL1"]},
  {name:"union-commutation",p:["orL1","orL2"]},{name:"mixed-nonlinear",p:["orL1","xorR2","andL1"]},{name:"rotation",p:["rotL2"]}
 ];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
 function gcd(a,b){while(b)[a,b]=[b,a%b];return a}
 const lcm=(a,b)=>a/gcd(a,b)*b;
 function minPeriod(a){const n=a.length,pi=new Int32Array(n);for(let i=1;i<n;i++){let j=pi[i-1];while(j&&a[i]!==a[j])j=pi[j-1];if(a[i]===a[j])j++;pi[i]=j}const p=n-pi[n-1];return n%p===0?p:n}
 function domain(w){
  const N=2**w,M=N-1,policies=[{name:"full",mask:M},{name:"low",mask:1},{name:"high",mask:1<<(w-1)},{name:"endpoints",mask:1|(1<<(w-1))}];
  const apply=(x,op)=>{switch(op){case "xorL1":return(x^(x<<1))&M;case "xorR2":return(x^(x>>>2))&M;case "orL1":return(x|(x<<1))&M;case "orL2":return(x|(x<<2))&M;case "andL1":return(x&(x<<1))&M;case "rotL2":return((x<<2)|(x>>>(w-2)))&M;default:throw Error(op)}};
  return {width:w,universe:N,families:families.map(f=>{
   const F=Uint32Array.from({length:N},(_,x)=>f.p.reduce(apply,x)),indeg=new Uint32Array(N);
   for(const y of F)indeg[y]++;
   const peel=[];for(let x=0;x<N;x++)if(indeg[x]===0)peel.push(x);
   for(let i=0;i<peel.length;i++){const y=F[peel[i]];if(--indeg[y]===0)peel.push(y)}
   const mu=new Uint32Array(N),per=new Uint32Array(N),cycleId=new Int32Array(N);cycleId.fill(-1);const cycles=[];
   for(let x=0;x<N;x++)if(indeg[x]&&cycleId[x]===-1){const c=[];let y=x;do{check(indeg[y]>0&&cycleId[y]===-1,"cycle closure");cycleId[y]=cycles.length;c.push(y);y=F[y]}while(y!==x);for(const v of c)per[v]=c.length;cycles.push(c)}
   for(let i=peel.length-1;i>=0;i--){const x=peel[i],y=F[x];mu[x]=mu[y]+1;per[x]=per[y];cycleId[x]=cycleId[y]}
   check(peel.length+sum(cycles.map(c=>c.length))===N&&per.every(v=>v>0),"graph coverage");
   const J=[F];for(let k=1;k<=Math.ceil(Math.log2(Math.max(2*N,depths.at(-1))));k++){const p=J[k-1];J.push(Uint32Array.from(p,y=>p[y]))}
   function jump(x,n){for(let k=0;n;k++,n=Math.floor(n/2))if(n%2)x=J[k][x];return x}
   const cycleHistogram={};for(const c of cycles)cycleHistogram[c.length]=(cycleHistogram[c.length]??0)+1;
   const graph={cycles:cycles.length,cycle_states:N-peel.length,transient_states:peel.length,fixed_points:cycleHistogram[1]??0,cycle_histogram:cycleHistogram,max_transient:mu.reduce((a,b)=>Math.max(a,b),0),max_period:per.reduce((a,b)=>Math.max(a,b),0),global_period:cycles.reduce((a,c)=>lcm(a,BigInt(c.length)),1n).toString(),transition_evaluations:N};
   let edgeChecks=0;
   for(let x=0;x<N;x++){const y=F[x];check(cycleId[x]===cycleId[y]&&per[x]===per[y]&&(mu[x]===0?mu[y]===0:mu[x]===mu[y]+1),"graph edge");check(jump(x,mu[x])===jump(x,mu[x]+per[x]),"state cycle check");if(mu[x])check(jump(x,mu[x]-1)!==jump(x,mu[x]-1+per[x]),"nonminimal state tail");edgeChecks++}
   const results=policies.map(o=>{
    const obs=x=>x&o.mask,om=new Uint32Array(N),op=new Uint32Array(N);let global=1n;
    for(const c of cycles){const p=minPeriod(c.map(obs));check(c.every((x,i)=>obs(x)===obs(c[(i+p)%c.length])),"cycle word");for(const x of c)op[x]=p;global=lcm(global,BigInt(p))}
    for(let i=peel.length-1;i>=0;i--){const x=peel[i],y=F[x];op[x]=op[y];om[x]=om[y]>0?om[y]+1:obs(x)===obs(jump(x,op[x]))?0:1}
    let strict=0,tailStrict=0,periodStrict=0,example=null,checks=0,meanMu=0,meanP=0,globalMu=0,maxP=0;
    const rec=depths.map(depth=>({depth,baseline_passes:N*depth,retained_passes:0,state_retained_passes:0,strictly_shorter_than_state:0,max_retained:0,on_demand_state_discovery_passes:0,zero_pass_queries:0}));
    const reduce=(n,m,p)=>n<m?n:m+(n-m)%p;
    for(let x=0;x<N;x++){
     const m=om[x],p=op[x];check(p>0&&m<=mu[x]&&per[x]%p===0,"policy refinement");check(obs(jump(x,m))===obs(jump(x,m+p)),"policy cycle witness");if(m)check(obs(jump(x,m-1))!==obs(jump(x,m-1+p)),"nonminimal observation tail");
     if(m<mu[x]||p<per[x]){strict++;if(example===null)example={x,state_mu:mu[x],state_period:per[x],observation_mu:m,observation_period:p}}
     tailStrict+=+(m<mu[x]);periodStrict+=+(p<per[x]);meanMu+=m;meanP+=p;globalMu=Math.max(globalMu,m);maxP=Math.max(maxP,p);
     for(const a of rec){const n=a.depth,k=reduce(n,m,p),s=reduce(n,mu[x],per[x]);check(obs(jump(x,n))===obs(jump(x,k)),"skipped output mismatch");check(jump(x,n)===jump(x,s),"skipped state mismatch");checks++;a.retained_passes+=k;a.state_retained_passes+=s;a.strictly_shorter_than_state+=+(k<s);a.max_retained=Math.max(a.max_retained,k);a.on_demand_state_discovery_passes+=Math.min(n,mu[x]+per[x]);a.zero_pass_queries+=+(k===0)}
    }
    if(o.name==="full")check(strict===0&&global.toString()===graph.global_period,"full policy");
    return {...o,global_mu:globalMu,global_period:global.toString(),max_period:maxP,mean_mu:meanMu/N,mean_period:meanP/N,strict_states:strict,shorter_tail_states:tailStrict,shorter_period_states:periodStrict,strict_example:example,checks,depths:rec.map(a=>({...a,mean_retained:a.retained_passes/N,mean_state_retained:a.state_retained_passes/N,mean_on_demand_state_discovery:a.on_demand_state_discovery_passes/N,pass_reduction:1-a.retained_passes/a.baseline_passes,ideal_precompute_break_even_queries:a.retained_passes<a.baseline_passes?Math.ceil(N/(a.depth-a.retained_passes/N)):null}))};
   });
   const samples=Array.from(new Set([0,1,M,Math.floor(M*.675),1<<(w-1)])).map(x=>({x,mu:mu[x],period:per[x],reduced:depths.map(n=>{const k=n<mu[x]?n:mu[x]+(n-mu[x])%per[x];return {depth:n,k,y:jump(x,n),reduced_y:jump(x,k)}})}));
   check(F.every((y,x)=>y===f.p.reduce(apply,x)),"source table");
   return {...f,graph,edge_checks:edgeChecks,policies:results,samples};
  })};
 }
 return {schema:"kernel-comp-24/v1",scope:"offline exact autonomous finite mathematical recurrent dynamics",widths,depths,domains:widths.map(domain)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp24();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({width:d.width,families:d.families.map(f=>({name:f.name,graph:f.graph,policies:f.policies.map(p=>({name:p.name,mu:p.global_mu,period:p.global_period,strict:p.strict_states,depths:p.depths}))}))})),null,2));}
