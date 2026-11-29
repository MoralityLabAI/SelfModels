// Controlled two-direction audit stress test, independent of learned policy pairs.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function twoDirectionStress(){
 const scenarios=[
  {name:"balanced-gain",m:[.14,.14],g:[.80,.60],c:1},
  {name:"unequal-mass",m:[.24,.025],g:[.95,.52],c:1},
  {name:"opposed-effects",m:[.10,.12],g:[.90,.05],c:1},
  {name:"rare-direction",m:[.20,.004],g:[.63,.92],c:1},
  {name:"asymmetric-loss",m:[.12,.035],g:[.65,.80],c:2}
 ];
 const seeds=Array.from({length:64},(_,i)=>71237+100003*i),methods=["uniform","mass-proportional","balanced","adaptive-neyman"],looks=[8,16,32,64,128,256],N=8192,limit=Math.log(80),sum=a=>a.reduce((s,x)=>s+x,0),check=(b,m)=>{if(!b)throw Error(m)};
 const logFact=[0],cache=new Map();
 for(let i=1;i<=N;i++)logFact.push(logFact.at(-1)+Math.log(i));
 function cs(k,n){if(!n)return [0,1];const key=n+","+k;if(cache.has(key))return cache.get(key);const constant=-Math.log(n+1)-(logFact[n]-logFact[k]-logFact[n-k]),e=p=>constant-(k?k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);const p=k/n;let lo=0,hi=1;if(k){let a=0,b=p;for(let i=0;i<42;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lo=a}if(k<n){let a=p,b=1;for(let i=0;i<42;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}hi=b}check(lo<=p&&hi>=p,"inversion");const v=[lo,hi];cache.set(key,v);return v}
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}}
 function run(s){
  const offset=[1/(s.c+1),s.c/(s.c+1)],gain=sum(s.m.map((m,j)=>m*(s.g[j]-offset[j]))),sigma=s.m.map((m,j)=>m*Math.sqrt(s.g[j]*(1-s.g[j]))),ideal=sigma.map(x=>x/sum(sigma)),roots=[];
  const direction=u=>u<s.m[0]?0:u<s.m[0]+s.m[1]?1:-1;
  for(const seed of seeds){
   const rm=rng(seed),rp=rng(seed+1000003),rl=rng(seed+2000003),counts=[0,0],mass=[],pool=[],labels=[],buckets=[[],[]];
   for(let i=0;i<N;i++){const j=direction(rm());if(j>=0)counts[j]++;if((i+1)%32===0)mass.push(counts.slice());const d=direction(rp());pool.push(d);labels.push(d>=0?+(rl()<s.g[d]):0);if(d>=0)buckets[d].push(i)}
   const arms=[];
   for(const method of methods){
    const rr=rng(seed+3000001),ns=[0,0],ks=[0,0],cursor=[0,0],used=new Set(),snapshots=[];let u=0,first=null,covered=true,fallback=0;
    function uniform(){while(used.has(u))u++;check(u<N,"pool exhausted");return u++}
    for(let n=1;n<=256;n++){
     const m=mass[n-1],mn=32*n;
     for(let j=0;j<2;j++)while(cursor[j]<buckets[j].length&&used.has(buckets[j][cursor[j]]))cursor[j]++;
     const av=[0,1].filter(j=>cursor[j]<buckets[j].length);let i;
     if(method==="uniform"||!av.length){if(method!=="uniform")fallback++;i=uniform()}
     else{let j=av[0];if(av.length===2){if(method==="mass-proportional")j=+(rr()>=(m[0]+1)/(sum(m)+2));if(method==="balanced")j=+(ns[1]<ns[0]);if(method==="adaptive-neyman"){const score=q=>{const a=(m[q]+.5)/(mn+1),b=(ks[q]+.5)/(ns[q]+1);return a*a*b*(1-b)/((ns[q]+1)*(ns[q]+2))};j=+(score(1)>score(0)+1e-20)}}i=buckets[j][cursor[j]++]}
     check(!used.has(i),"duplicate");used.add(i);const j=pool[i];if(j>=0){ns[j]++;ks[j]+=labels[i]}
     const mb=m.map(k=>cs(k,mn)),gb=ks.map((k,j)=>cs(k,ns[j]));
     const lcb=sum(mb.map(([lo,hi],j)=>{const d=gb[j][0]-offset[j];return (d>=0?lo:hi)*d})),ucb=sum(mb.map(([lo,hi],j)=>{const d=gb[j][1]-offset[j];return (d>=0?hi:lo)*d}));
     if(lcb>0&&first===null)first=n;covered&&=lcb<=gain+1e-12&&ucb>=gain-1e-12;
     if(looks.includes(n))snapshots.push({n,counts:ns.slice(),lcb,ucb,width:ucb-lcb,fallback,estimated_conditional_variance:sum(ns.map((k,j)=>k?sigma[j]**2/k:0)),both_observed:ns.every(k=>k>0)});
    }
    arms.push({method,first,covered,false_promotion:first!==null&&gain<=0,snapshots});
   }roots.push({seed,available:buckets.map(b=>b.length),arms});
  }
  const means=methods.map(method=>{const rs=roots.map(r=>r.arms.find(a=>a.method===method)),avg=(xs)=>sum(xs)/xs.length;return {method,ever:rs.filter(a=>a.first!==null).length,false_promotions:rs.filter(a=>a.false_promotion).length,coverage_failures:rs.filter(a=>!a.covered).length,mean_first:rs.some(a=>a.first!==null)?avg(rs.filter(a=>a.first!==null).map(a=>a.first)):null,looks:looks.map(n=>{const xs=rs.map(a=>a.snapshots.find(s=>s.n===n));return {n,promoted_by_n:rs.filter(a=>a.first!==null&&a.first<=n).length,mean_width:avg(xs.map(s=>s.width)),mean_counts:[0,1].map(j=>avg(xs.map(s=>s.counts[j]))),mean_fallback:avg(xs.map(s=>s.fallback)),mean_conditional_variance_if_both:xs.every(s=>s.both_observed)?avg(xs.map(s=>s.estimated_conditional_variance)):null}})}})
  return {...s,gain,ideal_neyman_fractions:ideal,means,roots:roots.map(r=>({seed:r.seed,available:r.available,arms:r.arms.map(a=>({method:a.method,first:a.first,covered:a.covered,false_promotion:a.false_promotion,final:a.snapshots.at(-1)}))}))};
 }
 return {schema:"kernel-comp-06-two-direction/v1",scope:"controlled synthetic Bernoulli strata, separate from learned policy pairs",seeds,methods,looks,mass_per_label:32,audit_pool:N,scenarios:scenarios.map(run)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=twoDirectionStress();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.scenarios.map(s=>({name:s.name,gain:s.gain,means:s.means})),null,2));}
