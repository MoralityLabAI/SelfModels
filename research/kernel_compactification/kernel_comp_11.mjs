// KC11: bounded subset-sum policy audit. Gold claims must be independently checked in Lean.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp11(){
 const sizes=[8,10,12],seeds=[11,29,47,71,101,131],caps=[64,256],methods=["gold","cheap","premium"],popSize=1024,maxNoisy=1024,block=16,alpha=.05,streams=8,limit=Math.log(streams/alpha);
 const check=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),lf=[0],cache=new Map();
 for(let i=1;i<=maxNoisy+Math.max(...caps);i++)lf.push(lf.at(-1)+Math.log(i));
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function exact(w,t){const v=new Uint8Array(t+1);v[0]=1;for(const a of w)for(let j=t;j>=a;j--)v[j]|=v[j-a];return v[t]}
 function beam(w,t,k,tol){
  let sums=[0];for(const a of w){const v=Array.from(new Set([...sums,...sums.map(x=>x+a)])).filter(x=>x<=t+tol);v.sort((x,y)=>Math.abs(x-t)-Math.abs(y-t)||x-y);sums=v.slice(0,k)}return +(sums.some(x=>Math.abs(x-t)<=tol))
 }
 function teacher(task,m){return m==="cheap"?beam(task.w,task.t,32,1):beam(task.w.slice().sort((a,b)=>b-a),task.t,64,0)}
 function cs(k,n){
  if(!n)return [0,1];const key=n+","+k;if(cache.has(key))return cache.get(key);
  const c=-Math.log(n+1)-(lf[n]-lf[k]-lf[n-k]),e=p=>c-(k?k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);
  const p=k/n;let lo=0,hi=1;
  if(k){let a=0,b=p;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lo=a}
  if(k<n){let a=p,b=1;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}hi=b}
  const x=[lo,hi];cache.set(key,x);return x
 }
 const empty=()=>({k:0,n:0,lo:0,hi:1}),add=(s,k,n)=>{const [lo,hi]=cs(s.k+k,s.n+n);return {k:s.k+k,n:s.n+n,lo:Math.max(s.lo,lo),hi:Math.min(s.hi,hi)}};
 const variance=p=>Math.max(.001,p*(1-p)),rate=s=>(s.k+.5)/(s.n+1);
 function make(n){
  const r=rng(98765+n),tasks=[],buckets=[[],[]],seen=new Set();let errors=[0,0],goods=[0,0],teacherErrors=[0,0];
  while(tasks.length<popSize){
   const w=Array.from({length:n},()=>5+Math.floor(r()*96)),t=1+Math.floor(r()*(sum(w)-1));
   const key=w.slice().sort((a,b)=>a-b).join(",")+":"+t;if(seen.has(key))continue;seen.add(key);
   const y=exact(w,t),base=beam(w,t,4,2),candidate=beam(w.slice().reverse(),t,16,1),d=base===candidate?-1:base===1?0:1,id=tasks.length;
   const task={id,w,t,y,base,candidate,d};tasks.push(task);
   errors[0]+=+(base!==y);errors[1]+=+(candidate!==y);
   if(d>=0){buckets[d].push(id);goods[d]+=+(candidate===y);for(const [i,m] of ["cheap","premium"].entries())teacherErrors[i]+=+(teacher(task,m)!==y)}
  }
  const masses=buckets.map(b=>b.length/popSize),gain=(errors[0]-errors[1])/popSize/2;
  check(Math.abs(gain-sum(masses.map((m,j)=>m*(goods[j]/buckets[j].length-.5))))<1e-12,"gain identity");
  return {n,tasks,buckets,masses,goods,errors,teacherErrors,gain}
 }
 function run(f,seed,cap,method){
  const rs=[rng(seed+1000003*f.n),rng(seed+2000003*f.n)],m=f.masses,off=.5;
  let gold=[empty(),empty()],q=[empty(),empty()],plus=[empty(),empty()],minus=[empty(),empty()];
  const trace=[],gc=[0,0],nc=[0,0];let first=null,covered=true,closed=false,checks=0,assist=0;
  function assess(){
   let lo=0,hi=0,valid=true,tightened=false;
   for(let j=0;j<2;j++){
    let a=gold[j].lo,b=gold[j].hi;
    if(method!=="gold"){
     const l=Math.max(0,q[j].lo+plus[j].lo-minus[j].hi-1e-12),h=Math.min(1,q[j].hi+plus[j].hi-minus[j].lo+1e-12);
     if(l>a||h<b)tightened=true;a=Math.max(a,l);b=Math.min(b,h)
    }
    if(a>b)valid=false;lo+=m[j]*(a-off);hi+=m[j]*(b-off)
   }
   if(!valid){closed=true;lo=-1;hi=1}
   checks++;covered&&=valid&&lo<=f.gain+1e-10&&hi>=f.gain-1e-10;if(tightened)assist++;
   if(!closed&&!first&&(lo>0||hi<0))first={decision:lo>0?"promote":"reject",gold:sum(gc),noisy:sum(nc),lo,hi,assisted:tightened};
   return {lo,hi,width:hi-lo}
  }
  function batch(j,type,n){
   let kg=0,kq=0,kp=0,km=0;
   for(let i=0;i<n;i++){
    const ids=f.buckets[j],id=ids[Math.floor(rs[j]()*ids.length)],task=f.tasks[id];
    // Public selection sees only the stratum and the sampled task ID.
    // Gold DP label is returned only for gold queries; all such labels
    // must replay through Lean before any certificate is accepted.
    const t=method==="gold"?null:teacher(task,method),z=t===null?null:+(t===task.candidate);
    if(type==="gold"){
     const y=exact(task.w,task.t),g=+(y===task.candidate);
     check(y===task.y,"DP oracle changed");kg+=g;gc[j]++;
     if(z!==null){kp+=g*(1-z);km+=(1-g)*z}
    }else nc[j]++;
    if(z!==null)kq+=z;
    trace.push({id,j,type,teacher:method==="gold"?null:method,prediction:t,claimed_gold:type==="gold"?task.y:null})
   }
   if(method!=="gold")q[j]=add(q[j],kq,n);
   if(type==="gold"){gold[j]=add(gold[j],kg,n);if(method!=="gold"){plus[j]=add(plus[j],kp,n);minus[j]=add(minus[j],km,n)}}
   assess()
  }
  assess();
  for(let j=0;j<2&&!first&&!closed;j++)batch(j,"gold",Math.min(8,cap-sum(gc)));
  if(method!=="gold")for(let j=0;j<2&&!first&&!closed;j++)batch(j,"noisy",16);
  while(!first&&!closed){
   const options=[];
   for(let j=0;j<2;j++){
    const ng=gc[j],nq=ng+nc[j],dg=variance(rate(gold[j])),n=Math.min(block,cap-sum(gc));
    const red=(v,k,d)=>v*(1/(k+1)-1/(k+d+1));
    if(n>0){
     let score=red(dg,ng,n);
     if(method!=="gold"){const a=rate(plus[j]),b=rate(minus[j]);score=Math.max(.6*score,red(variance(rate(q[j])),nq,n)+red(Math.max(.001,a+b-(a-b)**2),ng,n))}
     options.push({j,type:"gold",n,score:m[j]**2*score/(n*(method==="gold"?30:30+(method==="cheap"?1:3)))})
    }
    if(method!=="gold"){
     const k=Math.min(block,maxNoisy-sum(nc));if(k>0)options.push({j,type:"noisy",n:k,score:m[j]**2*red(variance(rate(q[j])),nq,k)/(k*(method==="cheap"?1:3))})
    }
   }
   if(!options.length)break;
   const best=options.reduce((a,b)=>b.score>a.score+1e-20?b:a);batch(best.j,best.type,best.n)
  }
  const b=assess();check(trace.length===sum(gc)+sum(nc)&&sum(gc)<=cap&&sum(nc)<=maxNoisy,"query budget");
  return {seed,cap,method,first,correct:first?.decision===(f.gain>0?"promote":"reject"),wrong:!!first&&first.decision!==(f.gain>0?"promote":"reject"),covered,closed,checks,assist,gold:sum(gc),noisy:sum(nc),lo:b.lo,hi:b.hi,width:b.width,trace}
 }
 const families=sizes.map(n=>{
  const f=make(n),roots=[];
  for(const seed of seeds)for(const cap of caps)for(const method of methods)roots.push(run(f,seed,cap,method));
  const cells=[];
  for(const cap of caps)for(const method of methods){
   const r=roots.filter(x=>x.cap===cap&&x.method===method),good=r.filter(x=>x.correct),avg=fn=>sum(r.map(fn))/r.length;
   cells.push({cap,method,correct:good.length,wrong:r.filter(x=>x.wrong).length,undecided:r.filter(x=>!x.first).length,coverage_failures:r.filter(x=>!x.covered).length,closed:r.filter(x=>x.closed).length,assisted_certificates:r.filter(x=>x.first?.assisted).length,mean_gold:avg(x=>x.gold),mean_noisy:avg(x=>x.noisy),mean_width:avg(x=>x.width),gold_calls:sum(r.map(x=>x.gold)),noisy_calls:sum(r.map(x=>x.noisy)),unique_gold_ids:new Set(r.flatMap(x=>x.trace.filter(t=>t.type==="gold").map(t=>t.id))).size})
  }
  return {n,population:popSize,disagreement_counts:f.buckets.map(b=>b.length),beneficial_counts:f.goods,base_errors:f.errors[0],candidate_errors:f.errors[1],teacher_errors_on_disagreement:f.teacherErrors,normalized_gain:f.gain,cells,tasks:f.tasks,roots}
 });
 return {schema:"kernel-comp-11/v1",scope:"bounded subset sum audit; DP claims pending independent Lean replay",seeds,caps,methods,pop_size:popSize,alpha,confidence_streams:streams,planning_gold_price:30,planning_teacher_prices:[1,3],max_noisy:maxNoisy,block,families}
}
export function manifest11(r){return {...r,families:r.families.map(({tasks,roots,...f})=>f)}}
// Pure teacher and DP replay implementations for CPU measurement.
export function exact(w,t){const v=new Uint8Array(t+1);v[0]=1;for(const a of w)for(let j=t;j>=a;j--)v[j]|=v[j-a];return v[t]}
function beam(w,t,k,tol){let sums=[0];for(const a of w){const v=Array.from(new Set([...sums,...sums.map(x=>x+a)])).filter(x=>x<=t+tol);v.sort((x,y)=>Math.abs(x-t)-Math.abs(y-t)||x-y);sums=v.slice(0,k)}return +(sums.some(x=>Math.abs(x-t)<=tol))}
export function predict(task,m){return m==="cheap"?beam(task.w,task.t,32,1):beam(task.w.slice().sort((a,b)=>b-a),task.t,64,0)}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp11();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(manifest11(full))+"\n");if(process.argv[3])writeFileSync(process.argv[3],JSON.stringify(full)+"\n");console.log(JSON.stringify(manifest11(full),null,2));}
