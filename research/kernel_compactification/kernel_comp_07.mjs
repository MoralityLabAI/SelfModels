// KC07: controlled synthetic imperfect-teacher certificate optimization.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp07(){
 const scenarios=[
  {name:"balanced-gain",m:[.14,.14],g:[.80,.60],c:1,errors:[.12,.025]},
  {name:"unequal-mass",m:[.24,.025],g:[.95,.52],c:1,errors:[.20,.035]},
  {name:"rare-direction",m:[.20,.004],g:[.63,.92],c:1,errors:[.12,.025]},
  {name:"asymmetric-loss",m:[.12,.035],g:[.65,.80],c:2,errors:[.18,.04]},
  {name:"opposed-effects",m:[.10,.12],g:[.90,.05],c:1,errors:[.12,.025]},
  {name:"reversed-teacher-quality",m:[.24,.025],g:[.95,.52],c:1,errors:[.035,.18]}
 ];
 const seeds=Array.from({length:40},(_,i)=>63137+100003*i),budgets=[256,512,1024,1536,2048],N=8192,block=8,alpha=.05,limit=Math.log(8/alpha),price=[1,3],goldPrice=2;
 const methods=[
  {name:"balanced-cheap",teachers:[0],rule:"balanced"},
  {name:"neyman-cheap",teachers:[0],rule:"neyman"},
  {name:"balanced-premium",teachers:[1],rule:"balanced"},
  {name:"width-cheap",teachers:[0],rule:"width"},
  {name:"width-premium",teachers:[1],rule:"width"},
  {name:"width-mixed",teachers:[0,1],rule:"width"},
  {name:"lcb-mixed",teachers:[0,1],rule:"lcb"}
 ];
 const sum=a=>a.reduce((s,x)=>s+x,0),check=(b,m)=>{if(!b)throw Error(m)},logFact=[0],cache=new Map();
 for(let i=1;i<=N;i++)logFact.push(logFact.at(-1)+Math.log(i));
 function cs(k,n){
  if(n===0)return [0,1];
  const key=n+","+k;if(cache.has(key))return cache.get(key);
  const constant=-Math.log(n+1)-(logFact[n]-logFact[k]-logFact[n-k]);
  const e=p=>constant-(k?k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);
  const p=k/n;let lo=0,hi=1;
  if(k){let a=0,b=p;for(let i=0;i<40;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lo=a}
  if(k<n){let a=p,b=1;for(let i=0;i<40;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}hi=b}
  const out=[lo,hi];cache.set(key,out);return out
 }
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}}
 const empty=()=>({k:0,n:0,lo:0,hi:1});
 function extend(s,k,n){const [lo,hi]=cs(s.k+k,s.n+n);return {k:s.k+k,n:s.n+n,lo:Math.max(s.lo,lo),hi:Math.min(s.hi,hi)}}
 // q=e+(1-2e)g; invert the rectangle for q,e. When e may
 // reach 1/2, use a deliberately uninformative interval.
 function corrected(q,e){
  if(q.lo>q.hi||e.lo>e.hi)return null;
  if(e.hi>=.5)return [0,1];
  const x=[q.lo,q.hi].flatMap(p=>[e.lo,e.hi].map(t=>(p-t)/(1-2*t)));
  const lo=Math.max(0,Math.min(...x)-1e-12),hi=Math.min(1,Math.max(...x)+1e-12);
  return lo<=hi?[lo,hi]:null
 }
 function bounds(state,mb,offset,teachers){
  let lower=0,upper=0;const gs=[];
  for(let j=0;j<2;j++){
   let lo=0,hi=1;
   for(const t of teachers){
    const b=corrected(state.audit[j][t],state.gold[t]);if(!b)return {valid:false,lo:-1,hi:1,width:2,gs:[[0,1],[0,1]]};
    lo=Math.max(lo,b[0]);hi=Math.min(hi,b[1]);
   }
   if(lo>hi)return {valid:false,lo:-1,hi:1,width:2,gs:[[0,1],[0,1]]};
   gs.push([lo,hi]);const dl=lo-offset[j],du=hi-offset[j],[ml,mu]=mb[j];
   lower+=(dl>=0?ml:mu)*dl;upper+=(du>=0?mu:ml)*du;
  }
  return {valid:true,lo:lower,hi:upper,width:upper-lower,gs}
 }
 function streams(s,seed){
  const rm=rng(seed),rp=rng(seed+1000003),ry=rng(seed+2000003),rn=[rng(seed+3000017),rng(seed+4000037)],rg=[rng(seed+5000041),rng(seed+6000047)];
  const direction=u=>u<s.m[0]?0:u<s.m[0]+s.m[1]?1:-1;
  const counts=[0,0],pool=[[],[]],gold=[[],[]];
  for(let i=0;i<N;i++){
   const j=direction(rm());if(j>=0)counts[j]++;
   const d=direction(rp()),u=ry(),noise=rn.map(r=>r());
   if(d>=0){const y=+(u<s.g[d]);pool[d].push({responses:noise.map((v,t)=>y^+(v<s.errors[t]))})}
   for(let t=0;t<2;t++)gold[t].push(+(rg[t]()<s.errors[t]));
  }
  return {counts,poolSizes:pool.map(p=>p.length),reveal:(j,i,t)=>pool[j][i].responses[t],goldReveal:(t,i)=>gold[t][i]}
 }
 function run(s,seed,stream,method){
  const offset=[1/(s.c+1),s.c/(s.c+1)],gain=sum(s.m.map((m,j)=>m*(s.g[j]-offset[j]))),mb=stream.counts.map(k=>cs(k,N));
  let state={gold:[empty(),empty()],audit:[[empty(),empty()],[empty(),empty()]]};
  const pos=[0,0],costs={gold:0,audit:0},actions={gold:[0,0],audit:[[0,0],[0,0]]},snapshots=[];
  let spent=0,first=null,covered=true,failClosed=false,blocks=0,blocked=false;
  const cost=a=>a.type==="gold"?price[a.t]+goldPrice:price[a.t];
  const get=(st,a)=>a.type==="gold"?st.gold[a.t]:st.audit[a.j][a.t];
  function project(st,a,k,n){
   const v=extend(get(st,a),k,n);
   return a.type==="gold"?{gold:st.gold.map((x,t)=>t===a.t?v:x),audit:st.audit}:{gold:st.gold,audit:st.audit.map((x,j)=>j===a.j?x.map((z,t)=>t===a.t?v:z):x)}
  }
  function assess(){
   const b=bounds(state,mb,offset,method.teachers);
   failClosed||=!b.valid;
   covered&&=b.valid&&b.lo<=gain+1e-10&&b.hi>=gain-1e-10;
   if(!failClosed&&b.lo>0&&first===null)first={cost:spent,audit_labels:sum(actions.audit.flat()),gold_labels:sum(actions.gold),lower:b.lo};
   return b
  }
  const warm=[];
  for(const t of method.teachers)warm.push({type:"gold",t,n:16});
  for(const t of method.teachers)for(let j=0;j<2;j++)warm.push({type:"audit",t,j,n:block});
  function options(remaining){
   const out=[];
   for(const t of method.teachers){
    if(cost({type:"gold",t})*block<=remaining)out.push({type:"gold",t,n:block});
    for(let j=0;j<2;j++){
     const n=Math.min(block,stream.poolSizes[j]-pos[j]);if(n>0&&n*price[t]<=remaining)out.push({type:"audit",t,j,n});
    }
   }return out
  }
  function expectedScore(a,current){
   const st=get(state,a),p=(st.k+.5)/(st.n+1),n=a.n;
   let prob=(1-p)**n,score=0,probSum=0;
   for(let k=0;k<=n;k++){
    const b=bounds(project(state,a,k,n),mb,offset,method.teachers);
    // A contradictory future rectangle is not credited as an improvement.
    const value=b.valid?(method.rule==="lcb"?b.lo-current.lo:current.width-b.width):0;
    score+=prob*value;probSum+=prob;
    if(k<n)prob*=((n-k)/(k+1))*p/(1-p);
   }
   check(Math.abs(probSum-1)<1e-8,"binomial predictive mass");
   return score/(cost(a)*n)
  }
  function choose(remaining){
   while(warm.length){
    const a=warm[0];if(a.type==="audit")a.n=Math.min(a.n,stream.poolSizes[a.j]-pos[a.j]);
    if(a.n===0){warm.shift();continue}
    if(a.n*cost(a)>remaining)return null;
    return warm.shift()
   }
   const opts=options(remaining);if(!opts.length)return null;
   if(method.rule==="balanced"||method.rule==="neyman"){
    const gold=opts.find(a=>a.type==="gold");
    // fixed baseline spends approximately 25% of units on calibration.
    if(gold&&costs.gold<.25*(spent+1))return gold;
    const audits=opts.filter(a=>a.type==="audit");
    if(!audits.length)return gold??null;
    const score=a=>{
     const n=state.audit[a.j][a.t].n;
     if(method.rule==="balanced")return -n;
     const q=(state.audit[a.j][a.t].k+.5)/(n+1),e=Math.min(.49,(state.gold[a.t].k+.5)/(state.gold[a.t].n+1));
     const g=Math.max(0,Math.min(1,(q-e)/(1-2*e))),m=stream.counts[a.j]/N;
     return m*m*Math.max(.01,g*(1-g))/((n+1)*(n+block+1)*(1-2*e)**2)
    };
    return audits.reduce((b,a)=>score(a)>score(b)?a:b)
   }
   const current=bounds(state,mb,offset,method.teachers);
   let best=null,score=-Infinity;
   for(const a of opts){
    const v=expectedScore(a,current);
    // When all projected changes are zero, favor less-sampled streams.
    const tie=1e-15/(get(state,a).n+1);
    if(v+tie>score){score=v+tie;best=a}
   }
   return best
  }
  function execute(a){
   let k=0;
   if(a.type==="gold"){
    const start=state.gold[a.t].n;
    for(let i=0;i<a.n;i++)k+=stream.goldReveal(a.t,start+i);
    actions.gold[a.t]+=a.n;
   }else{
    for(let i=0;i<a.n;i++)k+=stream.reveal(a.j,pos[a.j]++,a.t);
    actions.audit[a.j][a.t]+=a.n;
   }
   const pay=a.n*cost(a);spent+=pay;costs[a.type]+=pay;blocks++;state=project(state,a,k,a.n);assess()
  }
  assess();
  for(const budget of budgets){
   while(spent<budget){const a=choose(budget-spent);if(!a)break;execute(a)}
   const b=assess();
   snapshots.push({budget,spent,gold_cost:costs.gold,audit_cost:costs.audit,gold_counts:actions.gold.slice(),audit_counts:actions.audit.map(x=>x.slice()),noise_bounds:state.gold.map(x=>[x.lo,x.hi]),good_bounds:b.gs,lcb:b.lo,ucb:b.hi,width:b.width,certificate_active:!failClosed&&b.lo>0,ever_certified:first!==null,fail_closed:failClosed});
  }
  check(spent===costs.gold+costs.audit&&spent<=budgets.at(-1),"cost accounting");
  check(pos.every((n,j)=>n===sum(actions.audit[j])&&n<=stream.poolSizes[j]),"unique audit item accounting");
  return {method:method.name,first,covered,fail_closed:failClosed,false_promotion:first!==null&&gain<=0,blocks,snapshots}
 }
 function campaign(s){
  const gain=sum(s.m.map((m,j)=>m*(s.g[j]-(j===0?1:s.c)/(1+s.c))));
  const roots=seeds.map(seed=>{const stream=streams(s,seed);return {seed,mass_counts:stream.counts,pool_sizes:stream.poolSizes,arms:methods.map(m=>run(s,seed,stream,m))}});
  const means=methods.map(m=>{
   const rs=roots.map(r=>r.arms.find(a=>a.method===m.name)),avg=xs=>sum(xs)/xs.length;
   const first=rs.filter(r=>r.first!==null);
   return {method:m.name,ever:first.length,false_promotions:rs.filter(r=>r.false_promotion).length,coverage_failures:rs.filter(r=>!r.covered).length,fail_closed:rs.filter(r=>r.fail_closed).length,mean_first_cost:first.length?avg(first.map(r=>r.first.cost)):null,mean_first_audit_labels:first.length?avg(first.map(r=>r.first.audit_labels)):null,mean_first_gold_labels:first.length?avg(first.map(r=>r.first.gold_labels)):null,looks:budgets.map(b=>{const xs=rs.map(r=>r.snapshots.find(x=>x.budget===b));return {budget:b,ever_certified:rs.filter(r=>r.first&&r.first.cost<=b).length,active:xs.filter(x=>x.certificate_active).length,mean_spent:avg(xs.map(x=>x.spent)),mean_width:avg(xs.map(x=>x.width)),mean_gold_cost:avg(xs.map(x=>x.gold_cost)),mean_audit_cost:avg(xs.map(x=>x.audit_cost)),mean_gold_counts:[0,1].map(t=>avg(xs.map(x=>x.gold_counts[t]))),mean_audit_counts:[0,1].map(t=>avg(xs.map(x=>x.audit_counts[0][t]+x.audit_counts[1][t]))),mean_lcb:avg(xs.map(x=>x.lcb))}})}
  });
  return {...s,gain,means,roots}
 }
 return {schema:"kernel-comp-07/v1",scope:"controlled synthetic independent Bernoulli strata and symmetric teacher noise",alpha,confidence_streams:8,seeds,budgets,block,pool_size:N,marginal_size:N,teacher_prices:price,gold_reference_price:goldPrice,methods,scenarios:scenarios.map(campaign)}
}
export function compact07(r){return {...r,scenarios:r.scenarios.map(s=>({...s,roots:s.roots.map(x=>({seed:x.seed,mass_counts:x.mass_counts,pool_sizes:x.pool_sizes,arms:x.arms.map(a=>({method:a.method,first:a.first,covered:a.covered,fail_closed:a.fail_closed,false_promotion:a.false_promotion,blocks:a.blocks,final:a.snapshots.at(-1)}))}))}))}}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp07();const r=process.argv.includes("--full")?full:process.argv.includes("--compact")?compact07(full):({...full,scenarios:full.scenarios.map(({roots,...s})=>s)});if(process.argv[2]&&process.argv[2]!=="--full")writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.scenarios.map(s=>({name:s.name,gain:s.gain,means:s.means})),null,2));}
