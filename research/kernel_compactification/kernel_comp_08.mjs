// KC08: asymmetric, correlated synthetic teachers and delayed admission.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp08(){
 const scenarios=[
 {name:"balanced",m:[.14,.14],g:[.80,.60],c:1,fp:[.18,.03],fn:[.07,.06],rho:.75},
 {name:"unequal",m:[.24,.025],g:[.95,.52],c:1,fp:[.24,.035],fn:[.12,.04],rho:.80},
 {name:"rare",m:[.20,.004],g:[.63,.92],c:1,fp:[.15,.025],fn:[.09,.05],rho:.65},
 {name:"asymmetric-loss",m:[.12,.035],g:[.65,.80],c:2,fp:[.22,.04],fn:[.09,.06],rho:.85},
 {name:"harmful",m:[.10,.12],g:[.90,.05],c:1,fp:[.18,.03],fn:[.07,.06],rho:.85},
 {name:"reversed-quality",m:[.24,.025],g:[.95,.52],c:1,fp:[.025,.22],fn:[.04,.12],rho:.70},
 {name:"gold-audit-mismatch",m:[.10,.12],g:[.90,.05],c:1,fp:[.035,.03],fn:[.04,.05],rho:.85,auditFP:[.55,.58],auditFN:[.02,.02]}];
 const seeds=Array.from({length:16},(_,i)=>90107+104729*i),budgets=[256,512,1024,2048,4096],N=8192,block=16,alpha=.05,limit=Math.log(10/alpha),price=[1,3],goldCost=2;
 const methods=[{name:"cheap",start:[0]},{name:"premium",start:[1]},{name:"dual-separate",start:[0,1]},{name:"dual-paired",start:[0,1],paired:true},{name:"lazy-paired",start:[0],paired:true,lazy:true},{name:"lazy-selective",start:[0],paired:true,lazy:true,selective:true}];
 const sum=a=>a.reduce((s,x)=>s+x,0),check=(b,m)=>{if(!b)throw Error(m)},lf=[0],cache=new Map();
 for(let i=1;i<=N;i++)lf.push(lf.at(-1)+Math.log(i));
 function cs(k,n){if(!n)return [0,1];const key=n+","+k;if(cache.has(key))return cache.get(key);const constant=-Math.log(n+1)-(lf[n]-lf[k]-lf[n-k]),e=p=>constant-(k?k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);const p=k/n;let lo=0,hi=1;if(k){let a=0,b=p;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lo=a}if(k<n){let a=p,b=1;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}hi=b}const out=[lo,hi];cache.set(key,out);return out}
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}}
 const empty=()=>({k:0,n:0,lo:0,hi:1});
 function extend(s,k,n){const [lo,hi]=cs(s.k+k,s.n+n);return {k:s.k+k,n:s.n+n,lo:Math.max(s.lo,lo),hi:Math.min(s.hi,hi)}}
 function corrected(q,f,s){if([q,f,s].some(x=>x.lo>x.hi))return null;if(s.lo<=f.hi)return [0,1];let lo=Infinity,hi=-Infinity;for(const a of [q.lo,q.hi])for(const b of [f.lo,f.hi])for(const c of [s.lo,s.hi]){const v=(a-b)/(c-b);lo=Math.min(lo,v);hi=Math.max(hi,v)}lo=Math.max(0,lo-1e-12);hi=Math.min(1,hi+1e-12);return lo<=hi?[lo,hi]:null}
 function bounds(st,mb,offset,active){let lo=0,hi=0;for(let j=0;j<2;j++){let a=0,b=1;for(const t of active){const v=corrected(st.audit[j][t],st.gold[0][t],st.gold[1][t]);if(!v)return {valid:false,lo:-1,hi:1,width:2};a=Math.max(a,v[0]);b=Math.min(b,v[1])}if(a>b)return {valid:false,lo:-1,hi:1,width:2};const dl=a-offset[j],du=b-offset[j],[ml,mu]=mb[j];lo+=(dl>=0?ml:mu)*dl;hi+=(du>=0?mu:ml)*du}return {valid:true,lo,hi,width:hi-lo}}
 function streams(s,seed){
  const rm=rng(seed),rp=rng(seed+1000003),ry=rng(seed+2000003),rn=rng(seed+3000017),rg=[rng(seed+4000037),rng(seed+5000041)],dir=u=>u<s.m[0]?0:u<s.m[0]+s.m[1]?1:-1;
  const pair=(y,rand,fp,fn)=>{const common=rand()<s.rho,u=rand(),v=rand(),e=y?fn:fp;return [y^+(u<e[0]),y^+((common?u:v)<e[1])]};
  const mass=[0,0],audit=[[],[]],gold=[[],[]];
  for(let i=0;i<N;i++){const m=dir(rm());if(m>=0)mass[m]++;const j=dir(rp());if(j>=0)audit[j].push(pair(+(ry()<s.g[j]),rn,s.auditFP??s.fp,s.auditFN??s.fn));for(let y=0;y<2;y++)gold[y].push(pair(y,rg[y],s.fp,s.fn))}
  return {mass,pool:audit.map(a=>a.length),reveal:(type,j,i)=>type==="gold"?gold[j][i]:audit[j][i]}
 }
 function run(s,stream,method){
  const offsets=[1/(1+s.c),s.c/(1+s.c)],gain=sum(s.m.map((m,j)=>m*(s.g[j]-offsets[j]))),mb=stream.mass.map(k=>cs(k,N));
  let state={gold:[[empty(),empty()],[empty(),empty()]],audit:[[empty(),empty()],[empty(),empty()]]},active=method.start.slice();
  const pos={gold:[0,0],audit:[0,0]},joint={gold:[[0,0,0,0],[0,0,0,0]],audit:[[0,0,0,0],[0,0,0,0]]},warm=[],costs={gold:0,audit:0},counts={gold:[[0,0],[0,0]],audit:[[0,0],[0,0]]},looks=[];
  let spent=0,first=null,covered=true,closed=false,admission=active.includes(1)?0:null,decisionChecked=false,checks=0;
  function warmFor(ts,paired){const sets=paired&&ts.length===2?[ts]:ts.map(t=>[t]);for(const t of sets)for(let j=0;j<2;j++)warm.push({type:"gold",j,ts:t,n:16});for(const t of sets)for(let j=0;j<2;j++)warm.push({type:"audit",j,ts:t,n:8})}
  warmFor(active,method.paired);
  const unit=a=>sum(a.ts.map(t=>price[t]))+(a.type==="gold"?goldCost:0);
  function project(st,a,ks){const v=st[a.type].map((row,j)=>j!==a.j?row:row.map((z,t)=>{const k=a.ts.indexOf(t);return k<0?z:extend(z,ks[k],a.n)}));return a.type==="gold"?{gold:v,audit:st.audit}:{gold:st.gold,audit:v}}
  function assess(){const b=bounds(state,mb,offsets,active);checks++;closed||=!b.valid;covered&&=b.valid&&b.lo<=gain+1e-10&&b.hi>=gain-1e-10;if(!closed&&b.lo>0&&first===null)first={cost:spent,lcb:b.lo,audit_responses:sum(counts.audit.flat()),gold_responses:sum(counts.gold.flat()),gold_items:sum(pos.gold),audit_items:sum(pos.audit),admitted:active.includes(1)};return b}
  const availability=(type,j)=>(type==="gold"?N:stream.pool[j])-pos[type][j];
  function choices(remaining){const out=[],sets=active.map(t=>[t]);if(method.paired&&active.length===2)sets.push([0,1]);for(const type of ["gold","audit"])for(let j=0;j<2;j++)for(const ts of sets){const a={type,j,ts,n:Math.min(block,availability(type,j),Math.floor(remaining/(sum(ts.map(t=>price[t]))+(type==="gold"?goldCost:0))))};if(a.n>0)out.push(a)}return out}
  // Three-point planning approximation; exact confidence updates always use observed counts.
  function score(a,b){
   const rates=a.ts.map(t=>{const z=state[a.type][a.j][t];return (z.k+.5)/(z.n+1)});
   let result=0;for(const [z,w] of [[-1,.25],[0,.5],[1,.25]]){
    const ks=rates.map(p=>Math.max(0,Math.min(a.n,Math.round(a.n*p+z*Math.sqrt(a.n*p*(1-p))))));
    const q=bounds(project(state,a,ks),mb,offsets,active);
    if(q.valid)result+=w*(.75*(b.width-q.width)+.25*(q.lo-b.lo))
   }
   return result/(unit(a)*a.n)+1e-14/(sum(a.ts.map(t=>state[a.type][a.j][t].n))+1)
  }
  function choose(remaining){
   while(warm.length){const a=warm[0];a.n=Math.min(a.n,availability(a.type,a.j));if(!a.n){warm.shift();continue}if(a.n*unit(a)>remaining)return null;return warm.shift()}
   const b=bounds(state,mb,offsets,active);
   if(method.lazy&&!decisionChecked&&spent>=224){decisionChecked=true;const f=state.gold[0][0],se=state.gold[1][0],j=(se.k+.5)/(se.n+1)-(f.k+.5)/(f.n+1);const defer=method.selective&&j>.70&&b.lo>-.30*b.width;if(!defer&&b.lo<=0){admission=spent;active=[0,1];warmFor([0,1],true);return choose(remaining)}}
   if(method.selective&&active.length===1&&spent>=768&&b.lo<=0){admission=spent;active=[0,1];warmFor([0,1],true);return choose(remaining)}
   let best=null,bestScore=-Infinity;for(const a of choices(remaining)){const v=score(a,b);if(v>bestScore){bestScore=v;best=a}}return best
  }
  function execute(a){const ks=a.ts.map(()=>0);for(let i=0;i<a.n;i++){const r=stream.reveal(a.type,a.j,pos[a.type][a.j]++);a.ts.forEach((t,k)=>{ks[k]+=r[t];counts[a.type][a.j][t]++});if(a.ts.length===2)joint[a.type][a.j][2*r[0]+r[1]]++}const pay=unit(a)*a.n;spent+=pay;costs[a.type]+=pay;state=project(state,a,ks);assess()}
  assess();
  for(const budget of budgets){while(spent<budget&&first===null&&!closed){const a=choose(budget-spent);if(!a)break;execute(a)}const b=assess();looks.push({budget,spent,admission,certified:first!==null,closed,lo:b.lo,hi:b.hi,width:b.width,gold_cost:costs.gold,audit_cost:costs.audit,gold_items:sum(pos.gold),audit_items:sum(pos.audit),gold_responses:counts.gold.map(x=>x.slice()),audit_responses:counts.audit.map(x=>x.slice()),joint_gold:joint.gold.map(x=>x.slice()),joint_audit:joint.audit.map(x=>x.slice())})}
  check(spent===costs.gold+costs.audit&&spent<=budgets.at(-1),"cost");check(pos.audit.every((n,j)=>n<=stream.pool[j]),"pool");for(const type of ["gold","audit"])for(let j=0;j<2;j++)check(sum(counts[type][j])===pos[type][j]+sum(joint[type][j]),"paired accounting");
  return {method:method.name,first,covered,closed,false_promotion:first!==null&&gain<=0,admission,checks,looks}
 }
 function campaign(s){
  const gain=sum(s.m.map((m,j)=>m*(s.g[j]-(j===0?1:s.c)/(1+s.c)))),roots=seeds.map(seed=>{const st=streams(s,seed);return {seed,mass:st.mass,pool:st.pool,arms:methods.map(m=>run(s,st,m))}});
  const means=methods.map(m=>{const rs=roots.map(r=>r.arms.find(a=>a.method===m.name)),avg=xs=>sum(xs)/xs.length,success=rs.filter(a=>a.first);return {method:m.name,certified:success.length,false_promotions:rs.filter(a=>a.false_promotion).length,coverage_failures:rs.filter(a=>!a.covered).length,closed:rs.filter(a=>a.closed).length,admissions:rs.filter(a=>a.admission!==null).length,mean_first_cost:success.length?avg(success.map(a=>a.first.cost)):null,capped_cost:avg(rs.map(a=>a.first?a.first.cost:budgets.at(-1))),certificate_checks:sum(rs.map(a=>a.checks)),looks:budgets.map(b=>{const xs=rs.map(a=>a.looks.find(x=>x.budget===b));return {budget:b,certified:xs.filter(x=>x.certified).length,mean_spend:avg(xs.map(x=>x.spent)),mean_width:avg(xs.map(x=>x.width)),mean_gold_items:avg(xs.map(x=>x.gold_items)),mean_audit_items:avg(xs.map(x=>x.audit_items)),mean_gold_responses:[0,1].map(t=>avg(xs.map(x=>x.gold_responses[0][t]+x.gold_responses[1][t]))),mean_audit_responses:[0,1].map(t=>avg(xs.map(x=>x.audit_responses[0][t]+x.audit_responses[1][t]))),paired_gold_joint_counts:[0,1].map(y=>[0,1,2,3].map(k=>sum(xs.map(x=>x.joint_gold[y][k])))),paired_audit_items:sum(xs.map(x=>sum(x.joint_audit.flat())))}})}});
  return {...s,gain,in_contract:!s.auditFP,theoretical_joint_wrong:[s.fp,s.fn].map(e=>({independent:e[0]*e[1],correlated:s.rho*Math.min(...e)+(1-s.rho)*e[0]*e[1]})),means,roots}
 }
 return {schema:"kernel-comp-08/v1",scope:"controlled synthetic asymmetric correlated teachers",alpha,confidence_streams:10,seeds,budgets,block,pool_size:N,marginal_size:N,teacher_prices:price,gold_reference_price:goldCost,methods,scenarios:scenarios.map(campaign)}
}
export function manifest08(r){return {...r,scenarios:r.scenarios.map(({roots,...s})=>s)}}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp08();const r=process.argv.includes("--full")?full:manifest08(full);if(process.argv[2]&&process.argv[2]!=="--full")writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.scenarios.map(s=>({name:s.name,gain:s.gain,means:s.means.map(a=>({method:a.method,certified:a.certified,false_promotions:a.false_promotions,capped_cost:a.capped_cost}))})),null,2));}
