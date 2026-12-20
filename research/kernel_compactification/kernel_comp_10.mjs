// KC10: controlled synthetic verification economics with target residual calibration.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp10(){
 const scenarios=[
  {name:"near-perfect",m:[.14,.14],g:[.80,.60],c:1,fp:[.005,.002],fn:[.005,.002],rho:.80},
  {name:"moderate",m:[.14,.14],g:[.80,.60],c:1,fp:[.18,.03],fn:[.07,.06],rho:.75},
  {name:"unequal",m:[.24,.025],g:[.95,.52],c:1,fp:[.24,.035],fn:[.12,.04],rho:.80},
  {name:"rare",m:[.20,.004],g:[.63,.92],c:1,fp:[.15,.025],fn:[.09,.05],rho:.65},
  {name:"shared-bias",m:[.10,.12],g:[.90,.05],c:1,fp:[.55,.58],fn:[.02,.02],rho:.85}
 ];
 const seeds=Array.from({length:12},(_,i)=>205019+104729*i),prices=[1,3,10,30,100,300,1000],caps=[32,128,512],teacherPrices=[1,3],methods=[{name:"gold",teachers:[]},{name:"cheap-residual",teachers:[0]},{name:"premium-residual",teachers:[1]},{name:"paired-residual",teachers:[0,1]}];
 const N=8192,maxNoisy=2048,block=16,alpha=.05,K=16,limit=Math.log(K/alpha),sum=a=>a.reduce((s,x)=>s+x,0),check=(b,m)=>{if(!b)throw Error(m)},lf=[0],cache=new Map();
 for(let i=1;i<=N;i++)lf.push(lf.at(-1)+Math.log(i));
 function cs(k,n){
  if(!n)return [0,1];const key=n+","+k;if(cache.has(key))return cache.get(key);
  const constant=-Math.log(n+1)-(lf[n]-lf[k]-lf[n-k]),e=p=>constant-(k?k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);
  const p=k/n;let lo=0,hi=1;
  if(k){let a=0,b=p;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lo=a}
  if(k<n){let a=p,b=1;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}hi=b}
  const out=[lo,hi];cache.set(key,out);return out;
 }
 const empty=()=>({k:0,n:0,lo:0,hi:1});
 function add(s,k,n){const [lo,hi]=cs(s.k+k,s.n+n);return {k:s.k+k,n:s.n+n,lo:Math.max(s.lo,lo),hi:Math.min(s.hi,hi)}}
 const rate=s=>(s.k+.5)/(s.n+1),bern=p=>p*(1-p);
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function generate(s,seed){
  const rm=rng(seed),rp=rng(seed+1000003),ry=rng(seed+2000003),rn=rng(seed+3000017);
  const direction=u=>u<s.m[0]?0:u<s.m[0]+s.m[1]?1:-1;
  const mass=[0,0],pool=[[],[]];
  for(let i=0;i<N;i++){
   const d=direction(rm());if(d>=0)mass[d]++;
   const j=direction(rp());if(j<0)continue;
   const y=+(ry()<s.g[j]),common=rn()<s.rho,u=rn(),v=rn(),e=y?s.fn:s.fp;
   const t=[y^+(u<e[0]),y^+((common?u:v)<e[1])];
   pool[j].push({y,t})
  }
  return {mass,poolSizes:pool.map(p=>p.length),reveal:(j,i)=>pool[j][i]};
 }
 function run(s,st,method,G,cap){
  const off=[1/(1+s.c),s.c/(1+s.c)],trueGain=sum(s.m.map((m,j)=>m*(s.g[j]-off[j]))),mb=st.mass.map(k=>cs(k,N)),mh=st.mass.map(k=>k/N);
  const direct=[empty(),empty()],q=[[empty(),empty()],[empty(),empty()]],plus=[[empty(),empty()],[empty(),empty()]],minus=[[empty(),empty()],[empty(),empty()]];
  const pos=[0,0],gold=[0,0],noisy=[0,0],tp=sum(method.teachers.map(t=>teacherPrices[t])),goldUnit=G+tp;
  // All arms face the same total maximum paid budget for this cell.
  const maxBudget=cap*G+maxNoisy*4+cap*4;
  let paid=0,decision=null,covered=true,closed=false,checks=0,assistSteps=0,exhaustion=null,certificate=null;
  function bound(){
   let lo=0,hi=0,valid=true,used=0;
   const gi=[];
   for(let j=0;j<2;j++){
    let a=direct[j].lo,b=direct[j].hi;
    if(a>b)valid=false;
    for(const t of method.teachers){
     if([q[j][t],plus[j][t],minus[j][t]].some(x=>x.lo>x.hi)){valid=false;continue}
     const l=Math.max(0,q[j][t].lo+plus[j][t].lo-minus[j][t].hi-1e-12);
     const h=Math.min(1,q[j][t].hi+plus[j][t].hi-minus[j][t].lo+1e-12);
     if(l>a||h<b)used++;
     a=Math.max(a,l);b=Math.min(b,h);
    }
    if(a>b)valid=false;gi.push([a,b]);const dl=a-off[j],du=b-off[j],[ml,mu]=mb[j];
    lo+=(dl>=0?ml:mu)*dl;hi+=(du>=0?mu:ml)*du;
   }
   return valid?{valid,lo,hi,width:hi-lo,gi,used}:{valid:false,lo:-1,hi:1,width:2,gi:[[0,1],[0,1]],used:0}
  }
  function assess(){
   const b=bound();checks++;if(b.used)assistSteps++;
   covered&&=b.valid&&b.lo<=trueGain+1e-10&&b.hi>=trueGain-1e-10;
   if(!b.valid)closed=true;
   if(!closed&&decision===null&&(b.lo>0||b.hi<0)){decision=b.lo>0?"promote":"reject";certificate={paid,decision,lo:b.lo,hi:b.hi,gold:sum(gold),noisy:sum(noisy),teacher_assistance:b.used>0};}
   return b
  }
  const avail=j=>st.poolSizes[j]-pos[j];
  function execute(type,j,n){
   const k=[0,0],a=[0,0],b=[0,0];let y=0;
   for(let i=0;i<n;i++){
    const r=st.reveal(j,pos[j]++);
    for(const t of method.teachers){k[t]+=r.t[t];if(type==="gold"){a[t]+=r.y*(1-r.t[t]);b[t]+=(1-r.y)*r.t[t]}}
    if(type==="gold")y+=r.y;
   }
   for(const t of method.teachers)q[j][t]=add(q[j][t],k[t],n);
   if(type==="gold"){
    direct[j]=add(direct[j],y,n);gold[j]+=n;paid+=n*goldUnit;
    for(const t of method.teachers){plus[j][t]=add(plus[j][t],a[t],n);minus[j][t]=add(minus[j][t],b[t],n)}
   }else{noisy[j]+=n;paid+=n*tp}
   assess()
  }
  function getOptions(){
   const out=[];
   for(let j=0;j<2;j++){
    const g=Math.min(block,avail(j),cap-sum(gold),Math.floor((maxBudget-paid)/goldUnit));if(g>0)out.push({type:"gold",j,n:g,unit:goldUnit});
    if(tp){const n=Math.min(block,avail(j),maxNoisy-sum(noisy),Math.floor((maxBudget-paid)/tp));if(n>0)out.push({type:"noisy",j,n,unit:tp})}
   }
   return out
  }
  function score(o){
   const {j,n,type,unit}=o,ng=gold[j],nq=ng+noisy[j],dg=bern(rate(direct[j]));
   const reduction=(v,k,d)=>v*(1/(k+1)-1/(k+d+1));
   const goldScore=type==="gold"?reduction(dg,ng,n):0;
   if(!tp)return mh[j]**2*goldScore/(n*unit);
   let teacherScore=0;
   for(const t of method.teachers){
    const pq=rate(q[j][t]),pa=rate(plus[j][t]),pb=rate(minus[j][t]);
    // Y-T takes values -1,0,1. This smoothed variance is a planning
    // heuristic only. All certification uses the separate exact CS.
    const vres=Math.max(.001,pa+pb-(pa-pb)**2);
    const changeQ=reduction(bern(pq),nq,n);
    const changeR=type==="gold"?reduction(vres,ng,n):0;
    teacherScore+=changeQ+changeR
   }
   teacherScore/=method.teachers.length;
   // Give direct reference estimates a path to win when feedback is poor.
   return mh[j]**2*Math.max(goldScore*.6,teacherScore)/(n*unit)
  }
  assess();
  // Predeclare a small gold warm start in each available direction.
  for(let j=0;j<2&&!decision&&!closed;j++){
   const n=Math.min(8,avail(j),cap-sum(gold),Math.floor((maxBudget-paid)/goldUnit));if(n>0)execute("gold",j,n)
  }
  if(tp)for(let j=0;j<2&&!decision&&!closed;j++){
   const n=Math.min(16,avail(j),maxNoisy-sum(noisy),Math.floor((maxBudget-paid)/tp));if(n>0)execute("noisy",j,n)
  }
  while(!decision&&!closed){
   const opts=getOptions();if(!opts.length){exhaustion="resource-cap";break}
   let best=opts[0],bs=score(best);
   for(let i=1;i<opts.length;i++){const v=score(opts[i]);if(v>bs+1e-20){best=opts[i];bs=v}}
   execute(best.type,best.j,best.n)
  }
  const end=bound();
  check(paid===sum(gold)*goldUnit+sum(noisy)*tp&&paid<=maxBudget,"cost");
  check(sum(gold)<=cap&&sum(noisy)<=maxNoisy&&pos.every((n,j)=>n===gold[j]+noisy[j]&&n<=st.poolSizes[j]),"resources");
  const correct=decision===(trueGain>0?"promote":"reject");
  return {method:method.name,price:G,gold_cap:cap,maxBudget,paid,decision,correct,wrong:decision!==null&&!correct,covered,closed,checks,assistSteps,gold,noisy,certificate,lo:end.lo,hi:end.hi,width:end.width,exhaustion}
 }
 function campaign(s){
  const gain=sum(s.m.map((m,j)=>m*(s.g[j]-(j===0?1:s.c)/(1+s.c)))),roots=seeds.map(seed=>{const st=generate(s,seed),runs=[];for(const G of prices)for(const cap of caps)for(const method of methods)runs.push(run(s,st,method,G,cap));return {seed,mass:st.mass,pool:st.poolSizes,runs}});
  const cells=[];
  for(const G of prices)for(const cap of caps){
   const arms=methods.map(method=>{
    const rs=roots.map(root=>root.runs.find(r=>r.method===method.name&&r.price===G&&r.gold_cap===cap)),avg=f=>sum(rs.map(f))/rs.length,good=rs.filter(r=>r.correct);
    return {method:method.name,correct:good.length,wrong:rs.filter(r=>r.wrong).length,undecided:rs.filter(r=>r.decision===null).length,coverage_failures:rs.filter(r=>!r.covered).length,closed:rs.filter(r=>r.closed).length,checks:sum(rs.map(r=>r.checks)),assisted_certificates:rs.filter(r=>r.certificate?.teacher_assistance).length,mean_cost_if_correct:good.length?sum(good.map(r=>r.paid))/good.length:null,capped_correct_cost:avg(r=>r.correct?r.paid:r.maxBudget),mean_spent:avg(r=>r.paid),mean_gold:avg(r=>sum(r.gold)),mean_noisy:avg(r=>sum(r.noisy)),mean_width:avg(r=>r.width)}
   });
   const gold=arms[0];
   const best=arms.reduce((a,b)=>b.capped_correct_cost<a.capped_correct_cost?b:a);
   cells.push({price:G,gold_cap:cap,best_by_capped_cost:best.method,beats_gold:arms.slice(1).filter(a=>a.correct>=gold.correct&&a.capped_correct_cost<gold.capped_correct_cost-1e-9).map(a=>a.method),arms});
  }
  return {...s,gain,cells,roots}
 }
 return {schema:"kernel-comp-10/v1",scope:"offline controlled synthetic target-domain verification economics",alpha,confidence_streams:K,seeds,prices,gold_caps:caps,teacher_prices:teacherPrices,methods,pool_size:N,marginal_size:N,max_noisy_items:maxNoisy,block,scenarios:scenarios.map(campaign)}
}
export function manifest10(r){return {...r,scenarios:r.scenarios.map(({roots,...s})=>s)}}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp10();const r=process.argv.includes("--full")?full:manifest10(full);if(process.argv[2]&&process.argv[2]!=="--full")writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.scenarios.map(s=>({name:s.name,cells:s.cells.map(c=>({price:c.price,gold_cap:c.gold_cap,best:c.best_by_capped_cost,beats_gold:c.beats_gold}))})),null,2));}
