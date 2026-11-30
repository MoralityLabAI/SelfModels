// KC09: target-domain gold calibration and transport audit.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp09(){
 const scenarios=[
 {name:"balanced",m:[.14,.14],g:[.80,.60],c:1,fp:[.18,.03],fn:[.07,.06],rho:.75},
 {name:"unequal",m:[.24,.025],g:[.95,.52],c:1,fp:[.24,.035],fn:[.12,.04],rho:.80},
 {name:"rare",m:[.20,.004],g:[.63,.92],c:1,fp:[.15,.025],fn:[.09,.05],rho:.65},
 {name:"reversed",m:[.24,.025],g:[.95,.52],c:1,fp:[.025,.22],fn:[.04,.12],rho:.70},
 {name:"harmful-aligned",m:[.10,.12],g:[.90,.05],c:1,fp:[.18,.03],fn:[.07,.06],rho:.85},
 {name:"shared-mismatch",m:[.10,.12],g:[.90,.05],c:1,fp:[.035,.03],fn:[.04,.05],rho:.85,targetFP:[[.55,.58],[.55,.58]],targetFN:[[.02,.02],[.02,.02]]},
 {name:"direction-mismatch",m:[.10,.12],g:[.90,.05],c:1,fp:[.035,.03],fn:[.04,.05],rho:.85,targetFP:[[.035,.03],[.55,.58]],targetFN:[[.04,.05],[.02,.02]]}
 ];
 const methods=[
 {name:"naive-source",teachers:[0,1],source:true,naive:true,share:0},
 {name:"target-gold",teachers:[],share:1},
 {name:"hybrid-cheap-25",teachers:[0],share:.25},
 {name:"hybrid-cheap-60",teachers:[0],share:.60},
 {name:"hybrid-paired",teachers:[0,1],share:.60},
 {name:"guarded-transfer",teachers:[0,1],source:true,guard:true,share:.60}
 ];
 const seeds=Array.from({length:16},(_,i)=>143921+104729*i),budgets=[256,512,1024,2048,4096,8192],N=8192,block=16,alpha=.05,K=20,limit=Math.log(K/alpha),tau=.10,sourceGoldPrice=2,targetGoldPrice=6,prices=[1,3],sourcePerClass=64;
 const sum=a=>a.reduce((s,x)=>s+x,0),check=(x,m)=>{if(!x)throw Error(m)},lf=[0],cache=new Map();
 for(let i=1;i<=N;i++)lf.push(lf.at(-1)+Math.log(i));
 function cs(k,n){
  if(!n)return [0,1];const key=n+","+k;if(cache.has(key))return cache.get(key);
  const constant=-Math.log(n+1)-(lf[n]-lf[k]-lf[n-k]),e=p=>constant-(k?k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);
  const p=k/n;let lo=0,hi=1;
  if(k){let a=0,b=p;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lo=a}
  if(k<n){let a=p,b=1;for(let i=0;i<38;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}hi=b}
  const v=[lo,hi];cache.set(key,v);return v
 }
 const empty=()=>({k:0,n:0,lo:0,hi:1});
 function add(st,k,n){const [lo,hi]=cs(st.k+k,st.n+n);return {k:st.k+k,n:st.n+n,lo:Math.max(st.lo,lo),hi:Math.min(st.hi,hi)}}
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function corrected(q,f,s){
  if([q,f,s].some(x=>x.lo>x.hi))return null;if(s.lo<=f.hi)return [0,1];
  let lo=Infinity,hi=-Infinity;
  for(const a of [q.lo,q.hi])for(const b of [f.lo,f.hi])for(const c of [s.lo,s.hi]){const v=(a-b)/(c-b);lo=Math.min(lo,v);hi=Math.max(hi,v)}
  lo=Math.max(0,lo-1e-12);hi=Math.min(1,hi+1e-12);return lo<=hi?[lo,hi]:null
 }
 function drift(a,b){return [Math.max(0,a.lo-b.hi,b.lo-a.hi),Math.min(1,Math.max(Math.abs(a.lo-b.hi),Math.abs(a.hi-b.lo)))]}
 const widen=(s,d)=>({lo:Math.max(0,s.lo-d),hi:Math.min(1,s.hi+d)});
 function streams(s,seed){
  const rm=rng(seed),rp=rng(seed+1000003),ry=rng(seed+2000003),rn=rng(seed+3000017),rg=[rng(seed+4000037),rng(seed+5000041)];
  const dir=u=>u<s.m[0]?0:u<s.m[0]+s.m[1]?1:-1;
  const pair=(y,r,fp,fn)=>{const common=r()<s.rho,u=r(),v=r(),e=y?fn:fp;return[y^+(u<e[0]),y^+((common?u:v)<e[1])]};
  const mass=[0,0],target=[[],[]],source=[[],[]];
  for(let i=0;i<N;i++){const z=dir(rm());if(z>=0)mass[z]++;const j=dir(rp());if(j>=0){const y=+(ry()<s.g[j]);target[j].push({y,r:pair(y,rn,s.targetFP?.[j]??s.fp,s.targetFN?.[j]??s.fn)})}}
  for(let y=0;y<2;y++)for(let i=0;i<sourcePerClass;i++)source[y].push(pair(y,rg[y],s.fp,s.fn));
  return {mass,pool:target.map(x=>x.length),source:(y,i)=>source[y][i],target:(j,i)=>target[j][i]}
 }
 function run(s,st,method){
  const off=[1/(1+s.c),s.c/(1+s.c)],gain=sum(s.m.map((m,j)=>m*(s.g[j]-off[j]))),mb=st.mass.map(k=>cs(k,N)),massHat=st.mass.map(k=>k/N);
  const source=[[empty(),empty()],[empty(),empty()]],direct=[empty(),empty()],target=Array.from({length:2},()=>[[empty(),empty()],[empty(),empty()]]),audit=[[empty(),empty()],[empty(),empty()]];
  const pos=[0,0],srcPos=[0,0],counts={gold:[0,0],noisy:[0,0]},cost={source:0,gold:0,noisy:0},snapshots=[];
  let spent=0,first=null,detected=null,firstTransport=null,coverage=true,closed=false,checks=0,maxDriftLower=0;
  function assess(){
   checks++;let lo=0,hi=0,valid=true;const gs=[],drifts=[],certified=[];
   if(mb.some(([a,b])=>a>b))valid=false;
   for(let j=0;j<2;j++){
    let a=method.naive?0:direct[j].lo,b=method.naive?1:direct[j].hi;const ds=[],ts=[];
    for(const t of method.teachers){
     let v=[0,1];
     if(method.source){
      const d=[0,1].map(y=>drift(source[y][t],target[j][y][t]));ds.push({teacher:t,classes:d});
      const det=d.some(x=>x[0]>tau),cert=d.every(x=>x[1]<=tau);
      ts.push(cert);maxDriftLower=Math.max(maxDriftLower,...d.map(x=>x[0]));
      if(!method.naive&&det&&detected===null)detected={cost:spent,direction:j,teacher:t,lower:Math.max(...d.map(x=>x[0]))};
      if(!method.naive&&cert&&firstTransport===null)firstTransport={cost:spent,direction:j,teacher:t};
      if(method.naive)v=corrected(audit[j][t],source[0][t],source[1][t]);
      else if(method.guard&&cert)v=corrected(audit[j][t],widen(source[0][t],tau),widen(source[1][t],tau));
     }else v=corrected(audit[j][t],target[j][0][t],target[j][1][t]);
     if(!v){valid=false;continue}a=Math.max(a,v[0]);b=Math.min(b,v[1])
    }
    if(a>b)valid=false;gs.push([a,b]);drifts.push(ds);certified.push(ts);
    const dl=a-off[j],du=b-off[j],[ml,mu]=mb[j];lo+=(dl>=0?ml:mu)*dl;hi+=(du>=0?mu:ml)*du;
   }
   if(!valid){closed=true;lo=-1;hi=1}
   coverage&&=valid&&lo<=gain+1e-10&&hi>=gain-1e-10;
   if(first===null&&!closed&&(lo>0||hi<0))first={decision:lo>0?"promote":"reject",cost:spent,lo,hi,gold_items:sum(counts.gold),noisy_items:sum(counts.noisy),source_items:sum(srcPos)};
   return {lo,hi,width:hi-lo,gs,drifts,certified}
  }
  function chooseDirection(type,available){
   const score=j=>{
    const st=type==="gold"?direct[j]:audit[j][method.teachers[0]],p=(st.k+.5)/(st.n+1);
    return massHat[j]**2*Math.max(.02,p*(1-p))/((st.n+1)*(st.n+block+1))
   };
   return available.reduce((b,j)=>score(j)>score(b)?j:b)
  }
  function step(remaining){
   const tp=sum(method.teachers.map(t=>prices[t])),sourceUnit=sourceGoldPrice+tp;
   if(method.source&&srcPos.some(n=>n<sourcePerClass)){
    const y=+(srcPos[1]<srcPos[0]),n=Math.min(block,sourcePerClass-srcPos[y],Math.floor(remaining/sourceUnit));
    if(n<=0)return false;const k=[0,0];
    for(let i=0;i<n;i++){const a=st.source(y,srcPos[y]++);for(const t of method.teachers)k[t]+=a[t]}
    for(const t of method.teachers)source[y][t]=add(source[y][t],k[t],n);
    cost.source+=n*sourceUnit;spent+=n*sourceUnit;assess();return true
   }
   const available=[0,1].filter(j=>pos[j]<st.pool[j]);if(!available.length)return false;
   let type=method.naive?"noisy":method.teachers.length===0?"gold":available.some(j=>counts.gold[j]<16)?"gold":cost.gold<method.share*(cost.gold+cost.noisy+1)?"gold":"noisy";
   let unit=type==="gold"?targetGoldPrice+tp:tp;
   if(remaining<unit){
    if(method.teachers.length&&type==="gold"&&remaining>=tp){type="noisy";unit=tp}else return false
   }
   const av=type==="gold"&&available.some(j=>counts.gold[j]<16)?available.filter(j=>counts.gold[j]<16):available;
   const j=chooseDirection(type,av),n=Math.min(block,st.pool[j]-pos[j],Math.floor(remaining/unit));if(n<=0)return false;
   const q=[0,0],k=[[0,0],[0,0]],yn=[0,0];
   for(let i=0;i<n;i++){
    // The item type, direction and teacher set are fixed before reading its responses or truth.
    const a=st.target(j,pos[j]++);
    for(const t of method.teachers)q[t]+=a.r[t];
    if(type==="gold"){yn[a.y]++;for(const t of method.teachers)k[a.y][t]+=a.r[t]}
   }
   for(const t of method.teachers)audit[j][t]=add(audit[j][t],q[t],n);
   if(type==="gold"){direct[j]=add(direct[j],yn[1],n);for(let y=0;y<2;y++)if(yn[y])for(const t of method.teachers)target[j][y][t]=add(target[j][y][t],k[y][t],yn[y])}
   counts[type][j]+=n;cost[type]+=unit*n;spent+=unit*n;assess();return true
  }
  assess();
  for(const budget of budgets){
   while(spent<budget&&first===null&&!closed){if(!step(budget-spent))break}
   const b=assess();
   snapshots.push({budget,spent,cost:{...cost},counts:{gold:counts.gold.slice(),noisy:counts.noisy.slice()},first:first?{...first}:null,detected:detected?{...detected}:null,firstTransport:firstTransport?{...firstTransport}:null,closed,coverage,lo:b.lo,hi:b.hi,width:b.width,drift_lower:maxDriftLower,transfer_certificates:b.certified.flat().filter(Boolean).length});
  }
  check(spent===sum(Object.values(cost))&&spent<=budgets.at(-1),"cost");
  check(pos.every((n,j)=>n===counts.gold[j]+counts.noisy[j]&&n<=st.pool[j]),"item accounting");
  return {method:method.name,first,detected,firstTransport,closed,coverage,false_promotion:first?.decision==="promote"&&gain<=0,false_rejection:first?.decision==="reject"&&gain>=0,checks,snapshots}
 }
 function campaign(s){
  const gain=sum(s.m.map((m,j)=>m*(s.g[j]-(j===0?1:s.c)/(1+s.c)))),roots=seeds.map(seed=>{const st=streams(s,seed);return {seed,pool:st.pool,mass:st.mass,arms:methods.map(m=>run(s,st,m))}});
  const means=methods.map(m=>{const rs=roots.map(r=>r.arms.find(a=>a.method===m.name)),avg=xs=>sum(xs)/xs.length,ps=rs.filter(a=>a.first?.decision==="promote"),rej=rs.filter(a=>a.first?.decision==="reject"),d=rs.filter(a=>a.detected),tr=rs.filter(a=>a.firstTransport);
   return {method:m.name,promotions:ps.length,rejections:rej.length,undecided:rs.length-ps.length-rej.length,false_promotions:rs.filter(a=>a.false_promotion).length,false_rejections:rs.filter(a=>a.false_rejection).length,coverage_failures:rs.filter(a=>!a.coverage).length,closed:rs.filter(a=>a.closed).length,detected:d.length,mean_detection_cost:d.length?avg(d.map(a=>a.detected.cost)):null,mean_detection_gold_items:d.length?avg(d.map(a=>a.snapshots.find(x=>x.detected)?.counts.gold.reduce((s,v)=>s+v,0)??0)):null,certified_transfer:tr.length,mean_promotion_cost:ps.length?avg(ps.map(a=>a.first.cost)):null,mean_rejection_cost:rej.length?avg(rej.map(a=>a.first.cost)):null,capped_correct_cost:avg(rs.map(a=>a.first&&((gain>0&&a.first.decision==="promote")||(gain<0&&a.first.decision==="reject"))?a.first.cost:budgets.at(-1))),checks:sum(rs.map(a=>a.checks)),looks:budgets.map(b=>{const xs=rs.map(a=>a.snapshots.find(x=>x.budget===b));return {budget:b,promotions:xs.filter(x=>x.first?.decision==="promote").length,rejections:xs.filter(x=>x.first?.decision==="reject").length,detected:xs.filter(x=>x.detected).length,mean_spent:avg(xs.map(x=>x.spent)),mean_width:avg(xs.map(x=>x.width)),mean_gold_items:avg(xs.map(x=>sum(x.counts.gold))),mean_noisy_items:avg(xs.map(x=>sum(x.counts.noisy))),mean_source_cost:avg(xs.map(x=>x.cost.source)),mean_gold_cost:avg(xs.map(x=>x.cost.gold)),mean_noisy_cost:avg(xs.map(x=>x.cost.noisy)),mean_drift_lower:avg(xs.map(x=>x.drift_lower))}})}
  });
  return {...s,gain,shifted:!!s.targetFP,means,roots}
 }
 return {schema:"kernel-comp-09/v1",scope:"offline controlled synthetic target-domain calibration",alpha,confidence_streams:K,tolerance:tau,seeds,budgets,block,pool_size:N,source_gold_price:sourceGoldPrice,target_gold_price:targetGoldPrice,teacher_prices:prices,source_items_per_class:sourcePerClass,methods,scenarios:scenarios.map(campaign)}
}
export function manifest09(r){return {...r,scenarios:r.scenarios.map(({roots,...s})=>s)}}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const full=kernelComp09();const r=process.argv.includes("--full")?full:manifest09(full);if(process.argv[2]&&process.argv[2]!=="--full")writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.scenarios.map(s=>({name:s.name,gain:s.gain,means:s.means.map(a=>({method:a.method,promotions:a.promotions,rejections:a.rejections,false_promotions:a.false_promotions,coverage_failures:a.coverage_failures,detected:a.detected,capped_correct_cost:a.capped_correct_cost}))})),null,2));}
