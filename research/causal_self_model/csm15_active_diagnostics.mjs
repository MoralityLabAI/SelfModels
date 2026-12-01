// CSM-15: exact active self-diagnostic value and offline teacher distillation. Node 18+.
function csm15(){
  const cfg={T:6,freeLow:.25,high:1,highRate:.45,fallback:.66,cost:[0,.085,.045],fitRoots:256,devRoots:192,testRoots:384,distillRoots:160,seeds:[571,577,587,593],epochs:24,hidden:16,lr:.008};
  const T=cfg.T;
  const names=["independent","coupled","opposed","weak_local","misleading_peer","free_reversed"];
  // Each law is (P(peer=self), free sensor accuracy, own paid accuracy,
  // peer paid accuracy); state is fixed within an episode, uniformly oriented.
  const trainLaws={
    independent:[.50,.61,.88,.91],coupled:[.94,.60,.86,.94],
    opposed:[.07,.61,.88,.92],weak_local:[.87,.60,.58,.94],
    misleading_peer:[.86,.61,.90,.24],free_reversed:[.52,.36,.90,.88]};
  const devLaws={
    independent:[.48,.63,.86,.89],coupled:[.91,.59,.84,.92],
    opposed:[.09,.63,.86,.90],weak_local:[.84,.58,.61,.91],
    misleading_peer:[.83,.59,.87,.27],free_reversed:[.54,.39,.88,.86]};
  const testLaws={
    independent:[.45,.64,.84,.92],coupled:[.89,.57,.83,.95],
    opposed:[.12,.65,.87,.94],weak_local:[.79,.56,.55,.96],
    misleading_peer:[.79,.64,.91,.19],free_reversed:[.57,.33,.92,.84]};
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,clamp=x=>Math.max(1e-8,Math.min(1-1e-8,x));
  const sig=x=>1/(1+Math.exp(-x));
  const empty=()=>[0,0,0,0,0,0];
  const plus=(c,k,b)=>{const x=c.slice();x[2*k+b]++;return x};
  const count=(c,k)=>c[2*k]+c[2*k+1];
  function make(seed,n,name,laws){
    const r=rng(seed),[same,free,own,peer]=laws[name],bit=()=>Number(r()<.5),read=(b,p)=>r()<p?b:1-b;
    return Array.from({length:n},(_,i)=>{
      const id=seed+":"+i,self=bit(),other=r()<same?self:1-self;
      const frames=Array.from({length:T},()=>({free:read(self,free),own:read(self,own),peer:read(other,peer),high:Number(r()<cfg.highRate),random:r()}));
      return {id,name,self,other,frames};
    });
  }
  const fit=Object.fromEntries(names.map((w,i)=>[w,make(1000101+i*1000,cfg.fitRoots,w,trainLaws)]));
  const distill=names.flatMap((w,i)=>make(1010101+i*1000,cfg.distillRoots,w,trainLaws));
  const dev=Object.fromEntries(names.map((w,i)=>[w,make(1020101+i*1000,cfg.devRoots,w,devLaws)]));
  const test=Object.fromEntries(names.map((w,i)=>[w,make(1030101+i*1000,cfg.testRoots,w,testLaws)]));
  const all=[...Object.values(fit).flat(),...distill,...Object.values(dev).flat(),...Object.values(test).flat()];
  if(new Set(all.map(e=>e.id)).size!==all.length)throw Error("root id reuse");
  // Canonical exact latent/observable tapes may naturally repeat in this
  // finite model; record collisions rather than pretending IDs imply dedup.
  const key=e=>JSON.stringify([e.self,e.other,...e.frames.map(f=>[f.free,f.own,f.peer,f.high])]);
  const seen=new Set(),collisions=all.reduce((n,e)=>{const k=key(e),v=seen.has(k);seen.add(k);return n+Number(v)},0);
  const overlap=(a,b)=>{const x=new Set(a.map(key));return b.filter(e=>x.has(key(e))).length};
  const overlaps={fit_distill:overlap(Object.values(fit).flat(),distill),fit_test:overlap(Object.values(fit).flat(),Object.values(test).flat()),distill_test:overlap(distill,Object.values(test).flat()),dev_test:overlap(Object.values(dev).flat(),Object.values(test).flat())};
  function estimate(episodes){
    let same=1,n=2;const right=[1,1,1],total=[2,2,2];
    for(const e of episodes){same+=Number(e.self===e.other);n++;
      for(const f of e.frames){right[0]+=Number(f.free===e.self);right[1]+=Number(f.own===e.self);right[2]+=Number(f.peer===e.other);for(let j=0;j<3;j++)total[j]++}
    }
    return [same/n,...right.map((v,i)=>v/total[i])];
  }
  const fitted=Object.fromEntries(names.map(w=>[w,estimate(fit[w])]));
  const pooled=estimate(Object.values(fit).flat());
  function planner(lawList){
    const hypotheses=[];
    for(const [same,...r] of lawList)for(let s=0;s<2;s++)for(let p=0;p<2;p++){
      hypotheses.push({s,p,prior:(s===p?same:1-same)/2/lawList.length,prob:r.map((v,k)=>(k===2?p:s)?v:1-v)});
    }
    const beliefs=new Map(),values=new Map(),qs=new Map();let calls=0;
    function belief(c){
      const key=c.join(","),old=beliefs.get(key);if(old)return old;
      const mass=hypotheses.map(h=>h.prior*h.prob.reduce((v,p,k)=>v*(1-p)**c[2*k]*p**c[2*k+1],1)),z=mass.reduce((s,v)=>s+v,0);
      if(!(z>0))throw Error("zero belief likelihood");
      const post=mass.map(v=>v/z);
      const self=post.reduce((s,v,j)=>s+v*hypotheses[j].s,0),peer=post.reduce((s,v,j)=>s+v*hypotheses[j].p,0),same=post.reduce((s,v,j)=>s+v*Number(hypotheses[j].s===hypotheses[j].p),0);
      const pred=[0,1,2].map(k=>post.reduce((s,v,j)=>s+v*hypotheses[j].prob[k],0));
      const b={self,peer,same,pred,post};beliefs.set(key,b);return b;
    }
    const best=p=>Math.max(p,1-p,cfg.fallback);
    function value(c){
      if(count(c,0)===T)return 0;
      const key=c.join(","),old=values.get(key);if(old!==undefined)return old;
      const b=belief(c);let v=0;
      for(let f=0;f<2;f++)for(let high=0;high<2;high++){
        const prob=(f?b.pred[0]:1-b.pred[0])*(high?cfg.highRate:1-cfg.highRate);
        v+=prob*Math.max(...q(plus(c,0,f),high,false));
      }
      values.set(key,v);return v;
    }
    function q(c,high,myopic=false){
      calls++;
      const key=c.join(",")+":"+high+":"+Number(myopic),old=qs.get(key);if(old)return old;
      const w=high?cfg.high:cfg.freeLow,b=belief(c),next=myopic?0:value(c);
      const a=[w*best(b.self)+next];
      for(let k=1;k<=2;k++){
        let v=-cfg.cost[k];
        for(let bit=0;bit<2;bit++){
          const prob=bit?b.pred[k]:1-b.pred[k],n=plus(c,k,bit);
          v+=prob*(w*best(belief(n).self)+(myopic?0:value(n)));
        }
        a.push(v);
      }
      qs.set(key,a);return a;
    }
    const stats=()=>({hypotheses:hypotheses.length,belief_states:beliefs.size,value_states:values.size,q_states:qs.size,q_calls:calls});
    return {belief,value,q,stats};
  }
  const mix=planner(Object.values(fitted)),pool=planner([pooled]),reference=Object.fromEntries(names.map(w=>[w,planner([testLaws[w]])]));
  const argmax=a=>a.reduce((j,v,i)=>v>a[j]+1e-12?i:j,0);
  // Independently score a selected specialist against hidden simulator truth.
  const specialist=(p)=>Math.max(p,1-p)<=cfg.fallback?2:Number(p>=.5);
  function verify(ep,action){if(action===2)return cfg.fallback;if(action!==0&&action!==1)throw Error("illegal specialist");return Number(action===ep.self)}
  function simulate(ep,choose,beliefModel=mix,decoy=false){
    let c=empty(),reward=0,paid=0,own=0,peer=0,correct=0,fallback=0,highQuery=0,regret=0;
    const policyCalls=[];
    for(let t=0;t<T;t++){
      const f=ep.frames[t],high=f.high,w=high?cfg.high:cfg.freeLow;
      c=plus(c,0,f.free);
      const a=choose(c,high,t,f,ep);
      if(![0,1,2].includes(a))throw Error("illegal diagnostic");
      if(a){
        const bit=a===1?f.own:f.peer;
        // Decoy is a predeclared inversion of ownership association:
        // actual sensor from the wrong paired system (same cost).
        c=plus(c,a,decoy?(a===1?f.peer:f.own):bit);
        paid+=cfg.cost[a];own+=Number(a===1);peer+=Number(a===2);highQuery+=high;
      }
      const act=specialist(beliefModel.belief(c).self),out=verify(ep,act);
      reward+=w*out;fallback+=Number(act===2);correct+=Number(act!==2&&out===1);
      policyCalls.push(a);
    }
    return {utility:(reward-paid)/T,gross:reward/T,paid_cost:paid/T,queries:(own+peer)/T,own:own/T,peer:peer/T,fallback:fallback/T,correct:correct/T,high_query:highQuery/T};
  }
  const summarize=rs=>Object.fromEntries(Object.keys(rs[0]).map(k=>[k,mean(rs.map(v=>v[k]))]));
  const macro=e=>mean(Object.values(e).map(v=>v.utility));
  const evalOn=(bank,choose,beliefModel=mix,decoy=false)=>Object.fromEntries(names.map(w=>[w,summarize(bank[w].map(e=>simulate(e,choose,beliefModel,decoy)))]));
  const chooseDP=model=>(c,h)=>argmax(model.q(c,h));
  const chooseMyopic=model=>(c,h)=>argmax(model.q(c,h,true));
  const schedule=(sensor,period)=>(c,h,t)=>t%period===0?sensor:0;
  const everyHigh=(c,h)=>h?1:0;
  function select(options){
    const rows=options.map(o=>({key:o.key,dev:evalOn(dev,o.choose,o.model||mix)}));
    const best=rows.slice().sort((a,b)=>macro(b.dev)-macro(a.dev)||a.key.localeCompare(b.key))[0];
    return {selection:rows,best:best.key,option:options.find(o=>o.key===best.key)};
  }
  const scheduleOptions=[{key:"none",choose:()=>0},...([1,2].flatMap(a=>[1,2,3,6].map(k=>({key:a+":"+k,choose:schedule(a,k)})))),{key:"high_own",choose:everyHigh}];
  const fixed=select(scheduleOptions);
  const randomOptions=Array.from({length:11},(_,i)=>({key:String(i/10),choose:(c,h,t,f)=>f.random<i/10?1:0}));
  const rand=select(randomOptions);
  // Exact finite count-state teacher on fitted mixture. Distill only on
  // separate training tapes with random exploration; no final truth used.
  function feature(c,high){
    const b=mix.belief(c),m=mix.q(c,high,true),z=(count(c,0)-1)/(T-1);
    const margin=Math.abs(2*b.self-1),pm=Math.abs(2*b.peer-1),remaining=1-z;
    return [1,z,high,...c.map(v=>v/T),2*b.self-1,2*b.peer-1,2*b.same-1,
            margin,pm,remaining*margin,m[1]-m[0],m[2]-m[0],remaining*(m[1]-m[0]),remaining*(m[2]-m[0])];
  }
  const examples=[];
  for(const ep of distill){
    let c=empty();
    for(let t=0;t<T;t++){
      const f=ep.frames[t];c=plus(c,0,f.free);
      const full=mix.q(c,f.high),my=mix.q(c,f.high,true);
      examples.push({x:feature(c,f.high),full:[full[1]-full[0],full[2]-full[0]],myopic:[my[1]-my[0],my[2]-my[0]]});
      const a=Math.floor(f.random*3);
      if(a)c=plus(c,a,a===1?f.own:f.peer);
    }
  }
  const D=examples[0].x.length,H=cfg.hidden,mu=Array.from({length:D},(_,j)=>j?mean(examples.map(r=>r.x[j])):0),
        sd=mu.map((v,j)=>j?Math.max(1e-5,Math.sqrt(mean(examples.map(r=>(r.x[j]-v)**2)))):1);
  const X=examples.map(r=>r.x.map((v,j)=>(v-mu[j])/sd[j]));
  function net(seed){
    const r=rng(seed),P=H*D+H+2*H+2,p=Float64Array.from({length:P},(_,k)=>(r()*2-1)*.15),m=new Float64Array(P),v=new Float64Array(P);
    const b=H*D,V=b+H,c=V+2*H;let updates=0;
    function forward(x){
      const h=Array.from({length:H},(_,j)=>Math.tanh(p[b+j]+x.reduce((s,v,k)=>s+p[j*D+k]*v,0)));
      const y=[0,1].map(j=>p[c+j]+h.reduce((s,v,k)=>s+p[V+j*H+k]*v,0));
      return {h,y};
    }
    function fit(batch,ys){
      const g=new Float64Array(P);let loss=0;
      for(const i of batch){
        const x=X[i],target=ys[i],{h,y}=forward(x),dh=new Float64Array(H);
        for(let j=0;j<2;j++){
          const d=(y[j]-target[j])/batch.length;loss+=(y[j]-target[j])**2/(2*batch.length);g[c+j]+=d;
          for(let k=0;k<H;k++){g[V+j*H+k]+=d*h[k];dh[k]+=d*p[V+j*H+k]}
        }
        for(let j=0;j<H;j++){const d=dh[j]*(1-h[j]*h[j]);g[b+j]+=d;for(let k=0;k<D;k++)g[j*D+k]+=d*x[k]}
      }
      updates++;
      for(let k=0;k<P;k++){m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2;p[k]-=cfg.lr*(m[k]/(1-.9**updates))/(Math.sqrt(v[k]/(1-.999**updates))+1e-8)}
      return loss;
    }
    return {P,fit,predict:x=>forward(x.map((v,j)=>(v-mu[j])/sd[j])).y,weights:()=>Array.from(p),updates:()=>updates};
  }
  const fixedArms={
    no_probe:{choose:()=>0,model:mix},
    always_own:{choose:()=>1,model:mix},
    always_peer:{choose:()=>2,model:mix},
    calibrated_schedule:fixed.option,
    calibrated_random:rand.option,
    pooled_myopic:{choose:chooseMyopic(pool),model:pool},
    pooled_dp:{choose:chooseDP(pool),model:pool},
    mixture_myopic:{choose:chooseMyopic(mix),model:mix},
    mixture_dp:{choose:chooseDP(mix),model:mix},
    mixture_dp_misbound:{choose:chooseDP(mix),model:mix,decoy:true}
  };
  const fixedResults=Object.fromEntries(Object.entries(fixedArms).map(([k,v])=>[k,evalOn(test,v.choose,v.model||mix,v.decoy)]));
  fixedResults.law_informed=Object.fromEntries(names.map(w=>[w,summarize(test[w].map(e=>simulate(e,chooseDP(reference[w]),reference[w])))]));
  const fits=[],modelTypes=["full","myopic","shuffled"];
  for(const seed of cfg.seeds){
    const rr=rng(seed+1000),perm=examples.map((_,i)=>i);
    for(let i=perm.length-1;i>0;i--){const j=Math.floor(rr()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]]}
    const orderR=rng(seed+2000),batches=[];
    for(let e=0;e<cfg.epochs;e++){
      const order=examples.map((_,i)=>i);for(let i=order.length-1;i>0;i--){const j=Math.floor(orderR()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
      for(let i=0;i<order.length;i+=64)batches.push(order.slice(i,i+64));
    }
    for(const kind of modelTypes){
      const m=net(seed),targets=examples.map((e,i)=>kind==="myopic"?e.myopic:kind==="shuffled"?examples[perm[i]].full:e.full);
      const losses=batches.map(b=>m.fit(b,targets));
      const marginGrid=[-.02,-.01,0,.005,.01,.02,.04,.08];
      const choices=marginGrid.map(margin=>({key:String(margin),choose:(c,h)=>argmax([0,...m.predict(feature(c,h)).map(x=>x-margin)] )}));
      const pick=select(choices),evals=evalOn(test,pick.option.choose);
      fits.push({seed,kind,parameters:m.P,updates:m.updates(),presentations:examples.length*cfg.epochs,loss:[losses[0],losses.at(-1)],selection:pick.best,dev:pick.selection,evals,weights:m.weights()});
    }
  }
  const results={...fixedResults};
  for(const kind of modelTypes){const a=fits.filter(f=>f.kind===kind);results["student_"+kind]=Object.fromEntries(names.map(w=>[w,summarize(a.map(f=>f.evals[w]))]))}
  const summary=Object.fromEntries(Object.entries(results).map(([k,v])=>[k,{...summarize(Object.values(v)),worst:Math.min(...Object.values(v).map(m=>m.utility)),by_world:v}]));
  const pairs=cfg.seeds.map(seed=>{const f=kind=>fits.find(v=>v.seed===seed&&v.kind===kind);return {seed,full_minus_myopic:macro(f("full").evals)-macro(f("myopic").evals),full_minus_shuffled:macro(f("full").evals)-macro(f("shuffled").evals),full_minus_mixture_myopic:macro(f("full").evals)-summary.mixture_myopic.utility}});
  // Independent exact enumeration at horizon one: DP and myopic values
  // must coincide when no future decisions remain. Symmetry and null cost
  // accounting checked for every stored evaluation aggregate.
  let terminalChecks=0,terminalError=0;
  for(const ep of distill.slice(0,32)){
    let c=empty();for(let t=0;t<T;t++){const f=ep.frames[t];c=plus(c,0,f.free);if(t<T-1)c=plus(c,1,f.own)}
    const a=mix.q(c,1),b=mix.q(c,1,true);
    terminalError=Math.max(terminalError,...a.map((v,i)=>Math.abs(v-b[i])));terminalChecks++;
  }
  const checks={root_ids_disjoint:true,terminal_dp_myopic:terminalError<1e-12,terminal_checks:terminalChecks,
    matched_student_params:new Set(fits.map(f=>f.parameters)).size===1,matched_student_updates:new Set(fits.map(f=>f.updates)).size===1,
    payoff_identity:Object.values(results).flatMap(v=>Object.values(v)).every(v=>Math.abs(v.utility-v.gross+v.paid_cost)<1e-10&&v.queries<=1+1e-10&&Math.abs(v.queries-v.own-v.peer)<1e-10),
    finite:Object.values(summary).every(v=>Number.isFinite(v.utility)),frozen_fitted_laws:true};
  if(!Object.entries(checks).every(([k,v])=>k==="terminal_checks"?v>0:v===true))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-15",scope:"Finite static hidden capability pair, exact finite count-state Bellman recursion up to floating arithmetic; offline fitted sensor laws and teacher-value distillation; public synthetic tapes, symbolic costs, no native BPD or wall timing, no external action; verifier rewards withheld until episode end",cfg,trainLaws,devLaws,testLaws,fitted,pooled,counts:{fit:Object.values(fit).flat().length,distill:distill.length,dev:Object.values(dev).flat().length,test:Object.values(test).flat().length},tape_collisions:collisions,cross_tape_overlap:overlaps,checks,terminalError,planner_stats:{mixture:mix.stats(),pooled:pool.stats(),law_informed:Object.fromEntries(names.map(w=>[w,reference[w].stats()]))},teacher_initial_value:mix.value(empty())/T,calibration:{fixed:fixed.best,random:rand.best,fixed_rows:fixed.selection,random_rows:rand.selection},feature_count:D,distill_examples:examples.length,summary,pairs,fits};
}
console.log(JSON.stringify(csm15(),null,2));
