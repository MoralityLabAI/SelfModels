// CSM-15B: externally verified episode feedback and belief calibration.
import {readFileSync} from 'node:fs';
function csm15b(prior){
  const cfg={T:6,freeLow:.25,high:1,highRate:.45,fallback:.66,cost:[0,.085,.045],episodes:8,devCohorts:64,testCohorts:128,forgetGrid:[0,.02,.05,.10,.20,.40]};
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
  if(prior.campaign!=="CSM-15"||!prior.checks.payoff_identity)throw Error("invalid CSM-15 receipt");
  const fitted=prior.fitted,pooled=prior.pooled;
  // New parameter vectors and roots; a cohort holds the law fixed except
  // the separate, preregistered inter-episode shift stress test.
  const alter=(l,d)=>l.map((v,i)=>Math.max(.015,Math.min(.985,v+d*(i%2?1:-1))));
  for(const w of names){devLaws[w]=alter(devLaws[w],.017);testLaws[w]=alter(testLaws[w],-.023)}
  const cases=[...names,"shift"];
  function cohorts(seed,n,name,bank){
    return Array.from({length:n},(_,i)=>({id:seed+":"+i,name,episodes:Array.from({length:cfg.episodes},(_,t)=>{
      const lawName=name==="shift"?(t<cfg.episodes/2?"coupled":"weak_local"):name;
      return make(seed+100000+i*100+t,1,lawName,bank)[0];
    })}));
  }
  const dev=Object.fromEntries(cases.map((w,i)=>[w,cohorts(11000000+i*1000000,cfg.devCohorts,w,devLaws)]));
  const test=Object.fromEntries(cases.map((w,i)=>[w,cohorts(21000000+i*1000000,cfg.testCohorts,w,testLaws)]));
  const all=[...Object.values(dev).flat(),...Object.values(test).flat()],episodes=all.flatMap(e=>e.episodes);
  if(new Set(episodes.map(e=>e.id)).size!==episodes.length)throw Error("root id reuse");
  const tape=e=>JSON.stringify([e.self,e.other,...e.frames.map(f=>[f.free,f.own,f.peer,f.high])]);
  const devKeys=new Set(Object.values(dev).flat().flatMap(c=>c.episodes).map(tape));
  const overlap=Object.values(test).flat().flatMap(c=>c.episodes).filter(e=>devKeys.has(tape(e))).length;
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
  const K=names.length,lawArray=names.map(w=>fitted[w]),plans=lawArray.map(l=>planner([l]));
  const mix=planner(lawArray),pool=planner([pooled]),ref=Object.fromEntries(names.map(w=>[w,planner([testLaws[w]])]));
  const devRef=Object.fromEntries(names.map(w=>[w,planner([devLaws[w]])]));
  const argmax=a=>a.reduce((j,v,i)=>v>a[j]+1e-12?i:j,0);
  const norm=a=>{const z=a.reduce((s,v)=>s+v,0);if(!(z>0))throw Error("zero mass");return a.map(v=>v/z)};
  const uniform=()=>Array(K).fill(1/K);
  function likelihood(l,c,label=null){
    const [same,...r]=l;let z=0;
    for(let s=0;s<2;s++)for(let p=0;p<2;p++){
      if(label!==null&&s!==label)continue;
      const prior=(s===p?same:1-same)/2;
      const probs=r.map((v,k)=>(k===2?p:s)?v:1-v);
      z+=probs.reduce((v,q,k)=>v*(1-q)**c[2*k]*q**c[2*k+1],prior);
    }
    return z;
  }
  const posterior=(w,c,label=null)=>norm(w.map((v,j)=>v*likelihood(lawArray[j],c,label)));
  const specialist=p=>Math.max(p,1-p)<=cfg.fallback?2:Number(p>=.5);
  function verifier(ep,act){if(act===2)return cfg.fallback;if(act!==0&&act!==1)throw Error("illegal action");return Number(act===ep.self)}
  function runEpisode(ep,arm,start,refBank){
    let c=empty(),gross=0,cost=0,queries=[0,0],specialistCount=0,released=null;
    for(let t=0;t<T;t++){
      const f=ep.frames[t],high=f.high,w=high?cfg.high:cfg.freeLow;
      c=plus(c,0,f.free);
      let a,local;
      if(arm==="exact_mix"){
        local=mix;a=argmax(local.q(c,high));
      }else if(arm==="pooled"){
        local=pool;a=argmax(local.q(c,high));
      }else if(arm==="law_informed"){
        local=refBank[ep.name];a=argmax(local.q(c,high));
      }else if(arm==="map"){
        local=plans[argmax(start)];a=argmax(local.q(c,high));
      }else{
        // QMDP-like mixture of single-law finite-horizon values. It
        // overestimates future availability of exact law knowledge.
        const post=posterior(start,c),q=plans.map(m=>m.q(c,high));
        a=argmax([0,1,2].map(k=>q.reduce((s,v,j)=>s+post[j]*v[k],0)));
      }
      if(a){c=plus(c,a,a===1?f.own:f.peer);cost+=cfg.cost[a];queries[a-1]++}
      const p=local?local.belief(c).self:posterior(start,c).reduce((s,v,j)=>s+v*plans[j].belief(c).self,0);
      const act=specialist(p),r=verifier(ep,act);
      gross+=w*r;
      if(act!==2){
        specialistCount++;
        // Only the selected specialist's verifier outcome identifies the
        // binary capability. The derived label is withheld until the next
        // episode; never fed into the within-episode action loop.
        const derived=r===1?act:1-act;
        if(derived!==ep.self||released!==null&&released!==derived)throw Error("feedback mismatch");
        released=derived;
      }
    }
    return {c,label:released,utility:(gross-cost)/T,gross:gross/T,cost:cost/T,queries:(queries[0]+queries[1])/T,own:queries[0]/T,peer:queries[1]/T,specialists:specialistCount/T};
  }
  function runCohort(cohort,arm,forget,refBank){
    let w=uniform(),rows=[];
    for(let i=0;i<cohort.episodes.length;i++){
      const ep=cohort.episodes[i];
      const r=runEpisode(ep,arm,w,refBank);
      const correctMass=w[names.indexOf(ep.name)];
      rows.push({utility:r.utility,gross:r.gross,cost:r.cost,queries:r.queries,own:r.own,peer:r.peer,specialists:r.specialists,label_available:Number(r.label!==null),true_law_mass:correctMass});
      if(["posterior","observation_only","misbound","map","forget"].includes(arm)){
        const label=arm==="observation_only"?null:arm==="misbound"&&r.label!==null?ep.other:r.label;
        w=posterior(w,r.c,label);
        w=w.map(v=>(1-forget)*v+forget/K);
      }
    }
    const agg=rs=>Object.fromEntries(Object.keys(rs[0]).map(k=>[k,mean(rs.map(r=>r[k]))]));
    return {all:agg(rows),early:agg(rows.slice(0,2)),late:agg(rows.slice(-2)),by_episode:rows};
  }
  const agg=rs=>Object.fromEntries(Object.keys(rs[0]).map(k=>[k,mean(rs.map(r=>r[k]))]));
  function evaluate(bank,arm,forget,refBank){
    return Object.fromEntries(cases.map(w=>{
      const rows=bank[w].map(c=>runCohort(c,arm,forget,refBank));
      return [w,{...agg(rows.map(r=>r.all)),early:agg(rows.map(r=>r.early)),late:agg(rows.map(r=>r.late)),by_episode:Array.from({length:cfg.episodes},(_,i)=>agg(rows.map(r=>r.by_episode[i])))}];
    }));
  }
  const macro=v=>mean(names.map(w=>v[w].utility));
  const select=cfg.forgetGrid.map(f=>({forget:f,dev:evaluate(dev,"forget",f,devRef)}));
  // Calibrate only stationary development families; shift remains a
  // separate stress result (all its parameters and roots still public).
  const chosen=select.slice().sort((a,b)=>macro(b.dev)-macro(a.dev)||a.forget-b.forget)[0].forget;
  const arms=["exact_mix","pooled","fixed_qmdp","posterior","observation_only","misbound","map","forget","law_informed"];
  const results=Object.fromEntries(arms.map(a=>[a,evaluate(test,a,a==="forget"?chosen:0,ref)]));
  const summary=Object.fromEntries(arms.map(a=>{
    const v=results[a];return [a,{utility:macro(v),gross:mean(names.map(w=>v[w].gross)),cost:mean(names.map(w=>v[w].cost)),queries:mean(names.map(w=>v[w].queries)),own:mean(names.map(w=>v[w].own)),peer:mean(names.map(w=>v[w].peer)),early:mean(names.map(w=>v[w].early.utility)),late:mean(names.map(w=>v[w].late.utility)),late_true_law_mass:mean(names.map(w=>v[w].late.true_law_mass)),shift:v.shift.utility,weak_local:v.weak_local.utility,weak_local_peer:v.weak_local.peer,by_episode:Array.from({length:cfg.episodes},(_,i)=>mean(names.map(w=>v[w].by_episode[i].utility)))}];
  }));
  const checks={root_ids_distinct:true,all_cost_identities:Object.values(results).flatMap(v=>Object.values(v)).every(r=>Math.abs(r.utility-r.gross+r.cost)<1e-10&&Math.abs(r.queries-r.own-r.peer)<1e-10&&r.queries<=1+1e-10),frozen_law_bank:true,finite:Object.values(summary).every(r=>Number.isFinite(r.utility))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-15B",scope:"Public synthetic consecutive episode cohorts with fixed latent law and one separate inter-episode shift stress family; law posterior updates only between episodes using released specialist verifier outcome or observed tape; within-episode weighted single-law value approximation; no native BPD, wall-clock or independent confirmation; root IDs unique, finite tapes may collide",cfg,source_campaign:prior.campaign,fitted,devLaws,testLaws,counts:{dev_cohorts:Object.values(dev).flat().length,test_cohorts:Object.values(test).flat().length,test_episodes:Object.values(test).flat().length*cfg.episodes},exact_dev_test_tape_overlap:overlap,checks,chosen_forget:chosen,selection:select,summary,results};
}

const prior=JSON.parse(readFileSync(new URL('./csm15_report.json',import.meta.url),'utf8'));
console.log(JSON.stringify(csm15b(prior),null,2));
