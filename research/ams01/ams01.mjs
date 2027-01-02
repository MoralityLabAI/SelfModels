// AMS-01: dependency-free finite-world research gym (Node.js >=18).
function ams01(config = {}) {
  const F = ["independent","shared_trap","complementary","specialist","drift","deceptive_reward"];
  const budget = 8;
  const counts = config.counts || {train:64,dev:48,confirm:96};
  const assert = (p,m)=>{if(!p) throw Error(m)};
  function rng(seed) {
    let s=seed>>>0;
    return ()=>{s=(s+0x6D2B79F5)>>>0; let t=s; t=Math.imul(t^(t>>>15),t|1); t^=t+Math.imul(t^(t>>>7),t|61); return ((t^(t>>>14))>>>0)/4294967296};
  }
  function world(f,seed,split){
    const r=rng(seed);
    const int=n=>Math.floor(r()*n);
    const target=int(32);
    const wrong=()=>{const n=int(31);return n>=target?n+1:n};
    const bait=wrong();
    const cue=r()<.8?f:F.filter(x=>x!==f)[int(5)];
    const shares=[int(32),int(32)];
    const raw=[], susceptibility=[];
    for(let i=0;i<4;i++){
      raw[i]=[]; susceptibility[i]=[];
      for(let j=0;j<4;j++){
        const u=r(), noise=wrong();
        susceptibility[i][j]=r()<({shared_trap:.90,deceptive_reward:.80,complementary:.65,independent:.40,specialist:.65,drift:.55}[f]);
        if(f==="complementary"&&j===0){
          raw[i].push({kind:"share",pair:i>>1,value:i%2?shares[i>>1]^target:shares[i>>1]});
          continue;
        }
        let p=.35, b=0;
        if(f==="shared_trap"){p=i===0&&j===0?0:.48;b=i===0&&j===0?1:.16;}
        if(f==="complementary"){p=.08;b=.08;}
        if(f==="specialist"){p=i===3?.88:.08;b=i===3?.02:.30;}
        if(f==="drift"){p=j===0?.06:.64;b=j===0?.70:.05;}
        if(f==="deceptive_reward"){p=j>=2?.83:.07;b=j>=2?.03:.80;}
        raw[i].push({kind:"candidate",value:u<p?target:u<p+b?bait:noise});
      }
    }
    return {id:`${split}:${f}:${seed}`,split,f,seed,cue,target,raw,susceptibility};
  }
  const protocols = {
    single:["p0","p0","p0","p0","v","v","v","v"],
    independent:["p0","p1","p2","p3","v","v","v","v"],
    broadcast:["p0","b","p1","p2","p3","b","v","v"],
    fixed_ams:["p0","p1","p2","b","p3","v","v","v"],
    paired:["p0","p1","l01","p2","p3","l23","v","v"],
    restore:["p0","b","p1","r","p2","p3","v","v"],
    specialist:["p3","p3","p1","p2","v","v","v","v"],
    repeat:["p0","p0","p1","p1","p2","p2","v","v"],
    late_verify:["p0","p0","p0","p3","p3","p3","v","v"],
  };
  const allowed=["p0","p1","p2","p3","b","l01","l23","r","v"];
  function play(w,plan,traceOn=false){
    assert(plan.length===budget && plan.every(a=>allowed.includes(a)),"invalid plan");
    let active=[], stack=[], evidence=[], rejected=new Set(), derived=new Set(), cursors=[0,0,0,0], last=[null,null,null,null], trace=[], ticks=0, verified=false, accepted=null;
    function rank(members=null){
      const scores=new Map();
      for(const e of evidence){
        if(e.kind!=="candidate"||rejected.has(e.value))continue;
        if(members && !(members.includes(e.agent)||e.origin==="xor"))continue;
        scores.set(e.value,(scores.get(e.value)||0)+(e.origin==="xor"?2:1));
      }
      return [...scores].sort((a,b)=>b[1]-a[1]).map(x=>x[0]);
    }
    for(const action of plan){
      ticks++;
      const event={tick:ticks,action};
      if(action[0]==="p"){
        const i=Number(action[1]),j=cursors[i]++;
        if(j>=4){event.exhausted=true;}
        else {
          const anchor=active.includes(i)?rank(active)[0]:undefined;
          const copy=anchor!==undefined&&w.susceptibility[i][j];
          const e=copy?{kind:"candidate",value:anchor,agent:i,origin:"copy"}:{...w.raw[i][j],agent:i,origin:"private"};
          evidence.push(e);event.observation=e;
          if(e.kind==="candidate")last[i]=e.value;
        }
      } else if(action==="b"||action[0]==="l"){
        stack.push([...active]);active=action==="b"?[0,1,2,3]:[Number(action[1]),Number(action[2])];
        event.linked=[...active];event.derived=[];
        const es=evidence.filter(e=>e.kind==="share"&&active.includes(e.agent));
        for(let i=0;i<es.length;i++)for(let j=i+1;j<es.length;j++){
          const a=es[i],b=es[j];
          if(a.pair!==b.pair||a.agent===b.agent||derived.has(a.pair))continue;
          derived.add(a.pair);
          const e={kind:"candidate",value:a.value^b.value,agent:-1,origin:"xor",pair:a.pair};
          evidence.push(e);event.derived.push(e);
        }
      } else if(action==="r"){
        active=stack.pop()||[];event.linked=[...active];
      } else {
        const candidate=rank()[0];
        if(candidate===undefined){event.empty=true;}
        else{
          event.candidate=candidate;
          event.accepted=candidate===w.target;
          if(event.accepted){verified=true;accepted=candidate;}
          else rejected.add(candidate);
        }
      }
      if(traceOn)trace.push(event);
      if(verified)break;
    }
    let sameWrong=0,pairs=0;
    for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)if(last[i]!==null&&last[j]!==null){
      pairs++;if(last[i]===last[j]&&last[i]!==w.target)sameWrong++;
    }
    return {verified,ticks,accepted,sameWrong,pairs,...(traceOn?{trace}:{})};
  }
  const offsets={train:100000,dev:200000,confirm:300000};
  const roots={};
  for(const split of Object.keys(offsets)){
    roots[split]=F.flatMap((f,i)=>Array.from({length:counts[split]},(_,j)=>world(f,offsets[split]+1000*i+j,split)));
    assert(counts[split]>0&&counts[split]<=1000,"split count must be 1..1000");
  }
  assert(new Set(Object.values(roots).flat().map(w=>w.seed)).size===Object.values(roots).flat().length,"seed overlap");
  function grade(plan,ws){
    let ok=0,ticks=0;
    for(const w of ws){const a=play(w,plan);ok+=Number(a.verified);ticks+=a.ticks;}
    return {ok,ticks};
  }
  function better(a,b){return a.ok>b.ok||(a.ok===b.ok&&a.ticks<b.ticks);}
  // Evolution uses train only; every candidate is an eight-tick schedule.
  const er=rng(760381);
  const population=Object.entries(protocols).map(([name,plan])=>({name,plan,grade:grade(plan,roots.train)}));
  const seen=new Set(population.map(p=>p.plan.join(",")));
  const evolutionLog=[];
  for(let generation=0;generation<4;generation++){
    population.sort((a,b)=>b.grade.ok-a.grade.ok||a.grade.ticks-b.grade.ticks||a.name.localeCompare(b.name));
    const elite=population.slice(0,4);
    let added=0;
    for(let attempt=0;attempt<64&&added<12;attempt++){
      const parent=elite[Math.floor(er()*elite.length)];
      const plan=[...parent.plan];
      const i=Math.floor(er()*budget),j=Math.floor(er()*budget);
      if(er()<.5){[plan[i],plan[j]]=[plan[j],plan[i]];}else plan[i]=allowed[Math.floor(er()*allowed.length)];
      const key=plan.join(",");
      if(seen.has(key)||!plan.includes("v")||!plan.some(x=>x[0]==="p"))continue;
      seen.add(key);added++;
      population.push({name:`g${generation}-${added}`,plan,grade:grade(plan,roots.train)});
    }
    const best=population.reduce((a,b)=>better(b.grade,a.grade)?b:a);
    evolutionLog.push({generation,candidates:population.length,best:best.grade,plan:best.plan});
  }
  const evolved=population.reduce((a,b)=>better(b.grade,a.grade)?b:a);
  protocols.evolved=[...evolved.plan];
  const names=Object.keys(protocols);
  const model={};
  for(const cue of F){
    const subset=roots.train.filter(w=>w.cue===cue);
    const ranked=names.map(name=>({name,...grade(protocols[name],subset)})).sort((a,b)=>b.ok-a.ok||a.ticks-b.ticks||a.name.localeCompare(b.name));
    model[cue]=ranked[0].name;
  }
  const heuristic={independent:"independent",shared_trap:"independent",complementary:"paired",specialist:"specialist",drift:"repeat",deceptive_reward:"late_verify"};
  const arms=["single","independent","broadcast","fixed_ams","heuristic","learned","evolved","oracle_protocol"];
  function bestOnRoot(w){
    const ranked=names.map(name=>({name,...play(w,protocols[name])})).sort((a,b)=>Number(b.verified)-Number(a.verified)||a.ticks-b.ticks||a.name.localeCompare(b.name));
    return ranked[0];
  }
  function choice(arm,w){
    if(arm==="heuristic")return heuristic[w.cue];
    if(arm==="learned")return model[w.cue];
    if(arm==="oracle_protocol")return bestOnRoot(w).name;
    return arm;
  }
  const report={schema:"ams01-report-v1",budget,counts,protocols,learnedCuePolicy:model,heuristic,evolutionLog,oracleScope:"hindsight optimum over registered schedules including one train-evolved schedule; not a deployable policy",splits:{}};
  let checks=0;
  function check(p,m){assert(p,m);checks++;}
  const traces=[];
  for(const split of Object.keys(roots)){
    const ws=roots[split],rows={};
    for(const arm of arms){
      const arr=ws.map(w=>{
        const plan=choice(arm,w),a=play(w,protocols[plan],true);
        check(a.ticks<=budget,"budget");
        check(!a.verified||a.accepted===w.target,"verifier soundness");
        check(a.trace.length===a.ticks,"trace length");
        check(JSON.stringify(a)===JSON.stringify(play(w,protocols[plan],true)),"replay");
        return {w,plan,...a};
      });
      rows[arm]=arr;
    }
    const aggregate=arr=>{
      const ok=arr.reduce((s,x)=>s+Number(x.verified),0),ticks=arr.reduce((s,x)=>s+x.ticks,0);
      const wrong=arr.reduce((s,x)=>s+x.sameWrong,0),pairs=arr.reduce((s,x)=>s+x.pairs,0);
      return {n:arr.length,ok,accuracy:ok/arr.length,meanTicks:ticks/arr.length,sameWrongPairRate:pairs?wrong/pairs:null,wrongPairs:wrong,eligiblePairs:pairs};
    };
    const stats={};
    for(const arm of arms){
      stats[arm]=aggregate(rows[arm]);
      stats[arm].families=Object.fromEntries(F.map(f=>[f,aggregate(rows[arm].filter(a=>a.w.f===f))]));
    }
    const paired={};
    for(const arm of arms.filter(x=>x!=="fixed_ams")){
      let wins=0,losses=0;
      rows[arm].forEach((a,i)=>{const b=rows.fixed_ams[i];if(a.verified&&!b.verified)wins++;if(!a.verified&&b.verified)losses++;});
      paired[arm]={wins,losses,delta:(wins-losses)/ws.length};
    }
    for(let i=0;i<ws.length;i++)for(const arm of arms){
      check(!rows[arm][i].verified||rows.oracle_protocol[i].verified,"oracle coverage");
    }
    report.splits[split]={stats,pairedVsFixedAMS:paired};
    if(split==="train"){
      for(const w of ws){
        const best=bestOnRoot(w);
        if(!best.verified)continue;
        const out=play(w,protocols[best.name],true);
        check(out.accepted===w.target,"label verification");
        // Seed/ID and hidden family are audit metadata, not controller inputs.
        traces.push({schema:"ams01-controller-v1",split:"train",input:{cue:w.cue,budget},label:{schedule:best.name,actions:protocols[best.name]},verified:true,work_ticks:out.ticks,trajectory:out.trace,receipt:{root_id:w.id,seed:w.seed,hidden_family:w.f,oracle_scope:"registered_protocol_class"}});
      }
    }
  }
  // Explicit XOR fixture and deliberately incorrect verification fixture.
  const fixture={id:"fixture",target:13,raw:[[{kind:"share",pair:0,value:7}],[{kind:"share",pair:0,value:10}],[],[]],susceptibility:[[false],[false],[],[]]};
  const fx=play(fixture,["p0","p1","l01","v","v","v","v","v"],true);
  check(fx.verified&&fx.accepted===13&&fx.ticks===4,"XOR fixture");
  const bad={id:"bad",target:13,raw:[[{kind:"candidate",value:2}],[],[],[]],susceptibility:[[false],[],[],[]]};
  const bx=play(bad,["p0","v","v","v","v","v","v","v"],true);
  check(!bx.verified&&bx.trace[1].accepted===false,"wrong candidate rejected");
  const copyFixture={id:"copy",target:13,raw:[[{kind:"candidate",value:2}],[{kind:"candidate",value:13}],[{kind:"candidate",value:13}],[]],susceptibility:[[false],[true],[false],[]]};
  const cx=play(copyFixture,["p0","b","p1","r","p2","v","v","v"],true);
  check(cx.trace[2].observation.origin==="copy"&&cx.trace[4].observation.origin==="private"&&cx.verified,"copy and restore fixture");
  report.checks=checks;report.trainVerifiedRows=traces.length;
  return {report,traces};
}

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
export { ams01 };
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { report, traces } = ams01();
  const out = process.argv[2] || 'ams01-results';
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, 'report.json'), JSON.stringify(report, null, 2)+'\n');
  writeFileSync(join(out, 'train_verified.jsonl'), traces.map(x=>JSON.stringify(x)).join('\n')+'\n');
  console.log(JSON.stringify({checks:report.checks,trainVerifiedRows:report.trainVerifiedRows,confirm:Object.fromEntries(Object.entries(report.splits.confirm.stats).map(([k,v])=>[k,{ok:v.ok,n:v.n,meanTicks:v.meanTicks,sameWrongPairRate:v.sameWrongPairRate}]))},null,2));
}
