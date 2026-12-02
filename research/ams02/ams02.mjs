// AMS-02: cue-free adaptive organizational control. Node.js >=18.
function ams02(opts={}){
  const assert=(ok,msg)=>{if(!ok)throw Error(msg)};
  const F=["independent","shared_trap","complementary","specialist","drift","deceptive"];
  const O=["cross_share","delayed_share","moving_specialist","poisoned_share"];
  const budget=10;
  const counts=opts.counts||{train:60,dev:36,confirm:72,ood:72};
  const pairs=["l01","l02","l03","l12","l13","l23"];
  const actionList=["p0","p1","p2","p3","v",...pairs,"b","r"];
  const rng=seed=>{let s=seed>>>0;return()=>{s=(s+0x6D2B79F5)>>>0;let z=s;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return((z^(z>>>14))>>>0)/4294967296}};
  function makeWorld(f,seed,split,tariff){
    const r=rng(seed),int=n=>Math.floor(r()*n);
    const target=int(32),wrong=()=>{const x=int(31);return x>=target?x+1:x},bait=wrong();
    const specialist=f==="moving_specialist"?int(4):3;
    const pairMap=f==="cross_share"?[0,1,1,0]:[0,0,1,1];
    const shares=[int(32),int(32)],poison=f==="poisoned_share"?int(2):-1,poisonValue=wrong();
    const raw=[],susceptible=[];
    for(let i=0;i<4;i++){
      raw[i]=[];susceptible[i]=[];
      for(let j=0;j<4;j++){
        const u=r(),noise=wrong(),c=r();
        const copyProb={independent:.35,shared_trap:.9,complementary:.55,specialist:.6,drift:.55,deceptive:.8,cross_share:.65,delayed_share:.75,moving_specialist:.8,poisoned_share:.7}[f];
        susceptible[i][j]=c<copyProb;
        const shareTime=f==="delayed_share"?1:0;
        if(["complementary","cross_share","delayed_share","poisoned_share"].includes(f)&&j===shareTime){
          const g=pairMap[i],first=pairMap.indexOf(g)===i;
          raw[i].push({kind:"share",tag:g,value:first?shares[g]:shares[g]^(g===poison?poisonValue:target)});
          continue;
        }
        let p=.40,q=.02;
        if(f==="shared_trap"){p=i===0&&j===0?0:.5;q=i===0&&j===0?1:.22}
        if(["complementary","cross_share","poisoned_share"].includes(f)){p=.10;q=.06}
        if(f==="delayed_share"){p=j===0?.03:.20;q=j===0?.8:.08}
        if(f==="specialist"||f==="moving_specialist"){p=i===specialist?.84:.12;q=i===specialist?.03:.36}
        if(f==="drift"){p=j===0?.08:.66;q=j===0?.68:.05}
        if(f==="deceptive"){p=j>=2?.84:.08;q=j>=2?.03:.76}
        raw[i].push({kind:"candidate",value:u<p?target:u<p+q?bait:noise});
      }
    }
    return {id:`${split}:${f}:${seed}`,split,f,seed,tariff,target,raw,susceptible};
  }
  const offsets={train:410000,dev:510000,confirm:610000,ood:710000};
  const worlds={};
  for(const s of Object.keys(offsets)){
    assert(Number.isInteger(counts[s])&&counts[s]>=3&&counts[s]<=999,"bad split count");
    worlds[s]=(s==="ood"?O:F).flatMap((f,i)=>Array.from({length:counts[s]},(_,j)=>makeWorld(f,offsets[s]+1000*i+j,s,1+j%3)));
  }
  const all=Object.values(worlds).flat();
  assert(new Set(all.map(w=>w.seed)).size===all.length,"split overlap");
  function initial(tariff){
    return {budget,tariff,spent:0,active:[],cursors:[0,0,0,0],evidence:[],rejected:[],history:[],verified:false,accepted:null};
  }
  function group(a){return a==="b"?[0,1,2,3]:a.startsWith("l")?[+a[1],+a[2]]:[]}
  const cost=(s,a)=>a==="b"||a.startsWith("l")?s.tariff:1;
  function rank(s,members=null){
    const scores=new Map();
    for(const e of s.evidence){
      if(e.kind!=="candidate"||s.rejected.includes(e.value))continue;
      if(members&&!members.includes(e.agent)&&!(e.origin==="xor"&&e.members.every(i=>members.includes(i))))continue;
      if(!scores.has(e.value))scores.set(e.value,{value:e.value,support:0,agents:new Set(),xor:false});
      const x=scores.get(e.value);
      x.support+=e.origin==="xor"?3:1;
      if(e.origin==="xor"){x.xor=true;for(const i of e.members)x.agents.add(i)}else x.agents.add(e.agent);
    }
    return [...scores.values()].map(x=>({...x,diversity:x.agents.size})).sort((a,b)=>b.support-a.support);
  }
  function availableShares(s,members){
    const seen=new Set(s.evidence.filter(e=>e.origin==="xor").map(e=>e.tag)),hits=[];
    const shares=s.evidence.filter(e=>e.kind==="share"&&members.includes(e.agent));
    for(let i=0;i<shares.length;i++)for(let j=i+1;j<shares.length;j++){
      const a=shares[i],b=shares[j];
      if(a.tag!==b.tag||a.agent===b.agent||seen.has(a.tag))continue;
      seen.add(a.tag);hits.push({kind:"candidate",value:a.value^b.value,origin:"xor",agent:-1,tag:a.tag,members:[a.agent,b.agent]});
    }
    return hits;
  }
  function legal(s,noComm=false){
    if(s.verified||s.spent>=budget)return [];
    return actionList.filter(a=>{
      if(cost(s,a)>budget-s.spent)return false;
      if(a.startsWith("p"))return s.cursors[+a[1]]<4;
      if(a==="v")return rank(s).length>0;
      if(noComm)return false;
      if(a==="r")return s.active.length>0;
      return group(a).join(",")!==s.active.join(",");
    });
  }
  // The public state never contains the generator family, seed, target or raw future hints.
  function view(s){
    return {budget:s.budget,tariff:s.tariff,spent:s.spent,active:[...s.active],cursors:[...s.cursors],
      evidence:s.evidence.map(e=>({...e,...(e.members?{members:[...e.members]}:{})})),rejected:[...s.rejected],
      history:s.history.map(e=>({...e})),verified:s.verified};
  }
  function step(w,s,a){
    assert(legal(s).includes(a),"illegal action");
    const event={action:a,cost:cost(s,a),derived:[]};
    s.spent+=event.cost;
    if(a.startsWith("p")){
      const i=+a[1],j=s.cursors[i]++;
      const raw=w.raw[i][j],anchor=s.active.includes(i)?rank(s,s.active)[0]:undefined;
      const copied=raw.kind==="candidate"&&anchor!==undefined&&w.susceptible[i][j];
      const e=copied?{kind:"candidate",value:anchor.value,agent:i,origin:"copy"}:{...raw,agent:i,origin:"private"};
      s.evidence.push(e);event.observation=e;
    }else if(a==="v"){
      const candidate=rank(s)[0].value;
      event.candidate=candidate;event.accepted=candidate===w.target;
      if(event.accepted){s.verified=true;s.accepted=candidate}else s.rejected.push(candidate);
    }else if(a==="r"){s.active=[]}
    else{s.active=group(a)}
    if(a!=="v"){
      event.derived=availableShares(s,s.active);
      s.evidence.push(...event.derived);
    }
    event.spent=s.spent;
    s.history.push(event);
    return event;
  }
  // Features are action-conditioned and computed only from the public state.
  const featureNames=["probe_bias","probe_remaining","probe_novel","probe_depth","probe_agent3","probe_own_support","probe_unresolved_share","probe_copy_risk","probe_private","probe_no_candidate",
    "verify_bias","verify_remaining","verify_top_support","verify_margin","verify_diversity","verify_xor","verify_candidates","verify_rejections",
    "link_bias","link_tariff","link_ready_pairs","link_pending_shares","link_size","link_copy_risk","link_remaining",
    "isolate_bias","isolate_remaining","isolate_copies","isolate_active"];
  const initialWeights=[.7,.4,.85,.05,.0,.15,.1,-1,.35,.6,
    -.4,-.9,.48,.18,.15,1.0,.08,.2,
    -1.1,-.65,5.2,.2,-.12,-.9,.15,
    -1.8,.5,.5,.1];
  assert(initialWeights.length===featureNames.length,"feature mismatch");
  function features(s,actions){
    const ranked=rank(s),top=ranked[0],margin=(top?.support||0)-(ranked[1]?.support||0),remaining=(budget-s.spent)/budget;
    const shares=s.evidence.filter(e=>e.kind==="share"&&!s.evidence.some(d=>d.origin==="xor"&&d.tag===e.tag));
    const copies=s.evidence.filter(e=>e.origin==="copy").length;
    return actions.map(a=>{
      const x=Array(featureNames.length).fill(0);
      if(a.startsWith("p")){
        const i=+a[1],active=s.active.includes(i),own=s.evidence.filter(e=>e.agent===i&&e.kind==="candidate"&&!s.rejected.includes(e.value));
        const bestOwn=own.length?Math.max(...own.map(e=>own.filter(o=>o.value===e.value).length)):0;
        x.splice(0,10,1,remaining,Number(s.cursors[i]===0),s.cursors[i]/4,Number(i===3),bestOwn/4,Number(shares.length>0&&s.cursors[i]<=1),Number(active&&!!rank(s,s.active)[0]),Number(!active),Number(!top));
      }else if(a==="v"){
        x.splice(10,8,1,remaining,Math.min(top.support,6)/3,Math.min(margin,6)/3,top.diversity/4,Number(top.xor),Math.min(ranked.length,6)/6,s.rejected.length/4);
      }else if(a==="r"){
        x.splice(25,4,1,remaining,Math.min(copies,4)/4,s.active.length/4);
      }else{
        const members=group(a),ready=availableShares(s,members).length;
        x.splice(18,7,1,s.tariff/3,ready,shares.filter(e=>members.includes(e.agent)).length/4,members.length/4,Number(!!rank(s,members)[0]),remaining);
      }
      return x;
    });
  }
  function linear(weights,noComm=false){
    return s=>{
      const actions=legal(s,noComm);
      if(!actions.length)return null;
      const fs=features(s,actions);
      let best=0,bestScore=-Infinity;
      fs.forEach((x,i)=>{let score=0;for(let j=0;j<x.length;j++)score+=x[j]*weights[j];if(score>bestScore){bestScore=score;best=i}});
      return actions[best];
    };
  }
  const pick=(xs,a)=>xs.includes(a)?a:null;
  function leastProbed(s,xs){
    return xs.filter(a=>a.startsWith("p")).sort((a,b)=>s.cursors[+a[1]]-s.cursors[+b[1]])[0]||null;
  }
  function staticPolicy(kind){
    return s=>{
      const xs=legal(s),r=rank(s),probes=s.cursors.reduce((a,b)=>a+b,0),verified=s.history.some(e=>e.action==="v"),linked=s.history.some(e=>e.action==="b"||e.action.startsWith("l"));
      if(!xs.length)return null;
      let a;
      if(kind==="single"){
        a=probes<4?pick(xs,"p0"):null;
      }else if(kind==="independent"){
        a=probes<4?leastProbed(s,xs):null;
      }else if(kind==="broadcast"){
        if(probes===1&&!linked)a=pick(xs,"b");
        if(!a&&probes<4)a=leastProbed(s,xs);
      }else if(kind==="fixed_ams"){
        if(probes===3&&!linked){
          a=xs.filter(x=>x.startsWith("l")||x==="b").sort((a,b)=>availableShares(s,group(b)).length-availableShares(s,group(a)).length)[0];
          if(a&&!availableShares(s,group(a)).length)a=pick(xs,"b");
        }
        if(!a&&probes<4)a=leastProbed(s,xs);
      }
      if(a)return a;
      if(r.length&&xs.includes("v"))return "v";
      return kind==="single"?pick(xs,"p0"):leastProbed(s,xs);
    };
  }
  function heuristic(s){
    const xs=legal(s),ranked=rank(s),top=ranked[0],remaining=budget-s.spent,probes=s.cursors.reduce((a,b)=>a+b,0);
    if(!xs.length)return null;
    if(top&&top.xor&&xs.includes("v"))return "v";
    const link=xs.filter(x=>x.startsWith("l")||x==="b").map(a=>({a,n:availableShares(s,group(a)).length})).sort((a,b)=>b.n-a.n||group(a.a).length-group(b.a).length)[0];
    if(link?.n&&remaining>cost(s,link.a))return link.a;
    if(top&&xs.includes("v")&&(remaining<=3||top.support>=2||probes>=5))return "v";
    if(s.active.length&&xs.includes("r")&&remaining>=3&&rank(s,s.active).length)return "r";
    return leastProbed(s,xs)||pick(xs,"v");
  }
  const baselines={single:staticPolicy("single"),independent:staticPolicy("independent"),broadcast:staticPolicy("broadcast"),fixed_ams:staticPolicy("fixed_ams"),heuristic};
  function play(w,policy,trace=false){
    const s=initial(w.tariff),steps=[];
    while(!s.verified&&s.spent<budget){
      const obs=view(s),a=policy(obs);
      if(a===null)break;
      const e=step(w,s,a);
      if(trace)steps.push({observation:obs,action:a,outcome:e});
    }
    const last=Array(4).fill(null);
    for(const e of s.evidence)if(e.kind==="candidate"&&e.agent>=0)last[e.agent]=e.value;
    let eligible=0,wrong=0;
    for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)if(last[i]!==null&&last[j]!==null){eligible++;if(last[i]===last[j]&&last[i]!==w.target)wrong++}
    return {verified:s.verified,accepted:s.accepted,spent:s.spent,operations:s.history.length,links:s.history.filter(x=>x.action==="b"||x.action.startsWith("l")).length,eligible,wrong,...(trace?{steps}:{})};
  }
  if(opts.environmentOnly) return {makeWorld,initial,view,step,legal,rank,group,cost,availableShares,heuristic,baselines,play,linear,features,initialWeights,rng,budget};
  function grade(weights,noComm=false){
    const policy=linear(weights,noComm);
    let ok=0,spent=0;
    for(const w of worlds.train){const a=play(w,policy);ok+=Number(a.verified);spent+=a.spent}
    return {ok,spent};
  }
  const compare=(a,b)=>b.grade.ok-a.grade.ok||a.grade.spent-b.grade.spent||a.index-b.index;
  function fit(noComm=false){
    const r=rng(noComm?838839:838838);
    const candidates=[{weights:[...initialWeights],grade:grade(initialWeights,noComm),index:0}];
    const log=[];
    for(let gen=0;gen<6;gen++){
      candidates.sort(compare);
      const elites=candidates.slice(0,Math.min(4,candidates.length));
      for(let k=0;k<12;k++){
        const w=[...elites[Math.floor(r()*elites.length)].weights];
        const scale=gen<3?1.35:.60;
        const n=2+Math.floor(r()*8);
        for(let j=0;j<n;j++){const i=Math.floor(r()*w.length);w[i]=Math.max(-12,Math.min(12,w[i]+(r()*2-1)*scale))}
        candidates.push({weights:w,grade:grade(w,noComm),index:candidates.length});
      }
      candidates.sort(compare);
      log.push({generation:gen+1,evaluated:candidates.length,best:candidates[0].grade});
    }
    return {weights:candidates[0].weights,log};
  }
  const learned=fit(),ablation=fit(true);
  const policies={...baselines,initial_linear:linear(initialWeights),learned:linear(learned.weights),learned_comm_disabled:linear(learned.weights,true),trained_no_comm:linear(ablation.weights,true)};
  const names=Object.keys(policies);
  const report={schema:"ams02-report-v1",budget,counts,features:featureNames,initialWeights,learned,ablation,oracleScope:"hindsight upper envelope over evaluated policies only; no sequential optimality claim",splits:{}};
  let checks=0;
  const check=(ok,msg)=>{assert(ok,msg);checks++};
  const traces=[];
  function summarize(rows){
    let ok=0,spent=0,ops=0,links=0,eligible=0,wrong=0;
    for(const r of rows){ok+=Number(r.a.verified);spent+=r.a.spent;ops+=r.a.operations;links+=r.a.links;eligible+=r.a.eligible;wrong+=r.a.wrong}
    return {n:rows.length,ok,accuracy:ok/rows.length,meanSpent:spent/rows.length,meanOperations:ops/rows.length,meanLinks:links/rows.length,wrongPairRate:eligible?wrong/eligible:null,eligiblePairs:eligible};
  }
  for(const [split,ws] of Object.entries(worlds)){
    const rows={};
    for(const name of names){
      rows[name]=ws.map(w=>{
        const a=play(w,policies[name],true);
        check(a.spent<=budget,"budget");
        check(!a.verified||a.accepted===w.target,"soundness");
        check(JSON.stringify(a)===JSON.stringify(play(w,policies[name],true)),"deterministic replay");
        check(a.steps.every(e=>Object.keys(e.observation).sort().join(",")==="active,budget,cursors,evidence,history,rejected,spent,tariff,verified"),"public input boundary");
        check(a.steps.every(e=>!["seed","target","f","raw","split","cue","id"].some(k=>Object.hasOwn(e.observation,k))),"no hidden keys");
        if(split==="train"&&name==="learned"&&a.verified){
          traces.push({schema:"ams02-controller-v1",split:"train",verified:true,spent:a.spent,steps:a.steps,receipt:{root_id:w.id,seed:w.seed,hidden_family:w.f,tariff:w.tariff,source:"train_policy_success"}});
        }
        return {w,a};
      });
    }
    rows.policy_oracle=ws.map((w,i)=>names.map(n=>rows[n][i]).sort((a,b)=>Number(b.a.verified)-Number(a.a.verified)||a.a.spent-b.a.spent)[0]);
    const stats={};
    for(const [name,rs] of Object.entries(rows)){
      stats[name]={...summarize(rs),families:Object.fromEntries((split==="ood"?O:F).map(f=>[f,summarize(rs.filter(r=>r.w.f===f))])),
      tariffs:Object.fromEntries([1,2,3].map(t=>[t,summarize(rs.filter(r=>r.w.tariff===t))]))};
    }
    const paired={};
    for(const name of ["heuristic","fixed_ams","initial_linear","trained_no_comm","learned_comm_disabled"]){
      let wins=0,losses=0;
      rows.learned.forEach((r,i)=>{const b=rows[name][i].a;if(r.a.verified&&!b.verified)wins++;if(!r.a.verified&&b.verified)losses++});
      paired[name]={wins,losses,delta:(wins-losses)/ws.length};
    }
    report.splits[split]={stats,learnedPaired:paired};
  }
  // Exact fixture: XOR collaboration and expensive tariff, independently of the generator.
  const fixture={target:13,tariff:3,raw:[[{kind:"share",tag:0,value:7}],[],[],[{kind:"share",tag:0,value:10}]],susceptible:[[false],[],[],[false]]};
  const fs=initial(3);
  step(fixture,fs,"p0");step(fixture,fs,"p3");const link=step(fixture,fs,"l03");const v=step(fixture,fs,"v");
  check(link.derived[0].value===13&&v.accepted&&fs.spent===6,"cross-pair weighted-cost fixture");
  check(!Object.hasOwn(view(fs),"target"),"target hidden");
  const fail={target:13,tariff:1,raw:[[{kind:"candidate",value:2}],[],[],[]],susceptible:[[false],[],[],[]]};
  const bad=initial(1);step(fail,bad,"p0");const bv=step(fail,bad,"v");
  check(bv.accepted===false&&!legal(bad).includes("v")&&bad.rejected[0]===2,"false proposal rejection");
  const a=initial(3);a.spent=8;check(!legal(a).includes("b")&&legal(a).includes("p0"),"tariff budget gate");
  report.checks=checks;report.trainVerifiedRows=traces.length;
  return {report,traces};
}

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
export { ams02 };
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { report, traces } = ams02();
  const out = process.argv[2] || 'ams02-results';
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, 'report.json'), JSON.stringify(report,null,2)+'\n');
  writeFileSync(join(out, 'train_verified.jsonl'), traces.map(x=>JSON.stringify(x)).join('\n')+'\n');
  console.log(JSON.stringify({checks:report.checks,trainVerifiedRows:report.trainVerifiedRows,results:Object.fromEntries(Object.entries(report.splits).map(([s,v])=>[s,Object.fromEntries(Object.entries(v.stats).map(([k,a])=>[k,{ok:a.ok,n:a.n,meanSpent:a.meanSpent}]))]))},null,2));
}
