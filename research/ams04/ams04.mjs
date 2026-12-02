// AMS-04: within-state pairwise preferences and link masks.
import {ams02} from '../ams02/ams02.mjs';
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
function ams04(env){
 const {makeWorld,initial,view,step,legal,rank,group,cost,availableShares,heuristic,baselines,rng,budget}=env;
 const F=["independent","shared_trap","complementary","specialist","drift","deceptive","delayed_share","poisoned_share"];
 const O=["staggered_cross","late_poison","mixed_drift","asymmetric_decoy"];
 const prices=[1,2,3],lambda=.035;
 function root(f,seed,split){
  const b={staggered_cross:"cross_share",late_poison:"poisoned_share",mixed_drift:"drift",asymmetric_decoy:"delayed_share"}[f]||f;
  const w=makeWorld(b,seed,split,1),r=rng(seed+49019);
  function move(i,to){const j=w.raw[i].findIndex(x=>x.kind==="share");if(j>=0)[w.raw[i][j],w.raw[i][to]]=[w.raw[i][to],w.raw[i][j]];}
  if(f==="staggered_cross")for(let i=0;i<4;i++)move(i,i<2?0:2);
  if(f==="late_poison")for(let i=0;i<4;i++)move(i,2);
  if(f==="mixed_drift"){const pair=Math.floor(r()*2),share=Math.floor(r()*32);w.raw[2*pair][1]={kind:"share",tag:0,value:share};w.raw[2*pair+1][2]={kind:"share",tag:0,value:share^w.target};}
  if(f==="asymmetric_decoy"){const bait=(w.target+1+Math.floor(r()*31))%32;for(let i=0;i<4;i++){move(i,i%2?2:1);w.raw[i][0]={kind:"candidate",value:bait};}}
  return {...w,id:`${split}:${f}:${seed}`,f};
 }
 const specs={train:[F,1210000,20],dev:[F,1310000,10],confirm:[F,1410000,24],ood:[O,1510000,36]};
 const worlds={};
 for(const [s,[fs,base,n]] of Object.entries(specs))worlds[s]=fs.flatMap((f,i)=>Array.from({length:n},(_,j)=>root(f,base+1000*i+j,s))).flatMap(w=>prices.map(t=>({...w,tariff:t})));
 const clone=s=>({...s,active:[...s.active],cursors:[...s.cursors],evidence:[...s.evidence],rejected:[...s.rejected],history:[...s.history]});
 function ready(s,xs){
  return xs.filter(a=>a==="b"||a[0]==="l").map(a=>({a,n:availableShares(s,group(a)).length})).filter(v=>v.n&&s.spent+cost(s,v.a)<budget).sort((a,b)=>b.n-a.n||group(a.a).length-group(b.a).length)[0]?.a;
 }
 function allowed(s,mask){const xs=legal(s);return mask?xs.filter(a=>a==="v"||a[0]==="p"||a==="r"||availableShares(s,group(a)).length>0&&s.spent+cost(s,a)<budget):xs;}
 function probe(s,xs,deep){return xs.filter(a=>a[0]==="p").sort((a,b)=>deep?Number(s.cursors[+a[1]]>=3)-Number(s.cursors[+b[1]]>=3)||s.cursors[+b[1]]-s.cursors[+a[1]]:s.cursors[+a[1]]-s.cursors[+b[1]])[0];}
 function greedy(s){const xs=legal(s);return xs.includes("v")?"v":ready(s,xs)||probe(s,xs,false)||xs[0]||null;}
 function depth(s){
  const xs=legal(s),top=rank(s)[0],left=budget-s.spent;
  if(!xs.length)return null;
  if(top?.xor&&xs.includes("v"))return "v";
  const link=ready(s,xs);if(link)return link;
  if(xs.includes("v")&&(left<=2||top.support>=2&&!s.rejected.length))return "v";
  const pending=s.evidence.some(e=>e.kind==="share"&&!s.evidence.some(d=>d.origin==="xor"&&d.tag===e.tag));
  if(pending||s.rejected.length){const a=probe(s,xs,true);if(a)return a;}
  if(xs.includes("v")&&s.cursors.reduce((a,b)=>a+b,0)>=4)return "v";
  return probe(s,xs,false)||xs[0];
 }
 function vector(s,a){
  const top=rank(s)[0],left=(budget-s.spent)/budget;
  const pending=s.evidence.filter(e=>e.kind==="share"&&!s.evidence.some(d=>d.origin==="xor"&&d.tag===e.tag));
  const c=a[0]==="p"?0:a==="v"?1:a==="r"?3:2;
  const common=[1,left,s.tariff/3,s.cursors.reduce((a,b)=>a+b,0)/16,s.rejected.length/4,Number(!top),Math.min(top?.support||0,6)/6,(top?.diversity||0)/4,Number(!!top?.xor),pending.length/4,Number(pending.length>0),s.active.length/4,Number(s.history.at(-1)?.action==="v"),Number(left<=.3)];
  const x=Array(74).fill(0);x.splice(c*14,14,...common);
  if(c===0){const i=+a[1],d=s.cursors[i],own=s.evidence.filter(e=>e.agent===i);x.splice(56,9,d/4,Number(d===0),Number(d===1),Number(d===2),Number(i===3),Number(s.active.includes(i)),Number(own.some(e=>e.kind==="share")),Number(own.some(e=>e.kind==="candidate"&&s.rejected.includes(e.value))),Number(own.some(e=>e.value===top?.value)));}
  if(c===2){const m=group(a),n=availableShares(s,m).length;x.splice(65,7,n/2,Number(n>0),m.length/4,pending.filter(e=>m.includes(e.agent)).length/4,Number(!!rank(s,m)[0]),cost(s,a)/3,Number(budget-s.spent>cost(s,a)));}
  x[72]=Number(c===0&&pending.length>0&&s.cursors[+a[1]]>=1);x[73]=Number(c===1&&top?.xor);
  return x;
 }
 function score(w,x){let n=0;for(let i=0;i<x.length;i++)n+=w[i]*x[i];return n;}
 function policy(w,mask,force=false){return s=>{const xs=allowed(s,mask);if(!xs.length)return null;if(force&&rank(s)[0]?.xor&&xs.includes("v"))return "v";if(force){const a=ready(s,xs);if(a)return a;}return xs.map(a=>[a,score(w,vector(s,a))]).sort((a,b)=>b[1]-a[1])[0][0];};}
 function finish(w,s,p){while(!s.verified&&s.spent<budget){const a=p(view(s));if(a===null)break;step(w,s,a);}return Number(s.verified)-lambda*s.spent;}
 function labels(w,s,cs){return legal(s).map(a=>{const after=clone(s);step(w,after,a);let q=0;for(const p of cs)q+=finish(w,clone(after),p)+lambda*s.spent;return {a,q:q/cs.length,x:vector(s,a)};});}
 function run(w,p,trace=false){const s=initial(w.tariff),steps=[];while(!s.verified&&s.spent<budget){const o=view(s),a=p(o);if(a===null)break;const e=step(w,s,a);if(trace)steps.push({observation:o,action:a,outcome:e});}return{ok:Number(s.verified),accepted:s.accepted,spent:s.spent,links:s.history.filter(e=>e.action==="b"||e.action[0]==="l").length,...(trace?{steps}:{})};}
 const examples=[],rounds=[];let weights=Array(74).fill(0);
 function fit(rows){
  const w=Array(74).fill(0),r=rng(72001);
  for(let ep=0;ep<10;ep++){const order=Array.from({length:rows.length},(_,i)=>i);for(let j=order.length-1;j>0;j--){const k=Math.floor(r()*(j+1));[order[j],order[k]]=[order[k],order[j]];}
   const eta=.055/Math.sqrt(ep+1);
   for(const i of order){const row=rows[i],best=row.reduce((a,b)=>b.q>a.q?b:a),cmp=row.filter(v=>best.q-v.q>.025);if(!cmp.length)continue;
    for(const b of cmp){const diff=score(w,best.x)-score(w,b.x),g=eta*(best.q-b.q)/(1+Math.exp(Math.max(-30,Math.min(30,diff))))/cmp.length;for(let j=0;j<74;j++)w[j]+=g*(best.x[j]-b.x[j]);}
   }for(let j=0;j<74;j++)w[j]*=.998;
  }return w;
 }
 for(let round=0;round<2;round++){
  const prev=policy(weights,true),cs=round?[heuristic,depth,prev]:[heuristic,depth,greedy];let n=0,actions=0;
  for(const w of worlds.train.filter(w=>w.seed%2===round)){const r=rng(w.seed+19*w.tariff+round),s=initial(w.tariff),behavior=round&&r()<.65?prev:r()<.5?depth:heuristic;
   while(!s.verified&&s.spent<budget){const obs=view(s),ls=labels(w,s,cs);if(!ls.length)break;examples.push(ls);n++;actions+=ls.length;const a=behavior(obs);if(a===null)break;step(w,s,a);}
  }weights=fit(examples);rounds.push({round,states:n,actionLabels:actions});
 }
 const policies={single:baselines.single,broadcast:baselines.broadcast,heuristic,depth,greedy,relative:policy(weights,false),relative_masked:policy(weights,true),relative_masked_forced:policy(weights,true,true)};
 function agg(rs){const n=rs.length,ok=rs.reduce((s,x)=>s+x.a.ok,0),spent=rs.reduce((s,x)=>s+x.a.spent,0);return{n,ok,meanSpent:spent/n,utility:(ok-lambda*spent)/n,meanLinks:rs.reduce((s,x)=>s+x.a.links,0)/n};}
 const report={schema:"ams04-report-v1",budget,lambda,rounds,weights,splits:{}},receipts=[];
 let checks=0;const check=(x,m)=>{if(!x)throw Error(m);checks++};
 for(const [split,ws] of Object.entries(worlds)){
  const results={},stats={};
  for(const [name,p] of Object.entries(policies)){
   results[name]=ws.map(w=>{const a=run(w,p,true);check(a.spent<=budget,"budget");check(!a.ok||a.accepted===w.target,"soundness");check(a.steps.every(s=>!["seed","target","raw","f","split","id","cue"].some(k=>Object.hasOwn(s.observation,k))),"public state");if(name==="relative_masked"){check(JSON.stringify(a)===JSON.stringify(run(w,p,true)),"replay");if(split==="train")receipts.push({schema:"ams04-controller-v1",split,verified:!!a.ok,spent:a.spent,steps:a.steps,receipt:{root_id:w.id,seed:w.seed,hidden_family:w.f,tariff:w.tariff}});}return {w,a};});
   const rs=results[name];stats[name]={...agg(rs),families:Object.fromEntries(specs[split][0].map(f=>[f,agg(rs.filter(x=>x.w.f===f))]))};
  }
  const paired={};for(const name of Object.keys(policies).filter(n=>n!=="relative_masked")){let wins=0,losses=0;results.relative_masked.forEach((x,i)=>{const b=results[name][i];wins+=Number(x.a.ok&&!b.a.ok);losses+=Number(!x.a.ok&&b.a.ok);});paired[name]={wins,losses};}
  report.splits[split]={stats,paired};
 }
 report.checks=checks;report.trainEpisodes=receipts.length;report.trainVerified=receipts.filter(r=>r.verified).length;return {report,receipts};
}
export {ams04};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const env=ams02({environmentOnly:true,counts:{train:3,dev:3,confirm:3,ood:3}});const {report,receipts}=ams04(env);const out=process.argv[2]||'ams04-results';mkdirSync(out,{recursive:true});writeFileSync(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');writeFileSync(join(out,'train_episodes.jsonl'),receipts.map(x=>JSON.stringify(x)).join('\n')+'\n');console.log(JSON.stringify({checks:report.checks,rounds:report.rounds,confirm:report.splits.confirm.stats,ood:report.splits.ood.stats},null,2));}
