// AMS-03: train receipt and counterfactual audit. Uses shared AMS-02 transition engine.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {ams02} from '../ams02/ams02.mjs';
const env=ams02({environmentOnly:true,counts:{train:3,dev:3,confirm:3,ood:3}});
const {makeWorld,initial,view,step,legal,rank,group,cost,availableShares,heuristic,budget}=env;
const dir=process.argv[2]||'ams03-results';
const read=n=>JSON.parse(readFileSync(join(dir,n),'utf8'));
const rows=n=>readFileSync(join(dir,n),'utf8').trim().split('\n').map(JSON.parse);
const report=read('report.json'),episodes=rows('train_episodes.jsonl'),qrows=rows('train_q.jsonl');
const families=['independent','shared_trap','complementary','specialist','drift','deceptive','delayed_share','poisoned_share'];
assert.equal(report.schema,'ams03-report-v1');
assert.equal(report.lambda,.035);
assert.deepEqual(report.counts,{train:24,dev:12,confirm:24,ood:36});
assert.equal(report.trainStates,4251);
assert.equal(report.actionLabels,48121);
assert.equal(report.checks,64272);
assert.equal(report.trainEpisodes,576);
assert.equal(report.trainVerified,368);
assert.equal(report.qExportStates,1712);
assert.equal(report.splits.confirm.stats.voi.ok,339);
assert.equal(report.splits.ood.stats.voi.ok,191);
assert.equal(episodes.length,576);
assert.equal(qrows.length,1712);
function target(seed){
 const s=(seed+0x6D2B79F5)>>>0;
 let z=Math.imul(s^(s>>>15),s|1);
 z^=z+Math.imul(z^(z>>>7),z|61);
 return ((z^(z>>>14))>>>0)>>>27;
}
function world(receipt){
 const {seed,hidden_family:f,tariff,root_id:id}=receipt;
 const i=families.indexOf(f);
 assert.ok(i>=0&&Number.isInteger(seed)&&seed>=810000+i*1000&&seed<810024+i*1000);
 assert.ok([1,2,3].includes(tariff));
 assert.equal(id,`train:${f}:${seed}`);
 const w=makeWorld(f,seed,'train',tariff);
 assert.equal(w.target,target(seed));return w;
}
function assertView(o){
 assert.deepEqual(Object.keys(o).sort(),['active','budget','cursors','evidence','history','rejected','spent','tariff','verified']);
}
const episodeMap=new Map();
let verified=0;
for(const row of episodes){
 assert.equal(row.schema,'ams03-controller-v1');assert.equal(row.split,'train');
 const w=world(row.receipt),key=w.id+':'+w.tariff;
 assert.ok(!episodeMap.has(key));episodeMap.set(key,row);
 const s=initial(w.tariff);
 for(const st of row.steps){
   assertView(st.observation);assert.deepEqual(st.observation,view(s));
   assert.ok(legal(s).includes(st.action));
   const e=step(w,s,st.action);assert.deepEqual(st.outcome,e);
   if(e.accepted)assert.equal(e.candidate,target(w.seed));
 }
 assert.equal(s.spent,row.spent);
 assert.equal(s.verified,row.verified);
 if(s.verified)verified++;
 else assert.equal(s.spent,budget);
}
assert.equal(verified,368);
// Reimplement the fixed depth continuation selector from its documented rules.
function depthPolicy(s){
 const xs=legal(s),top=rank(s)[0],left=budget-s.spent;
 if(!xs.length)return null;
 if(top?.xor&&xs.includes('v'))return 'v';
 const links=xs.filter(a=>a==='b'||a[0]==='l').map(a=>[a,availableShares(s,group(a)).length]);
 links.sort((a,b)=>b[1]-a[1]||group(a[0]).length-group(b[0]).length);
 if(links[0]?.[1]&&left>cost(s,links[0][0]))return links[0][0];
 if(top&&xs.includes('v')&&(left<=2||top.support>=2&&!s.rejected.length))return 'v';
 const probes=xs.filter(a=>a[0]==='p');
 const pending=s.evidence.some(e=>e.kind==='share'&&!s.evidence.some(d=>d.origin==='xor'&&d.tag===e.tag));
 if((pending||s.rejected.length)&&probes.length){
   probes.sort((a,b)=>Number(s.cursors[+a[1]]>=2)-Number(s.cursors[+b[1]]>=2)||s.cursors[+b[1]]-s.cursors[+a[1]]);
   return probes[0];
 }
 if(top&&xs.includes('v')&&s.cursors.reduce((a,b)=>a+b,0)>=4)return 'v';
 probes.sort((a,b)=>s.cursors[+a[1]]-s.cursors[+b[1]]);
 return probes[0]||xs[0];
}
const clone=s=>JSON.parse(JSON.stringify(s));
const seen=new Set();
let labels=0;
for(const row of qrows){
 assert.equal(row.schema,'ams03-q-v1');assert.equal(row.split,'train');
 const w=world(row.receipt),key=w.id+':'+w.tariff,ep=episodeMap.get(key);
 assert.ok(ep);const prefix=row.receipt.prefix;
 assert.ok(prefix.length<3&&prefix.length<ep.steps.length);
 assert.deepEqual(prefix,ep.steps.slice(0,prefix.length).map(st=>st.action));
 const qkey=key+':'+prefix.length;assert.ok(!seen.has(qkey));seen.add(qkey);
 const s=initial(w.tariff);for(const a of prefix)step(w,s,a);
 assertView(row.observation);assert.deepEqual(row.observation,view(s));
 assert.deepEqual(row.labels.map(x=>x.action),legal(s));
 for(const lab of row.labels){
   const next=clone(s),event=step(w,next,lab.action);
   const immediate=Number(next.verified)-report.lambda*event.cost;
   let sum=0;
   for(const p of [heuristic,depthPolicy]){
     const end=clone(next);
     while(!end.verified&&end.spent<budget){
       const a=p(view(end));if(a===null)break;step(w,end,a);
     }
     sum+=Number(end.verified)-report.lambda*(end.spent-s.spent);
   }
   assert.ok(Math.abs(lab.immediate-immediate)<1e-10);
   assert.ok(Math.abs(lab.q-sum/2)<1e-10);
   labels++;
 }
}
for(const [key,ep] of episodeMap)for(let j=0;j<Math.min(3,ep.steps.length);j++)assert.ok(seen.has(key+':'+j));
console.log(`AMS-03 receipt audit: ${episodes.length} train episodes (${verified} successes), ${qrows.length} public states, ${labels} independently recomputed action-value labels. Transition engine shared with AMS-02.`);
