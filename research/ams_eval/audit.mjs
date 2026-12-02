// Independent transition and expert-receipt audit for AMS-EVAL-01.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
const dir=process.argv[2]||'ams-eval-results';
const json=n=>JSON.parse(readFileSync(join(dir,n),'utf8'));
const report=json('report.json'),cases=json('public_cases.json');
const rows=readFileSync(join(dir,'train_expert.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
assert.equal(report.schema,'ams-eval-report-v1');
assert.equal(report.checks,22062);assert.equal(report.scenarios,36);assert.equal(report.uniqueCatalogues,12);
assert.equal(cases.length,36);assert.equal(rows.length,144);assert.equal(report.trainingReceipts,144);
assert.equal(report.cases.reduce((s,c)=>s+c.oracleStates,0),77902);
assert.equal(report.splits.confirm.exact.ok,96);assert.equal(report.splits.confirm.exact.utility,8160);
assert.equal(report.splits.structural.exact.ok,192);assert.equal(report.splits.structural.exact.utility,17472);
const byId=new Map(cases.map(c=>[c.id,c]));
assert.equal(byId.size,cases.length);
const empty=()=>({spent:0,cursors:[0,0,0],active:[],evidence:[],rejected:[],accepted:null});
function group(a){return a==='b'?[0,1,2]:a[0]==='l'?[Number(a[1]),Number(a[2])]:[];}
function price(d,a){return a==='b'||a[0]==='l'?d.tariff:1;}
function candidates(s,group=null){
 const scores=Array(8).fill(0);
 for(const e of s.evidence){
  if(e.kind!=='c'||s.rejected.includes(e.value))continue;
  if(group&&e.agents.some(i=>!group.includes(i)))continue;
  scores[e.value]+=e.origin==='xor'?2:1;
 }
 return scores.map((score,v)=>({score,v})).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||a.v-b.v).map(x=>x.v);
}
function allowed(d,s){
 if(s.accepted!==null||s.spent>=d.budget)return [];
 const out=[];
 for(let i=0;i<3;i++)if(s.cursors[i]<2)out.push('p'+i);
 for(const a of ['l01','l02','l12','b'])if(s.evidence.length&&s.spent+price(d,a)<=d.budget&&JSON.stringify(group(a))!==JSON.stringify(s.active))out.push(a);
 if(s.active.length)out.push('r');
 return out.concat(candidates(s).map(v=>'v'+v));
}
function advance(d,h,s,a){
 assert.ok(allowed(d,s).includes(a));
 const n=JSON.parse(JSON.stringify(s));n.spent+=price(d,a);
 if(a[0]==='p'){
  const i=+a[1],j=n.cursors[i]++,hint=h.raw[i][j];
  const leader=n.active.includes(i)?candidates(n,n.active)[0]:undefined;
  n.evidence.push(hint.kind==='c'&&leader!==undefined&&h.copy[i][j]?{kind:'c',value:leader,agents:[i],origin:'copy'}:{...hint,agents:[i],origin:'private'});
 }else if(a[0]==='v'){
  const v=+a.slice(1);if(v===h.target)n.accepted=v;else n.rejected.push(v);
 }else n.active=group(a);
 if(a[0]!=='v'){
  const tags=new Set(n.evidence.filter(e=>e.origin==='xor').map(e=>e.tag));
  const shares=n.evidence.filter(e=>e.kind==='s'&&n.active.includes(e.agents[0]));
  for(let i=0;i<shares.length;i++)for(let j=i+1;j<shares.length;j++){
   const x=shares[i],y=shares[j];if(x.tag===y.tag&&x.agents[0]!==y.agents[0]&&!tags.has(x.tag)){
    tags.add(x.tag);n.evidence.push({kind:'c',value:x.value^y.value,tag:x.tag,agents:[x.agents[0],y.agents[0]].sort(),origin:'xor'});
   }
  }
 }
 assert.ok(n.spent<=d.budget);return n;
}
function canonical(s){
 const e=s.evidence.map(x=>[x.kind,x.value,x.tag??-1,x.agents.join(''),x.origin].join(':')).sort();
 return [s.spent,s.cursors.join(''),s.active.join(''),e.join(';'),[...s.rejected].sort((a,b)=>a-b).join(','),s.accepted??'-'].join('|');
}
const seen=new Set(),totals=new Map();let verified=0;
for(const row of rows){
 assert.equal(row.schema,'ams-eval-expert-v1');assert.equal(row.split,'train');
 const d=byId.get(row.case_id);assert.ok(d&&d.split==='train');
 const i=row.receipt.hypothesis_index,h=d.hypotheses[i];assert.ok(h);assert.equal(row.receipt.target,h.target);
 const id=d.id+':'+i;assert.ok(!seen.has(id));seen.add(id);
 let s=empty(),B=d.hypotheses.map((_,j)=>j);
 for(const st of row.steps){
  const o=st.observation;
  assert.deepEqual(Object.keys(o).sort(),['budget','consistent_hypotheses','legal_actions','prior','schema','state','tariff']);
  assert.equal(o.schema,'ams-eval-public-v1');assert.equal(o.budget,d.budget);assert.equal(o.tariff,d.tariff);
  assert.deepEqual(o.prior,d.hypotheses);assert.deepEqual(o.state,s);assert.deepEqual(o.consistent_hypotheses,B);
  assert.deepEqual(o.legal_actions,[...allowed(d,s),'stop']);
  const next=advance(d,h,s,st.action);assert.deepEqual(next,st.outcome);
  B=B.filter(j=>canonical(advance(d,d.hypotheses[j],s,st.action))===canonical(next));assert.ok(B.includes(i));s=next;
 }
 assert.equal(s.spent,row.spent);assert.equal(s.accepted!==null,row.verified);
 if(row.verified){assert.equal(s.accepted,h.target);verified++;}
 const a=totals.get(d.id)||{n:0,ok:0,spent:0,utility:0,illegal:0};
 a.n++;a.ok+=Number(row.verified);a.spent+=s.spent;a.utility+=100*Number(row.verified)-3*s.spent;totals.set(d.id,a);
}
assert.equal(verified,128);
for(const c of report.cases){
 const d=byId.get(c.id);assert.ok(d);assert.equal(c.tariff,d.tariff);assert.equal(c.budget,d.budget);assert.equal(c.split,d.split);
 assert.equal(d.hypotheses.length,16);assert.equal(c.stats.exact.utility,c.oracleValue);
 for(const a of Object.values(c.stats)){assert.equal(a.n,16);assert.equal(a.illegal,0);assert.ok(a.utility<=c.oracleValue);assert.equal(a.utility,100*a.ok-3*a.spent);}
 if(c.split==='train')assert.deepEqual(totals.get(c.id),c.stats.exact);
}
for(const [split,stats] of Object.entries(report.splits))for(const [name,a] of Object.entries(stats)){
 const cs=report.cases.filter(c=>c.split===split);
 for(const k of ['n','ok','spent','utility','illegal'])assert.equal(a[k],cs.reduce((s,c)=>s+c.stats[name][k],0));
}
console.log(`AMS-EVAL-01: independently replayed ${seen.size} expert receipts (${verified} successes), verified public posterior transitions, costs, report aggregates and exact replay equality.`);
