// Independent reconstruction of AMS-02 train receipts; Node.js >=18.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
const dir=process.argv[2]||'ams02-results';
const report=JSON.parse(readFileSync(join(dir,'report.json'),'utf8'));
const rows=readFileSync(join(dir,'train_verified.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
const families=['independent','shared_trap','complementary','specialist','drift','deceptive'];
assert.equal(report.schema,'ams02-report-v1');
assert.equal(report.budget,10);
assert.deepEqual(report.counts,{train:60,dev:36,confirm:72,ood:72});
assert.equal(report.trainVerifiedRows,343);
assert.equal(rows.length,343);
assert.equal(report.checks,58324);
assert.equal(report.splits.confirm.stats.learned.ok,406);
assert.equal(report.splits.ood.stats.learned.ok,217);
const ids=new Set();
function reconstruct(seed,f){
  let state=seed>>>0;
  function next(){
    state=(state+0x6D2B79F5)>>>0;
    let x=Math.imul(state^(state>>>15),state|1);
    x^=x+Math.imul(x^(x>>>7),x|61);
    return ((x^(x>>>14))>>>0)/2**32;
  }
  const target=Math.floor(next()*32);
  function wrong(){let v=Math.floor(next()*31);return v>=target?v+1:v;}
  const bait=wrong(),shares=[Math.floor(next()*32),Math.floor(next()*32)];
  wrong(); // Generator consumes a poison value even in train families.
  const raw=[],copy=[];
  const susceptibility=[.35,.90,.55,.60,.55,.80][families.indexOf(f)];
  for(let i=0;i<4;i++){
    raw[i]=[];copy[i]=[];
    for(let j=0;j<4;j++){
      const u=next(),noise=wrong();copy[i][j]=next()<susceptibility;
      if(f==='complementary'&&j===0){
        const tag=i>>1;
        raw[i].push({kind:'share',tag,value:i%2?shares[tag]^target:shares[tag]});
        continue;
      }
      let p=.4,q=.02;
      switch(f){
        case 'shared_trap': p=i===0&&j===0?0:.5;q=i===0&&j===0?1:.22;break;
        case 'complementary':p=.10;q=.06;break;
        case 'specialist':p=i===3?.84:.12;q=i===3?.03:.36;break;
        case 'drift':p=j===0?.08:.66;q=j===0?.68:.05;break;
        case 'deceptive':p=j>=2?.84:.08;q=j>=2?.03:.76;break;
      }
      raw[i].push({kind:'candidate',value:u<p?target:u<p+q?bait:noise});
    }
  }
  return {target,raw,copy};
}
function leading(evidence,rejected,members){
  const score=new Map();
  for(const e of evidence){
    if(e.kind!=='candidate'||rejected.includes(e.value))continue;
    if(members&&!members.includes(e.agent)&&!(e.origin==='xor'&&e.members.every(i=>members.includes(i))))continue;
    score.set(e.value,(score.get(e.value)||0)+(e.origin==='xor'?3:1));
  }
  let best,high=0;
  for(const [v,n] of score)if(n>high){high=n;best=v;}
  return best;
}
for(const row of rows){
  assert.equal(row.schema,'ams02-controller-v1');
  assert.equal(row.split,'train');
  assert.equal(row.verified,true);
  const {seed,hidden_family:f,root_id:id,tariff,source}=row.receipt;
  const i=families.indexOf(f),j=seed-410000-i*1000;
  assert.ok(i>=0&&Number.isInteger(j)&&j>=0&&j<60);
  assert.equal(tariff,1+j%3);
  assert.equal(id,`train:${f}:${seed}`);
  assert.equal(source,'train_policy_success');
  assert.ok(!ids.has(id));ids.add(id);
  const {target,raw,copy}=reconstruct(seed,f);
  const s={budget:10,tariff,spent:0,active:[],cursors:[0,0,0,0],evidence:[],rejected:[],history:[],verified:false};
  for(const [k,st] of row.steps.entries()){
    assert.deepEqual(st.observation,s);
    assert.equal(s.verified,false);
    const a=st.action;
    assert.ok(/^(p[0-3]|v|l01|l02|l03|l12|l13|l23|b|r)$/.test(a));
    const charge=a==='b'||a[0]==='l'?tariff:1;
    const event={action:a,cost:charge,derived:[]};
    s.spent+=charge;assert.ok(s.spent<=10);
    if(a[0]==='p'){
      const agent=Number(a[1]),depth=s.cursors[agent]++;
      assert.ok(depth<4);
      const hint=raw[agent][depth];
      const anchor=s.active.includes(agent)?leading(s.evidence,s.rejected,s.active):undefined;
      const copied=hint.kind==='candidate'&&anchor!==undefined&&copy[agent][depth];
      const e=copied?{kind:'candidate',value:anchor,agent,origin:'copy'}:{...hint,agent,origin:'private'};
      event.observation=e;s.evidence.push(e);
    }else if(a==='v'){
      const candidate=leading(s.evidence,s.rejected,null);
      assert.notEqual(candidate,undefined);
      event.candidate=candidate;event.accepted=candidate===target;
      if(event.accepted){s.verified=true;assert.equal(k,row.steps.length-1);}
      else s.rejected.push(candidate);
    }else if(a==='r'){
      assert.ok(s.active.length>0);s.active=[];
    }else{
      const newGroup=a==='b'?[0,1,2,3]:[Number(a[1]),Number(a[2])];
      assert.notDeepEqual(s.active,newGroup);s.active=newGroup;
    }
    if(a!=='v'){
      const pending=s.evidence.filter(e=>e.kind==='share'&&s.active.includes(e.agent));
      const tags=new Set(s.evidence.filter(e=>e.origin==='xor').map(e=>e.tag));
      for(let m=0;m<pending.length;m++)for(let n=m+1;n<pending.length;n++){
        const x=pending[m],y=pending[n];
        if(x.tag!==y.tag||x.agent===y.agent||tags.has(x.tag))continue;
        tags.add(x.tag);
        event.derived.push({kind:'candidate',value:x.value^y.value,origin:'xor',agent:-1,tag:x.tag,members:[x.agent,y.agent]});
      }
      s.evidence.push(...event.derived);
    }
    event.spent=s.spent;s.history.push(event);
    assert.deepEqual(st.outcome,event);
  }
  assert.equal(s.verified,true);
  assert.equal(s.spent,row.spent);
}
console.log(`AMS-02: independently reconstructed all ${ids.size} unique successful train trajectories, including raw hints, copying, XOR derivation, costs, public states and verification.`);
