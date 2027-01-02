import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {ams02} from '../ams02/ams02.mjs';
const {makeWorld,initial,view,step,legal,budget}=ams02({environmentOnly:true,counts:{train:3,dev:3,confirm:3,ood:3}});
const dir=process.argv[2]||'ams04-results';
const report=JSON.parse(readFileSync(join(dir,'report.json'),'utf8'));
const rows=readFileSync(join(dir,'train_episodes.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
assert.equal(report.schema,'ams04-report-v1');assert.equal(report.checks,43200);
assert.deepEqual(report.rounds,[{round:0,states:1744,actionLabels:19900},{round:1,states:1639,actionLabels:18461}]);
assert.equal(report.splits.confirm.stats.relative_masked.ok,521);
assert.equal(report.splits.ood.stats.relative_masked.ok,241);
assert.equal(rows.length,480);
const families=['independent','shared_trap','complementary','specialist','drift','deceptive','delayed_share','poisoned_share'];
const seen=new Set();let verified=0;
function target(seed){const s=(seed+0x6D2B79F5)>>>0;let z=Math.imul(s^(s>>>15),s|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)>>>27;}
for(const row of rows){
 assert.equal(row.schema,'ams04-controller-v1');assert.equal(row.split,'train');
 const {seed,hidden_family:f,tariff,root_id:id}=row.receipt,i=families.indexOf(f),j=seed-1210000-i*1000;
 assert.ok(i>=0&&Number.isInteger(j)&&j>=0&&j<20);
 assert.ok([1,2,3].includes(tariff));assert.equal(id,`train:${f}:${seed}`);
 const key=id+':'+tariff;assert.ok(!seen.has(key));seen.add(key);
 const w=makeWorld(f,seed,'train',tariff);assert.equal(w.target,target(seed));const s=initial(tariff);
 for(const st of row.steps){
  assert.deepEqual(Object.keys(st.observation).sort(),['active','budget','cursors','evidence','history','rejected','spent','tariff','verified']);
  assert.deepEqual(st.observation,view(s));assert.ok(legal(s).includes(st.action));
  assert.deepEqual(st.outcome,step(w,s,st.action));
 }
 assert.equal(s.verified,row.verified);assert.equal(s.spent,row.spent);assert.ok(s.spent<=budget);
 if(s.verified){assert.equal(s.accepted,target(seed));verified++;}
}
assert.equal(verified,444);console.log(`AMS-04: ${seen.size} train episodes replayed, ${verified} verified against independent target draw.`);
