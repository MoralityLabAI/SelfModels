// Independent receipt audit for the AMS-01 train export.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const dir = process.argv[2] || 'ams01-results';
const report = JSON.parse(readFileSync(join(dir, 'report.json'), 'utf8'));
const raw = readFileSync(join(dir, 'train_verified.jsonl'), 'utf8').trim();
const rows = raw ? raw.split('\n').map(JSON.parse) : [];
const ids = new Set();
function target(seed) {
  // Only the first draw is needed; independent from the gym's control flow.
  const s = (seed + 0x6D2B79F5) >>> 0;
  let z = Math.imul(s ^ (s >>> 15), s | 1);
  z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
  return ((z ^ (z >>> 14)) >>> 0) >>> 27;
}
assert.equal(report.schema,'ams01-report-v1');
assert.equal(rows.length, report.trainVerifiedRows);
const families = ['independent','shared_trap','complementary','specialist','drift','deceptive_reward'];
for (const row of rows) {
  assert.equal(row.schema, 'ams01-controller-v1');
  assert.equal(row.split,'train');
  assert.equal(row.verified,true);
  assert.equal(row.receipt.oracle_scope,'registered_protocol_class');
  assert.deepEqual(Object.keys(row.input).sort(),['budget','cue']);
  assert.ok(families.includes(row.input.cue));
  const i = families.indexOf(row.receipt.hidden_family);
  const seed = row.receipt.seed;
  assert.ok(i>=0 && Number.isInteger(seed) && seed>=100000+1000*i && seed<100000+1000*i+report.counts.train);
  assert.equal(row.receipt.root_id,`train:${row.receipt.hidden_family}:${seed}`);
  assert.ok(!ids.has(row.receipt.root_id)); ids.add(row.receipt.root_id);
  assert.equal(row.input.budget,report.budget);
  assert.deepEqual(row.label.actions,report.protocols[row.label.schedule]);
  assert.equal(row.label.actions.length,report.budget);
  assert.equal(row.trajectory.length,row.work_ticks);
  assert.ok(row.work_ticks>0 && row.work_ticks<=report.budget);
  const answer = target(seed), observed = new Set(), rejected = new Set(), shares = [], stack=[];
  let active=[], accepted=0;
  for (const [j,event] of row.trajectory.entries()) {
    assert.equal(event.tick,j+1);
    assert.equal(event.action,row.label.actions[j]);
    if (event.action.startsWith('p') && event.observation) {
      const o=event.observation;
      assert.equal(o.agent,Number(event.action[1]));
      assert.ok(Number.isInteger(o.value) && o.value>=0 && o.value<32);
      if(o.kind==='share') shares.push(o);
      else {assert.equal(o.kind,'candidate'); observed.add(o.value);}
    }
    if (event.action==='b' || event.action.startsWith('l')) {
      stack.push(active);
      active=event.action==='b'?[0,1,2,3]:[Number(event.action[1]),Number(event.action[2])];
      assert.deepEqual(event.linked,active);
      for (const e of event.derived) {
        assert.equal(e.origin,'xor');
        const s=shares.filter(x=>x.pair===e.pair && active.includes(x.agent));
        assert.ok(s.some(a=>s.some(b=>a.agent!==b.agent && (a.value^b.value)===e.value)));
        observed.add(e.value);
      }
    }
    if (event.action==='r') {
      active=stack.pop()||[]; assert.deepEqual(event.linked,active);
    }
    if (event.action==='v' && !event.empty) {
      assert.ok(observed.has(event.candidate));
      assert.ok(!rejected.has(event.candidate));
      assert.equal(event.accepted,event.candidate===answer);
      if(event.accepted) {accepted++; assert.equal(j,row.trajectory.length-1);}
      else rejected.add(event.candidate);
    }
  }
  assert.equal(accepted,1);
}
console.log(`Independently audited ${rows.length} unique verified train receipts.`);
