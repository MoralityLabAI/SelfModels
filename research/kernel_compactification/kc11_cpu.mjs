// Time deterministic replay of the actually queried mathematical claims.
import {readFileSync,writeFileSync} from "node:fs";
import {exact,predict} from "./kernel_comp_11.mjs";
const input=JSON.parse(readFileSync(process.argv[2],"utf8")),out=[];
function measure(fn,repeats){const start=process.cpuUsage();let checksum=0;for(let i=0;i<repeats;i++)checksum+=fn();const cpu=process.cpuUsage(start);return {cpu_seconds:(cpu.user+cpu.system)/1e6/repeats,repeats,checksum}}
for(const f of input.families){
 for(const cell of f.cells){
  const rr=f.roots.filter(r=>r.cap===cell.cap&&r.method===cell.method),queries=rr.flatMap(r=>r.trace),gold=queries.filter(q=>q.type==="gold");
  const d=()=>{let c=0;for(const q of gold){const t=f.tasks[q.id],y=exact(t.w,t.t);if(y!==q.claimed_gold)throw Error("DP replay");c+=y}return c};
  const t=()=>{let c=0;for(const q of queries){if(q.teacher){const y=predict(f.tasks[q.id],q.teacher);if(y!==q.prediction)throw Error("teacher replay");c+=y}}return c};
  // CPU time includes loops and result checking, excludes generation/selection.
  d();t();out.push({n:f.n,cap:cell.cap,method:cell.method,query_count:queries.length,gold_count:gold.length,teacher_count:queries.filter(q=>q.teacher).length,dp:measure(d,20),teacher:cell.method==="gold"?null:measure(t,5)})
 }
}
writeFileSync(process.argv[3],JSON.stringify(out,null,2)+"\n");
