// CSM-16C: finite-horizon planning audit on CSM-16B fitted tables.
import {readFileSync} from 'node:fs';
function beliefPlanningAudit(table){
 const price=.04,fallback=.68,M=4,prior=Array(M).fill(1/M);
 const sum=a=>a.reduce((s,v)=>s+v,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i]));
 const sequences={balanced:[0,1,2,0,1,2],hard:[1,2,1,2,1,2],depth_two:[1,1,1,1,1,1],depth_three:[2,2,2,2,2,2]};
 function solve(ks,kind){
   const memo=new Map();let calls=0;
   // Track 18 counts of binary outcomes for the nine legal
   // query-depth/action-depth pairs. Fallback has no observation.
   const massMemo=new Map();
   function mass(c){
     const key=c.join(",");
     if(massMemo.has(key))return massMemo.get(key);
     const w=prior.map((p,m)=>{
       for(let k=0;k<3;k++)for(let a=0;a<3;a++){
         const j=2*(k*3+a),q=table[m][k][a];p*=q**c[j+1]*(1-q)**c[j];
       }return p;
     });massMemo.set(key,w);return w;
   }
   const add=(c,k,a,b)=>{const v=c.slice();v[2*(k*3+a)+b]++;return v};
   function v(t,c){
     if(t===ks.length)return 0;
     calls++;const key=t+":"+c.join(",");if(memo.has(key))return memo.get(key).v;
     const w=mass(c),z=sum(w),k=ks[t],immediate=[0,1,2].map(a=>dot(w,table.map(m=>m[k][a]))-price*a*z);
     immediate.push(fallback*z);
     const q=[0,1,2].map(a=>immediate[a]+v(t+1,add(c,k,a,0))+v(t+1,add(c,k,a,1)));
     q.push(immediate[3]+v(t+1,c));
     const scores=kind==="greedy"?immediate:q,best=scores.reduce((j,x,i)=>x>scores[j]+1e-14?i:j,0);
     const r={v:q[best],action:best,q:q.map(x=>x/z),immediate:immediate.map(x=>x/z)};memo.set(key,r);return r.v;
   }
   const c=Array(18).fill(0),value=v(0,c),row=memo.get("0:"+c.join(","));
   return {mean_utility:value/ks.length,first_action:row.action,first_q:row.q,immediate:row.immediate,states:memo.size,calls};
 }
 const results={};
 for(const [name,ks] of Object.entries(sequences)){
   const greedy=solve(ks,"greedy"),optimal=solve(ks,"optimal");
   const pooled=sum(ks.map(k=>Math.max(fallback,...[0,1,2].map(a=>dot(prior,table.map(m=>m[k][a]))-price*a))))/ks.length;
   const known=sum(ks.map(k=>dot(prior,table.map(m=>Math.max(fallback,...m[k].map((p,a)=>p-price*a))))))/ks.length;
   if(optimal.mean_utility+1e-10<greedy.mean_utility||greedy.mean_utility+1e-10<pooled||optimal.mean_utility>known+1e-10)throw Error("value bounds");
   results[name]={queries:ks.map(k=>k+1),pooled,greedy,optimal,known,optimal_gain:optimal.mean_utility-greedy.mean_utility};
 }
 return results;
}
const seeds=process.argv.slice(2).map(Number);
if(!seeds.length)throw Error('pass registered seed IDs');
console.log(JSON.stringify(seeds.map(seed=>({seed,results:beliefPlanningAudit(JSON.parse(readFileSync(new URL('./csm16b_seed'+seed+'.json',import.meta.url),'utf8')).receipt.accuracy_table)})),null,2));
