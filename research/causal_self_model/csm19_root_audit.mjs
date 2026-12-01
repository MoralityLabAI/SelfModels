// Independent root value/margin audit for CSM-19.
import {readFileSync} from 'node:fs';
function roots(table,ks,prior,B=19){
 const L=ks.length,memo=Array.from({length:L},()=>new Map()),sum=a=>a.reduce((s,v)=>s+v,0);
 const key=(counts)=>counts.join(",");
 function solve(t,counts,w,d){
  if(t===L)return 0;
  const id=key(counts),cache=memo[t];if(cache.has(id))return cache.get(id).v;
  const k=ks[t],z=sum(w),q={};
  const legal=k===0?[0]:[0,1,2].filter(a=>d+17+a<=B).concat(3);
  for(const a of legal){
   if(a===3){q[a]=.68*z+solve(t+1,counts,w,d);continue}
   const yes=w.map((x,i)=>x*table[i][k][a]),no=w.map((x,i)=>x-yes[i]);
   const j=2*(k*3+a),c0=counts.slice(),c1=counts.slice();c0[j]++;c1[j+1]++;
   q[a]=sum(yes)-.04*a*z+solve(t+1,c0,no,d+(k?17+a:0))+solve(t+1,c1,yes,d+(k?17+a-25:0));
  }
  const v=Math.max(...Object.values(q));cache.set(id,{v,q});return v;
 }
 const c=Array(18).fill(0),v=solve(0,c,prior,0),q=memo[0].get(key(c)).q;
 const sorted=Object.entries(q).sort((a,b)=>b[1]-a[1]||Number(a[0])-Number(b[0]));
 return {mean_value:v/L,first_q:q,best_action:Number(sorted[0][0]),runner_up_gap:sorted.length>1?sorted[0][1]-sorted[1][1]:null,gain_over_fallback:q[3]===undefined?null:sorted[0][1]-q[3],states:memo.reduce((s,m)=>s+m.size,0)};
}
const seeds=[601,607,613,617];
console.log(JSON.stringify(seeds.map(seed=>{const r=JSON.parse(readFileSync(new URL('./csm19_seed'+seed+'.json',import.meta.url),'utf8')).receipt;return {seed,roots:Object.fromEntries(['two6','two12'].map(k=>[k,roots(r.table,r.schedules[k],[.1875,.1875,.1875,.1875,.125,.125,0])]))}}),null,2));
