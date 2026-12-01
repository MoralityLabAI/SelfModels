// Independent finite-policy automaton verification on archived CSM-19 tables.
import {readFileSync} from 'node:fs';
function preflight(table){
 const schedules={balanced:[0,1,2,0,1,2],hard:[1,2,1,2,1,2],two6:Array(6).fill(1),three6:Array(6).fill(2),two12:Array(12).fill(1),two8:Array(8).fill(1),two10:Array(10).fill(1)};
 const prior=[.1875,.1875,.1875,.1875,.125,.125,0],B=19;
 const sum=a=>a.reduce((s,v)=>s+v,0),add=(c,k,a,r)=>{const x=c.slice();x[2*(3*k+a)+r]++;return x};
 const nodes=[[-1,0,0]],intern=new Map(),roots={},results={};
 for(const [name,ks] of Object.entries(schedules)){
   const L=ks.length,memo=new Map(),reach=new Map();
   const key=(t,c)=>t+":"+c.join(",");
   function solve(t,c,w,d){
     if(t===L)return 0;
     const id=key(t,c);if(memo.has(id))return memo.get(id).v;
     const k=ks[t],z=sum(w),legal=k===0?[0]:[0,1,2].filter(a=>d+17+a<=B).concat(3);
     let best=-Infinity,action=-1;
     for(const a of legal){
       let v;
       if(a===3)v=.68*z+solve(t+1,c,w,d);
       else{
         const y=w.map((x,i)=>x*table[i][k][a]),n=w.map((x,i)=>x-y[i]);
         v=sum(y)-.04*a*z+solve(t+1,add(c,k,a,0),n,d+(k?17+a:0))+solve(t+1,add(c,k,a,1),y,d+(k?17+a-25:0));
       }
       if(v>best){best=v;action=a}
     }
     memo.set(id,{v:best,a:action});return best;
   }
   const zero=Array(18).fill(0),v=solve(0,zero,prior,0);
   function compress(t,c){
     if(t===L)return 0;
     const id=key(t,c);if(reach.has(id))return reach.get(id);
     const a=memo.get(id).a,k=ks[t];
     const l=a===3?compress(t+1,c):compress(t+1,add(c,k,a,0));
     const r=a===3?l:compress(t+1,add(c,k,a,1));
     const trip=[a,l,r],s=trip.join(":");
     if(!intern.has(s)){intern.set(s,nodes.length);nodes.push(trip)}
     reach.set(id,intern.get(s));return intern.get(s);
   }
   roots[name]=compress(0,zero);
   let checked=0,maxDebt=0;const checkedIds=new Set();
   function verify(t,c,id,w,d){
     if(t===L){if(id!==0)throw Error("terminal");return 0}
     const [a,l,r]=nodes[id],k=ks[t],z=sum(w),expected=memo.get(key(t,c)).a;
     if(a!==expected||(!k&&a!==0)||(k&&a!==3&&d+17+a>B))throw Error("policy or guard");
     const auditKey=key(t,c)+":"+id;
     if(!checkedIds.has(auditKey)){checkedIds.add(auditKey);checked++}
     maxDebt=Math.max(maxDebt,d);
     if(a===3){if(l!==r)throw Error("fallback");return .68*z+verify(t+1,c,l,w,d)}
     const y=w.map((x,i)=>x*table[i][k][a]),n=w.map((x,i)=>x-y[i]),d0=d+(k?17+a:0),d1=d+(k?17+a-25:0);
     maxDebt=Math.max(maxDebt,d0,d1);
     return sum(y)-.04*a*z+verify(t+1,add(c,k,a,0),l,n,d0)+verify(t+1,add(c,k,a,1),r,y,d1);
   }
   const vv=verify(0,zero,roots[name],prior,0);
   if(Math.abs(v-vv)>1e-10||checked!==reach.size||maxDebt>B)throw Error("audit mismatch");
   results[name]={expected_value:v/L,automaton_value:vv/L,absolute_error:Math.abs(v-vv)/L,all_legal_states:memo.size,reachable_states:reach.size,checked_states:checked,max_debt_units:maxDebt,root_action:nodes[roots[name]][0]};
 }
 const all=sum(Object.values(results).map(r=>r.all_legal_states)),reachable=sum(Object.values(results).map(r=>r.reachable_states));
 return {results,nodes:nodes.length,roots,serialized_bytes:JSON.stringify({nodes,roots}).length,all_legal_states:all,reachable_states:reachable,reduction:all/nodes.length,reachable_reduction:reachable/nodes.length};
}
const seeds=[601,607,613,617];
console.log(JSON.stringify(seeds.map(seed=>({seed,...preflight(JSON.parse(readFileSync(new URL('./csm19_seed'+seed+'.json',import.meta.url),'utf8')).receipt.table)})),null,2));
