// Independent arithmetic and unnormalized Bellman audit for CSM-15/15B.
import {readFileSync} from "node:fs";
const load=name=>JSON.parse(readFileSync(new URL(name,import.meta.url),"utf8"));
const a=load("./csm15_report.json"),b=load("./csm15b_report.json"),cfg=a.cfg;
const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
const laws=Object.values(a.fitted),h=[];
for(const [same,...r] of laws)for(let self=0;self<2;self++)for(let peer=0;peer<2;peer++)
  h.push({self,mass:(self===peer?same:1-same)/(2*laws.length),p:r.map((v,k)=>(k===2?peer:self)?v:1-v)});
const memo=new Map(),masses=new Map(),add=(c,k,i)=>{const n=c.slice();n[k*2+i]++;return n};
function mass(c){
  const key=c.join(",");if(masses.has(key))return masses.get(key);
  const v=[0,0];
  for(const x of h){let q=x.mass;for(let k=0;k<3;k++)q*=(1-x.p[k])**c[2*k]*x.p[k]**c[2*k+1];v[x.self]+=q}
  const out={total:v[0]+v[1],best:Math.max(v[0],v[1],cfg.fallback*(v[0]+v[1]))};masses.set(key,out);return out;
}
function unnormalized(c){
  if(c[0]+c[1]===cfg.T)return 0;
  const key=c.join(",");if(memo.has(key))return memo.get(key);
  let sum=0;
  for(let f=0;f<2;f++){
    const x=add(c,0,f),m=mass(x);
    for(let high=0;high<2;high++){
      const w=high?cfg.high:cfg.freeLow,pr=high?cfg.highRate:1-cfg.highRate;
      const q=[w*m.best+unnormalized(x)];
      for(let k=1;k<=2;k++){
        let v=-cfg.cost[k]*m.total;
        for(let bit=0;bit<2;bit++){const n=add(x,k,bit);v+=w*mass(n).best+unnormalized(n)}
        q.push(v);
      }
      sum+=pr*Math.max(...q);
    }
  }
  memo.set(key,sum);return sum;
}
const independentValue=unnormalized([0,0,0,0,0,0])/cfg.T;
const checks={
  bellman_mass_recursion_parity:Math.abs(independentValue-a.teacher_initial_value)<1e-12,
  all_four_paired_full_gain:a.pairs.length===4&&a.pairs.every(p=>p.full_minus_myopic>0&&p.full_minus_shuffled>0),
  fitted_law_bank_unchanged:JSON.stringify(a.fitted)===JSON.stringify(b.fitted),
  csm15_payoffs:Object.values(a.summary).every(r=>Math.abs(r.utility-r.gross+r.paid_cost)<1e-10),
  csm15b_payoffs:Object.values(b.results).every(v=>Object.values(v).every(r=>[r,...r.by_episode].every(z=>Math.abs(z.utility-z.gross+z.cost)<1e-10&&Math.abs(z.queries-z.own-z.peer)<1e-10))),
  csm15b_aggregate:Object.values(b.summary).every(r=>Math.abs(mean(r.by_episode)-r.utility)<1e-10)
};
if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
console.log(JSON.stringify({checks,independentValue,reportedValue:a.teacher_initial_value,states:memo.size},null,2));
