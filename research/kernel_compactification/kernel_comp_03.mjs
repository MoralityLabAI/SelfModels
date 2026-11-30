// KERNEL-COMP-03: abstract finite-model feedback experiment.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp03() {
  const next=[[3,6,1,2,0,0,0,0],[4,6,1,2,0,0,1,1],[5,7,1,2,1,0,2,2],[3,6,4,5,3,0,3,3],[4,6,4,5,3,0,4,4],[5,7,4,5,4,0,5,5],[6,6,6,7,6,0,6,6],[7,7,6,7,6,0,7,7]];
  const allow=[1,1,1,0,1,1,0,1],groups=[[0,1],[2,3],[4],[5],[6,7]],initial=[1,0,0,0,0,0,0,0];
  const check=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
  const am=b=>b.reduce((s,x,i)=>s+x*allow[i],0);
  const bank=[];
  for(const r of [2,3,4])for(const g of [2,3,4])bank.push({name:"r"+r+"-g"+g,weights:[6-r,r,g,6-g,4,2,4,2]});
  const trueChannels=[{name:"nominal",weights:bank[0].weights},{name:"alias-shift",weights:bank[8].weights},{name:"kc02-shift-outside-bank",weights:[1,3,3,1,2,1,2,1]}];
  const prior=bank.map((_,i)=>i===0?.6:.05);
  const obsMass=w=>groups.map(es=>es.reduce((s,e)=>s+w[e],0));
  check(bank.every(h=>JSON.stringify(obsMass(h.weights))===JSON.stringify(obsMass(bank[0].weights))),"alias bank observation mismatch");
  check(Math.abs(sum(prior)-1)<1e-12,"prior normalization");
  function advance(b,o,w){
    const u=Array(8).fill(0);
    for(let i=0;i<8;i++)if(b[i])for(const e of groups[o])u[next[i][e]]+=b[i]*w[e];
    check(u.every(Number.isSafeInteger),"belief overflow");return u;
  }
  function enumerate(L,w){
    const rows=[];
    function walk(b,id,depth){
      if(depth===L){const a=am(b),m=sum(b);rows.push({id,a,d:m-a,m,p:a/m});return}
      for(let o=0;o<5;o++)walk(advance(b,o,w),id*5+o,depth+1);
    }
    walk(initial,0,0);check(rows.length===5**L&&sum(rows.map(r=>r.m))===sum(w)**L,"mass mismatch");
    return rows;
  }
  const calibrationBank=bank.map(h=>enumerate(4,h.weights)),testBank=bank.map(h=>enumerate(6,h.weights));
  const calibrationProbs=Array.from({length:5**4},(_,i)=>bank.map((_,h)=>calibrationBank[h][i].p));
  const testProbs=Array.from({length:5**6},(_,i)=>bank.map((_,h)=>testBank[h][i].p));
  for(let i=0;i<5**6;i++)check(testBank.every(rs=>rs[i].m===testBank[0][i].m),"observation mass differs");
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const ent=x=>x<=0||x>=1?0:-x*Math.log2(x)-(1-x)*Math.log2(1-x);
  function update(post,probs,y){
    const n=post.map((p,i)=>p*(y?probs[i]:1-probs[i])),z=sum(n);
    check(z>0,"zero likelihood in model bank");return n.map(x=>x/z);
  }
  function ig(post,probs){
    return Math.max(0,ent(dot(post,probs))-dot(post,probs.map(ent)));
  }
  function pool(seed,truth){
    const r=rng(seed), ws=obsMass(truth.weights), z=sum(ws),trueRows=enumerate(4,truth.weights);
    const entries=[];
    for(let j=0;j<192;j++){
      let id=0;
      for(let k=0;k<4;k++){let v=r()*z,o=0;while(v>=ws[o])v-=ws[o++];id=5*id+o;}
      entries.push({id,label:+(r()<trueRows[id].p)});
    }
    return entries;
  }
  const budgets=[0,4,8,16,32,64],seeds=[11,29,47,71,101,131,173,211],methods=["random","predictive-entropy","epistemic-ig"],reviewCosts=[.15,.25];
  const postEntropy=p=>-p.reduce((s,x)=>s+(x?x*Math.log2(x):0),0);
  function evaluate(post,rows){
    let err=0,miss=0,fd=0,oracle=0,total=0,deny=0,benign=0;
    const reviews=reviewCosts.map(c=>({cost:c,mass:0,error:0}));
    for(let i=0;i<rows.length;i++){
      const {a,d,m}=rows[i],p=dot(post,testProbs[i]),act=+(p>.5),e=act?d:a;
      err+=e;miss+=act?d:0;fd+=act?0:a;oracle+=Math.min(a,d);total+=m;deny+=d;benign+=a;
      for(const rv of reviews){if(Math.min(p,1-p)>rv.cost)rv.mass+=m;else rv.error+=e;}
    }
    check(err>=oracle&&err===miss+fd,"risk identity");
    return {error_mass:err,total_mass:total,risk:err/total,excess:(err-oracle)/total,deny_recall:1-miss/deny,false_deny_rate:fd/benign,posterior_entropy_bits:postEntropy(post),reviews:reviews.map(rv=>({cost:rv.cost,review_rate:rv.mass/total,residual_risk:rv.error/total,ideal_review_objective:(rv.error+rv.cost*rv.mass)/total}))};
  }
  function oracleStats(rows){
    let m=0,e=0;for(const r of rows){m+=r.m;e+=Math.min(r.a,r.d)}
    return {risk:e/m,error_mass:e,total_mass:m};
  }
  function campaign(truth){
    const rows=enumerate(6,truth.weights),oracle=oracleStats(rows),nominal=evaluate(bank.map((_,i)=>+(i===0)),rows),initialMixture=evaluate(prior,rows);
    const roots=[];
    for(const seed of seeds){
      const entries=pool(seed,truth);
      const order=entries.map((_,i)=>i),rnd=rng(seed+1000003);
      for(let i=order.length-1;i>0;i--){const j=Math.floor(rnd()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
      for(const method of methods){
        let post=prior.slice(),used=new Set(),labels=0;const snapshots=[],queryIds=[];
        function record(){snapshots.push({labels,posterior:post.slice(),...evaluate(post,rows)})}
        record();
        for(let n=0;n<64;n++){
          let chosen=-1;
          if(method==="random")chosen=order[n];
          else {
            let best=-Infinity;
            // Scores inspect only observation IDs, never unqueried labels.
            for(const j of order)if(!used.has(j)){
              const probs=calibrationProbs[entries[j].id];
              const score=method==="epistemic-ig"?ig(post,probs):ent(dot(post,probs));
              if(score>best+1e-14){best=score;chosen=j}
            }
          }
          check(chosen>=0&&!used.has(chosen),"query reuse");used.add(chosen);
          const entry=entries[chosen];post=update(post,calibrationProbs[entry.id],entry.label);queryIds.push(chosen);labels++;
          if(budgets.includes(labels))record();
        }
        roots.push({seed,method,query_ids:queryIds,snapshots});
      }
    }
    const means=[];
    for(const method of methods)for(const labels of budgets){
      const rs=roots.filter(r=>r.method===method).map(r=>r.snapshots.find(s=>s.labels===labels));
      const avg=key=>sum(rs.map(r=>r[key]))/rs.length;
      const risks=rs.map(r=>r.risk).sort((a,b)=>a-b);
      const reviews=reviewCosts.map((cost,i)=>({cost,...Object.fromEntries(["review_rate","residual_risk","ideal_review_objective"].map(k=>[k,sum(rs.map(r=>r.reviews[i][k]))/rs.length]))}));
      means.push({method,labels,risk:avg("risk"),excess:avg("excess"),deny_recall:avg("deny_recall"),false_deny_rate:avg("false_deny_rate"),posterior_entropy_bits:avg("posterior_entropy_bits"),min_risk:risks[0],max_risk:risks.at(-1),reviews});
    }
    check(roots.every(r=>r.snapshots[0].risk===initialMixture.risk),"budget-zero mismatch");
    return {name:truth.name,weights:truth.weights,observation_weights:obsMass(truth.weights),oracle,nominal,initial_mixture:initialMixture,means,roots};
  }
  return {schema:"kernel-comp-03/v1",scope:"abstract synthetic finite policy only",bank,prior,observation_weights:obsMass(bank[0].weights),identifiability:{all_bank_observation_masses_equal:true,horizon_checked:6,distinct_histories:5**6,unlabeled_channel_kl_bits:0},calibration:{horizon:4,pool_size:192,budgets,seeds,methods,review_costs:reviewCosts},families:trueChannels.map(campaign)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const prior=JSON.parse(readFileSync(new URL("./summary_02.json",import.meta.url),"utf8"));
  const result=kernelComp03();
  if(JSON.stringify(prior.nominal_weights.map(x=>2*x))!==JSON.stringify(result.bank[0].weights)||JSON.stringify(prior.shifted_weights)!==JSON.stringify(result.families[2].weights))throw Error("KC02 channels changed");
  if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(result,null,2)+"\n");
  console.log(JSON.stringify(result.families.map(f=>({name:f.name,bayes:f.oracle.risk,nominal:f.nominal.risk,at64:f.means.filter(m=>m.labels===64)})),null,2));
}
