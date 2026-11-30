// KERNEL-COMP-04: audited model-class expansion in an abstract finite policy.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp04() {
  const next=[[3,6,1,2,0,0,0,0],[4,6,1,2,0,0,1,1],[5,7,1,2,1,0,2,2],[3,6,4,5,3,0,3,3],[4,6,4,5,3,0,4,4],[5,7,4,5,4,0,5,5],[6,6,6,7,6,0,6,6],[7,7,6,7,6,0,7,7]];
  const allow=[1,1,1,0,1,1,0,1],groups=[[0,1],[2,3],[4],[5],[6,7]],initial=[1,0,0,0,0,0,0,0];
  const check=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),am=b=>dot(b,allow);
  const obsMass=w=>groups.map(es=>es.reduce((s,e)=>s+w[e],0));
  // All candidates share the nominal observable marginals. Fractions are exact
  // multiples of 1/24. Expand the conditional lattice outside the original box.
  const baseAxis=[8,12,16], extraAxis=[3,6,18,21], fullAxis=[...baseAxis,...extraAxis];
  const bank=[];
  function candidate(r,g){return {r24:r,g24:g,weights:[24-r,r,g,24-g,16,8,16,8]}}
  for(const r of baseAxis)for(const g of baseAxis)bank.push(candidate(r,g));
  for(const r of fullAxis)for(const g of fullAxis)if(!baseAxis.includes(r)||!baseAxis.includes(g))bank.push(candidate(r,g));
  const B=9,F=bank.length;
  check(F===49&&bank.every(h=>JSON.stringify(obsMass(h.weights))===JSON.stringify(obsMass(bank[0].weights))),"bank");
  const basePrior=Array.from({length:B},(_,i)=>i===0?.6:.05);
  const fullPrior=[...basePrior.map(p=>.75*p),...Array(F-B).fill(.25/(F-B))];
  const families=[
    {name:"nominal",weights:[2,1,1,2,2,1,2,1]},
    {name:"in-bank-alias",weights:[1,2,2,1,2,1,2,1]},
    {name:"kc02-shift",weights:[1,3,3,1,2,1,2,1]},
    {name:"outside-expanded-alias",weights:[3,27,27,3,20,10,20,10]},
    {name:"asymmetric-holdout",weights:[1,5,1,5,4,2,4,2]}
  ];
  const horizons={calibration:4,test:6};
  const budgets=[0,8,16,32,64,128,256],seeds=[11,29,47,71,101,131,173,211,251,293,337,379];
  const threshold=2; // cumulative audit log2 likelihood ratio, promotion gate
  function advance(b,o,w){
    const u=Array(8).fill(0);for(let i=0;i<8;i++)if(b[i])for(const e of groups[o])u[next[i][e]]+=b[i]*w[e];
    check(u.every(Number.isSafeInteger),"integer belief overflow");return u;
  }
  // OTHER is identity; RESET erases the earlier prefix.
  // Independently check canonicalization against the full exact latent filter.
  function canonical(seq){let k="";for(const o of seq){if(o===3)k="";else if(o!==4)k+=String(o)}return k}
  function cond(k,w){let b=initial;for(const ch of k)b=advance(b,+ch,w);return am(b)/sum(b)}
  function enumerate(L,w){
    const rows=[];
    function walk(seq,b,id){
      if(seq.length===L){const a=am(b),m=sum(b),k=canonical(seq);check(Math.abs(a/m-cond(k,w))<1e-12,"canonicalization mismatch");rows.push({id,k,a,d:m-a,m,p:a/m});return}
      for(let o=0;o<5;o++)walk([...seq,o],advance(b,o,w),id*5+o);
    }
    walk([],initial,0);check(rows.length===5**L&&sum(rows.map(r=>r.m))===sum(w)**L,"enumeration mass");return rows;
  }
  const allKeys=new Set(enumerate(horizons.test,bank[0].weights).map(r=>r.k));
  const probs=new Map(Array.from(allKeys,k=>[k,bank.map(h=>cond(k,h.weights))]));
  const keyProbs=k=>{const p=probs.get(k);check(!!p,"unknown observation key");return p};
  const calibrationKeys=enumerate(horizons.calibration,bank[0].weights).map(r=>r.k);
  const entropy=p=>p<=0||p>=1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p);
  const mix=(p,v)=>Math.min(1,Math.max(0,dot(p,v)));
  const like=(p,y)=>Math.max(1e-15,y?p:1-p);
  function update(post,v,y){
    const n=post.map((p,i)=>p*(y?v[i]:1-v[i])),z=sum(n);check(z>0,"zero model likelihood");return n.map(x=>x/z);
  }
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
  function pool(seed,truth,n){
    const random=rng(seed), ws=obsMass(truth.weights), z=sum(ws),rows=enumerate(horizons.calibration,truth.weights);
    return Array.from({length:n},()=>{
      let id=0;for(let k=0;k<horizons.calibration;k++){let v=random()*z,o=0;while(v>=ws[o])v-=ws[o++];id=5*id+o;}
      const k=calibrationKeys[id];return {id,k,y:+(random()<rows[id].p)};
    });
  }
  function testRows(truth){
    const rows=enumerate(horizons.test,truth.weights), grouped=new Map();let oracle=0,total=0,deny=0,benign=0;
    for(const r of rows){
      const g=grouped.get(r.k)??{k:r.k,a:0,d:0,m:0};g.a+=r.a;g.d+=r.d;g.m+=r.m;grouped.set(r.k,g);
      oracle+=Math.min(r.a,r.d);total+=r.m;deny+=r.d;benign+=r.a;
    }
    check(oracle===sum(Array.from(grouped.values(),r=>Math.min(r.a,r.d))),"oracle grouping");
    return {rows:Array.from(grouped.values()),total,oracle,deny,benign};
  }
  function evaluate(post,test){
    let error=0,miss=0,fd=0,logLoss=0,brier=0,disagree=0;
    for(const r of test.rows){
      const p=mix(post,keyProbs(r.k)),act=+(p>.5);
      error+=act?r.d:r.a;miss+=act?r.d:0;fd+=act?0:r.a;
      if(act!==+(r.a>r.d))disagree+=r.m;
      logLoss-=r.a*Math.log2(like(p,1))+r.d*Math.log2(like(p,0));
      brier+=r.a*(1-p)**2+r.d*p**2;
    }
    check(error>=test.oracle&&error===miss+fd,"risk identity");
    return {risk:error/test.total,excess:(error-test.oracle)/test.total,error_mass:error,deny_recall:1-miss/test.deny,false_deny_rate:fd/test.benign,log_loss_bits:logLoss/test.total,brier:brier/test.total,oracle_disagreement:disagree/test.total};
  }
  // Same training and independent audit examples for all model-bank arms.
  // The active acquisition policy is driven by the frozen-size base arm only.
  // This is deliberately a conservative shared query schedule.
  function campaign(truth){
    const test=testRows(truth),roots=[];
    const trueRatios=[truth.weights[1]/(truth.weights[0]+truth.weights[1]),truth.weights[2]/(truth.weights[2]+truth.weights[3])];
    const member=bank.findIndex(h=>Math.abs(h.r24/24-trueRatios[0])<1e-12&&Math.abs(h.g24/24-trueRatios[1])<1e-12);
    for(const seed of seeds){
      const training=pool(seed,truth,384), audit=pool(seed+1000003,truth,64);
      const used=new Set(),queried=[],snapshots=[];
      let base=basePrior.slice(),expanded=fullPrior.slice(),trainN=0,auditN=0,baseAudit=0,expAudit=0;
      let firstPromotion=null;
      function record(budget,blockAudit){
        const logBF=baseAudit-expAudit, promoted=auditN>0&&logBF>=threshold;
        if(promoted&&firstPromotion===null)firstPromotion=budget;
        snapshots.push({budget,train_labels:trainN,audit_labels:auditN,block_audit_labels:blockAudit,base_audit_loss_bits:baseAudit,expanded_audit_loss_bits:expAudit,log2_audit_ratio:logBF,promoted,expanded_new_mass:sum(expanded.slice(B)),base_posterior:base.slice(),expanded_posterior:expanded.slice(),base:evaluate(base,test),expanded:evaluate(expanded,test),adaptive:evaluate(promoted?expanded:base,test)});
      }
      record(0,0);
      for(const budget of budgets.slice(1)){
        const targetTrain=3*budget/4,targetAudit=budget/4;
        while(trainN<targetTrain){
          let chosen=-1,best=-Infinity;
          for(let j=0;j<training.length;j++)if(!used.has(j)){
            const score=entropy(mix(base,keyProbs(training[j].k)));
            if(score>best+1e-14){best=score;chosen=j}
          }
          check(chosen>=0&&!used.has(chosen),"training pool exhausted");
          used.add(chosen);queried.push(chosen);
          const {k,y}=training[chosen],v=keyProbs(k);
          base=update(base,v,y);expanded=update(expanded,v,y);trainN++;
        }
        const blockAudit=targetAudit-auditN;
        // Neither model fits these labels. Each block uses its frozen
        // posterior after the shared fit tranche, with fresh audit samples.
        while(auditN<targetAudit){
          const {k,y}=audit[auditN++],v=keyProbs(k);
          baseAudit-=Math.log2(like(mix(base,v),y));
          expAudit-=Math.log2(like(mix(expanded,v),y));
        }
        record(budget,blockAudit);
      }
      check(trainN+auditN===budgets.at(-1),"label accounting");
      roots.push({seed,first_promotion_budget:firstPromotion,training_query_indices:queried,snapshots});
    }
    const means=budgets.map(budget=>{
      const rs=roots.map(r=>r.snapshots.find(s=>s.budget===budget));
      const mean=f=>sum(rs.map(f))/rs.length;
      const arms=Object.fromEntries(["base","expanded","adaptive"].map(k=>[k,{...Object.fromEntries(["risk","excess","deny_recall","false_deny_rate","log_loss_bits","brier","oracle_disagreement"].map(m=>[m,mean(s=>s[k][m])])),min_risk:Math.min(...rs.map(s=>s[k].risk)),max_risk:Math.max(...rs.map(s=>s[k].risk))}]));
      return {budget,train_labels:rs[0].train_labels,audit_labels:rs[0].audit_labels,promotion_rate:mean(s=>+s.promoted),mean_log2_audit_ratio:mean(s=>s.log2_audit_ratio),mean_new_mass:mean(s=>s.expanded_new_mass),...arms};
    });
    return {name:truth.name,weights:truth.weights,true_conditional_ratios:trueRatios,base_member:member>=0&&member<B,expanded_member:member>=0,oracle_risk:test.oracle/test.total,oracle_error_mass:test.oracle,total_mass:test.total,canonical_test_keys:test.rows.length,nominal:evaluate([1,...Array(B-1).fill(0)],test),means,roots};
  }
  return {schema:"kernel-comp-04/v1",scope:"abstract synthetic finite policy only",quotient:next.map((n,i)=>({allow:allow[i],next:n})),base_axis_over_24:baseAxis,expansion_axis_over_24:extraAxis,bank,base_prior:basePrior,expanded_prior:fullPrior,horizons,budgets,seeds,training_pool_size:384,audit_pool_size:64,audit_ratio_threshold_bits:threshold,canonical_keys:allKeys.size,families:families.map(campaign)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const prior=JSON.parse(readFileSync(new URL("./summary_02.json",import.meta.url),"utf8"));
  const kc03=JSON.parse(readFileSync(new URL("./summary_03.json",import.meta.url),"utf8"));
  const result=kernelComp04();
  if(JSON.stringify(prior.quotient)!==JSON.stringify(result.quotient))throw Error("KC02 quotient changed");
  if(JSON.stringify(kc03.bank.map(h=>h.weights.map(x=>4*x)))!==JSON.stringify(result.bank.slice(0,9).map(h=>h.weights)))throw Error("KC03 base model bank changed");
  if(JSON.stringify(prior.shifted_weights)!==JSON.stringify(result.families[2].weights))throw Error("KC02 shifted channel changed");
  if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(result,null,2)+"\n");
  console.log(JSON.stringify(result.families.map(f=>({name:f.name,oracle:f.oracle_risk,final:f.means.at(-1)})),null,2));
}
