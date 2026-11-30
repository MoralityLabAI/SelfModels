/* SELF-ATTRACTOR-01B: exact Bayesian functional self-model fixture, Node >=18 */
const config={
  "roots": [
    1009,
    1103,
    1201,
    1301,
    1409,
    1511,
    1601,
    1709
  ],
  "n": 128,
  "calibration": 6,
  "observations": 12,
  "switchAt": 6,
  "reliabilities": [
    0.2,
    0.8
  ]
};
function world(root,i,c){
 let s=(Math.imul(root,0x9e3779b1)^Math.imul(i+1,0x85ebca6b))>>>0;if(!s)s=1;
 function u(){s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296;}
 const truth=+(u()<.5),types=[+(u()<.5),+(u()<.5)];
 const calibration=types.map(j=>Array.from({length:c.calibration},()=>+(u()<c.reliabilities[j])));
 const obs=Array.from({length:c.observations},(_,t)=>{
  const role=+(t>=c.switchAt), correct=u()<c.reliabilities[types[role]];
  return {role,bit:correct?truth:1-truth,tone:+(u()<.5)};
 });
 return {truth,types,calibration,obs};
}

function posterior(w,c,mode){
 const hypotheses=[];
 for(let truth=0;truth<2;truth++)for(let a=0;a<2;a++)for(let b=0;b<2;b++){
  const types=[a,b];
  if(mode==="naive"&&(a!==1||b!==1))continue;
  if(mode==="oracle"&&(a!==w.types[0]||b!==w.types[1]))continue;
  let weight=1;
  if(mode!=="naive"&&mode!=="oracle")for(let r=0;r<2;r++)for(const correct of w.calibration[r]){
    const p=c.reliabilities[types[r]];weight*=correct?p:1-p;
  }
  for(const o of w.obs){
   const role=mode==="wrong_binding"?1-o.role:mode==="tone_binding"?o.tone:o.role;
   const p=c.reliabilities[types[role]];
   weight*=o.bit===truth?p:1-p;
  }
  hypotheses.push({truth,weight});
 }
 return hypotheses.filter(x=>x.truth===1).reduce((s,x)=>s+x.weight,0)/hypotheses.reduce((s,x)=>s+x.weight,0);
}

function evaluate(c){
 const modes=["bayes_self","naive","wrong_binding","tone_binding","oracle"];
 const roots=c.roots.map(root=>{
  const rows=Array.from({length:c.n},(_,i)=>world(root,i,c));
  const metrics={};
  for(const mode of modes){
   let acc=0,brier=0,logloss=0;
   for(const w of rows){
    const p=posterior(w,c,mode);
    acc+=p===.5?.5:+((p>.5)===!!w.truth);
    brier+=(p-w.truth)**2;
    logloss-=Math.log(w.truth?p:1-p);
   }
   metrics[mode]={accuracy:acc/c.n,brier:brier/c.n,logloss:logloss/c.n};
  }
  let toneError=0,permutationError=0;
  for(const w of rows){
   const p=posterior(w,c,"bayes_self");
   const flippedTone={...w,obs:w.obs.map(o=>({...o,tone:1-o.tone}))};
   const permuted={...w,types:[...w.types].reverse(),calibration:[...w.calibration].reverse(),obs:w.obs.map(o=>({...o,role:1-o.role}))};
   toneError=Math.max(toneError,Math.abs(p-posterior(flippedTone,c,"bayes_self")));
   permutationError=Math.max(permutationError,Math.abs(p-posterior(permuted,c,"bayes_self")));
  }
  return {root,metrics,toneError,permutationError};
 });
 const pooled=Object.fromEntries(modes.map(m=>[m,Object.fromEntries(["accuracy","brier","logloss"].map(k=>[k,roots.reduce((s,r)=>s+r.metrics[m][k],0)/roots.length]))]));
 return {roots,pooled};
}

function checksFor(c,r){
 return [
  {name:"world deterministic",pass:JSON.stringify(world(c.roots[0],0,c))===JSON.stringify(world(c.roots[0],0,c))},
  {name:"calibrated exact inference invariant to nuisance tone",pass:r.roots.every(x=>x.toneError===0)},
  {name:"consistent role relabeling leaves posterior unchanged",pass:r.roots.every(x=>x.permutationError<1e-12)},
  {name:"bayes self beats naive on Brier every root",pass:r.roots.every(x=>x.metrics.bayes_self.brier<x.metrics.naive.brier)},
  {name:"bayes self beats wrong binding on Brier every root",pass:r.roots.every(x=>x.metrics.bayes_self.brier<x.metrics.wrong_binding.brier)},
  {name:"bayes self beats tone binding on Brier every root",pass:r.roots.every(x=>x.metrics.bayes_self.brier<x.metrics.tone_binding.brier)},
  {name:"known-reliability oracle beats bayes self pooled Brier",pass:r.pooled.oracle.brier<r.pooled.bayes_self.brier},
  {name:"all posterior scores finite",pass:r.roots.every(x=>Object.values(x.metrics).every(m=>Object.values(m).every(Number.isFinite)))}
 ];
}
const result=evaluate(config),checks=checksFor(config,result),receipt={config,checks,unique_worlds:config.roots.length*config.n,policy_evaluations:config.roots.length*config.n*5,...result};
console.log(JSON.stringify(receipt,null,2));
if(checks.some(x=>!x.pass))process.exitCode=1;
