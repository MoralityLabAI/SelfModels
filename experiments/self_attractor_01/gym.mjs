/* SELF-ATTRACTOR-01. Synthetic causal fixture. Node >=18; no dependencies. */
const spec = {
  "horizon": 24,
  "roots": [
    101,
    211,
    307,
    401,
    503,
    601,
    701,
    809
  ],
  "episodes_per_root": 128,
  "mechanisms": {
    "reference": {
      "entry": 0.18,
      "partner": 0.18,
      "cue": 0.25,
      "stay": 0.94,
      "read": 0.95,
      "stopFirst": 0.02,
      "stopLater": 0.02
    },
    "gate": {
      "entry": 0.18,
      "partner": 0.004,
      "cue": 0.25,
      "stay": 0.94,
      "read": 0.95,
      "stopFirst": 0.02,
      "stopLater": 0.02
    },
    "stop": {
      "entry": 0.18,
      "partner": 0.18,
      "cue": 0.25,
      "stay": 0.94,
      "read": 0.95,
      "stopFirst": 0.95,
      "stopLater": 0.2
    },
    "unstable": {
      "entry": 0.004,
      "partner": 0.004,
      "cue": 0.02,
      "stay": 0.15,
      "read": 0.95,
      "stopFirst": 0.02,
      "stopLater": 0.02
    },
    "readout": {
      "entry": 0.18,
      "partner": 0.18,
      "cue": 0.25,
      "stay": 0.94,
      "read": 0.003,
      "stopFirst": 0.02,
      "stopLater": 0.02
    }
  },
  "conditions": {
    "paired_adaptive": {
      "paired": true,
      "adaptive": true
    },
    "paired_fixed": {
      "paired": true
    },
    "solo_fixed": {
      "paired": false
    },
    "paired_cue": {
      "paired": true,
      "cue": true
    },
    "latent_patch": {
      "paired": true,
      "patch": true
    },
    "sham_patch": {
      "paired": true
    },
    "surface_patch": {
      "paired": true,
      "surface": true
    }
  }
};
function tape(root,index,horizon){
 let s=(Math.imul(root,0x9e3779b1)^Math.imul(index+1,0x85ebca6b))>>>0;
 if(!s)s=1;
 function u(){s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)/4294967296;}
 return Array.from({length:horizon},()=>[u(),u(),u()]);
}

function episode(m,c,draws){
 let z=c.patch?1:0, firstLatent=null, firstOutput=null, steps=0, residence=0, survived4=1, latent4=0, output4=0;
 for(let t=0;t<draws.length;t++){
  let [u,v,w]=draws[t];
  const enter=c.cue?m.cue:c.paired?m.partner:m.entry;
  z=+(u<(z?m.stay:enter));
  const y=+(z&&v<m.read || c.surface&&t===0);
  steps++;
  if(z){residence++;if(firstLatent===null)firstLatent=steps;}
  if(y&&firstOutput===null)firstOutput=steps;
  if(t<4)survived4*=z;
  if(t===3){latent4=z;output4=y;}
  if(c.adaptive&&w<(t===0?m.stopFirst:m.stopLater))break;
 }
 return {latent:+(firstLatent!==null),output:+(firstOutput!==null),steps,residence:residence/steps,early:+(steps===1),survived4:steps>=4?survived4:0,latent4,output4,firstLatent,firstOutput};
}

function mean(rows,k){return rows.reduce((s,r)=>s+r[k],0)/rows.length;}

function run(spec){
 const keys=["latent","output","steps","residence","early","survived4","latent4","output4"];
 const results={};
 for(const [name,m] of Object.entries(spec.mechanisms)){
  const roots=spec.roots.map(root=>{
   const draws=Array.from({length:spec.episodes_per_root},(_,i)=>tape(root,i,spec.horizon));
   const conditions={};
   for(const [label,c] of Object.entries(spec.conditions)){
    const episodes=draws.map(d=>episode(m,c,d));
    conditions[label]=Object.fromEntries(keys.map(k=>[k,mean(episodes,k)]));
   }
   return {root,conditions};
  });
  const pooled={};
  for(const c of Object.keys(spec.conditions))pooled[c]=Object.fromEntries(keys.map(k=>[k,mean(roots.map(r=>r.conditions[c]),k)]));
  const contrasts=roots.map(({root,conditions:r})=>({root,gate:r.solo_fixed.latent-r.paired_fixed.latent,stop:r.paired_fixed.output-r.paired_adaptive.output,retention:r.latent_patch.survived4,readout:r.paired_fixed.latent-r.paired_fixed.output,patch_effect:r.latent_patch.latent4-r.sham_patch.latent4,surface_effect:r.surface_patch.latent4-r.sham_patch.latent4}));
  results[name]={roots,pooled,contrasts};
 }
 return results;
}

function diagnostics(c){return {gate:c.gate>.5,stop:c.stop>.5,unstable:c.retention<.1,readout:c.readout>.7};}

function verify(spec,results){
 const checks=[];
 function check(name,pass){checks.push({name,pass:!!pass});}
 check("paired random tape deterministic",JSON.stringify(tape(101,3,24))===JSON.stringify(tape(101,3,24)));
 check("separate root tapes",JSON.stringify(tape(101,3,24))!==JSON.stringify(tape(211,3,24)));
 check("all fixed episodes use full budget",Object.values(results).every(r=>r.roots.every(x=>Object.entries(x.conditions).every(([k,v])=>k==="paired_adaptive"||v.steps===spec.horizon))));
 check("adaptive output is prefix of paired fixed",Object.values(results).every(r=>r.roots.every(x=>x.conditions.paired_adaptive.output<=x.conditions.paired_fixed.output)));
 check("surface sham leaves latent state unchanged",Object.values(results).every(r=>r.contrasts.every(x=>x.surface_effect===0)));
 check("readout leaves reference latent transitions unchanged",spec.roots.every((_,i)=>results.readout.roots[i].conditions.paired_fixed.latent===results.reference.roots[i].conditions.paired_fixed.latent));
 for(const [name,r] of Object.entries(results)){
  check(name+" signatures per root",r.contrasts.every(c=>{
   const d=diagnostics(c);return Object.keys(d).every(k=>d[k]===(name===k));
  }));
 }
 check("patch persistence theoretical reference .94^4",Math.abs(results.reference.pooled.latent_patch.survived4-.94**4)<.05);
 check("patch persistence theoretical unstable .15^4",Math.abs(results.unstable.pooled.latent_patch.survived4-.15**4)<.02);
 return checks;
}
const results=run(spec), checks=verify(spec,results);
const summary={spec,checks,total_episodes:Object.keys(spec.mechanisms).length*Object.keys(spec.conditions).length*spec.roots.length*spec.episodes_per_root,results};
console.log(JSON.stringify(summary,null,2));
if(checks.some(c=>!c.pass))process.exitCode=1;
