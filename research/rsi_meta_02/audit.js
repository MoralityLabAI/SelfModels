// Offline, read-only retrospective audit. Node standard library only.
const sources = [
  {
    "cohort": "FC01",
    "path": "mechinterp/bpd/experiments/nc09_fixed12/calibration/PER_ROOT_20261118.csv",
    "blob": "4d1102de3dda72d17721e3e1d8c6839e6c963c74",
    "first": 12000
  },
  {
    "cohort": "FC05",
    "path": "mechinterp/bpd/experiments/nc09_fixed12/full_tangent_calibration_fc05/results/FC05_PER_ROOT.csv",
    "blob": "53359ce370f996622ace21454a420f847602c9f3",
    "first": 16000
  }
];
function audit(inputs,sources){
  const check=(ok,msg)=>{if(!ok)throw Error(msg);};
  function csvLine(line){
    const parts=[];let v="",quote=false;
    for(let i=0;i<line.length;i++){
      const ch=line[i];
      if(ch==='"'){if(quote&&line[i+1]==='"'){v+='"';i++;}else quote=!quote;}
      else if(ch===","&&!quote){parts.push(v);v="";}
      else v+=ch;
    }
    check(!quote,"unterminated quote");parts.push(v);return parts;
  }
  function parse(raw,meta){
    const [first,...lines]=raw.trim().split(/\r?\n/), header=csvLine(first);
    const find=(re)=>{const idx=header.findIndex(h=>re.test(h));check(idx>=0,"missing column "+re);return idx;};
    const indices={root:find(/^root$/),eligible:find(/^eligible$/),tuple:find(/^rank_tuple$/),A:find(/^A_/),D:find(/^D_/),S:find(/^S_/),C:find(/^C_/),F:find(/^F_/),T:find(/^T_/)};
    const rows=lines.map(line=>{
      const v=csvLine(line);
      check(v.length===header.length,"column count");
      check(["1","True"].includes(v[indices.eligible]),"ineligible root");
      const tuple=v[indices.tuple].match(/\d+/g).map(Number);
      check(tuple.length===4&&tuple.reduce((a,b)=>a+b,0)===12,"rank tuple");
      const o={root:Number(v[indices.root]),tuple:tuple.join("-")};
      for(const k of ["A","D","S","C","F","T"]){
        check(v[indices[k]].trim()!=="","missing number");o[k]=Number(v[indices[k]]);check(Number.isFinite(o[k]),"nonfinite");
      }
      check(o.T>=0,"negative sham envelope");return o;
    });
    check(rows.length===59,"root count");
    check(new Set(rows.map(r=>r.root)).size===59,"duplicate root");
    check(rows.every((r,i)=>r.root===meta.first+i),"unexpected roster");
    return rows;
  }
  const groups=inputs.map((x,i)=>parse(x,sources[i]));
  check(groups[0].every(x=>groups[1].every(y=>x.root!==y.root)),"overlapping root ids");
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  function median(a){const s=a.slice().sort((a,b)=>a-b),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2;}
  const metrics={
    A_margin:r=>+(r.A>=.008),
    D_margin:r=>+(r.D>=.006),
    joint_proxy:r=>+(r.A>=.008&&r.D>=.006&&r.C<=.05&&r.F<=.02)
  };
  function summarize(rows){
    const tupleCounts={};for(const r of rows)tupleCounts[r.tuple]=(tupleCounts[r.tuple]||0)+1;
    return {n:rows.length,tuple_counts:tupleCounts,
      contrasts:Object.fromEntries(["A","D","S","C","F","T"].map(k=>{const xs=rows.map(r=>r[k]);return [k,{mean:mean(xs),median:median(xs),min:Math.min(...xs),max:Math.max(...xs),positive:xs.filter(x=>x>0).length}];})),
      labels:Object.fromEntries(Object.entries(metrics).map(([k,f])=>[k,rows.reduce((z,r)=>z+f(r),0)])),
      A_larger_than_T:rows.filter(r=>r.A>r.T).length,
      A_positive_but_D_nonpositive:rows.filter(r=>r.A>0&&r.D<=0).length,
      A_margin_but_joint_proxy_fail:rows.filter(r=>metrics.A_margin(r)&&!metrics.joint_proxy(r)).length};
  }
  function rng(seed){return ()=>{seed=(seed+0x6D2B79F5)|0;let t=seed;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return ((t^t>>>14)>>>0)/4294967296;};}
  function fit(train,label){
    const base=(train.reduce((s,r)=>s+label(r),0)+1)/(train.length+2), tab={};
    for(const r of train){if(!tab[r.tuple])tab[r.tuple]={n:0,y:0};tab[r.tuple].n++;tab[r.tuple].y+=label(r);}
    const prob=tuple=>tab[tuple]?(tab[tuple].y+8*base)/(tab[tuple].n+8):base;
    return {base,tab,prob};
  }
  const train=groups[0],test=groups[1];
  function score(label,index){
    const model=fit(train,label);
    const rows=test.map(r=>{const y=label(r),p=model.prob(r.tuple),p0=model.base;return {root:r.root,tuple:r.tuple,y,p,p0,delta:(p-y)**2-(p0-y)**2};});
    const r=rng(91800+index), boot=Array.from({length:10000},()=>mean(Array.from({length:rows.length},()=>rows[Math.floor(r()*rows.length)].delta))).sort((a,b)=>a-b);
    const summary={dev_prevalence:mean(train.map(label)),test_prevalence:mean(rows.map(r=>r.y)),baseline_probability:model.base,
      brier_constant:mean(rows.map(r=>(r.p0-r.y)**2)),brier_tuple:mean(rows.map(r=>(r.p-r.y)**2)),
      paired_brier_difference:mean(rows.map(r=>r.delta)),conditional_test_root_bootstrap_95:[boot[250],boot[9749]],unseen_tuple_roots:rows.filter(r=>!model.tab[r.tuple]).length,
      per_tuple:Object.fromEntries([...new Set(rows.map(r=>r.tuple))].sort().map(tuple=>{const q=rows.filter(r=>r.tuple===tuple);return [tuple,{test_n:q.length,test_positive:q.reduce((s,r)=>s+r.y,0),development_n:model.tab[tuple]?.n||0,development_positive:model.tab[tuple]?.y||0,prediction:model.prob(tuple)}];})),per_root:rows};
    return summary;
  }
  return {schema:"rsi-meta-02.archived-root-audit.v1",source:sources,cohorts:Object.fromEntries(groups.map((g,i)=>[sources[i].cohort,summarize(g)])),rank_calibration:{training:"FC01",evaluation:"FC05",pseudo_count:8,results:Object.fromEntries(Object.entries(metrics).map(([k,v],i)=>[k,score(v,i)]))},
    checks:"passed",limitations:["Retrospective analysis of exposed pilot/calibration cohorts, no fresh confirmation.","Source-only rank tuple is a coarse diagnostic, not raw activation data or a measured probability from BPD.","S uses a median sham in FC01 and a mean sham in FC05, so S is not a directly comparable estimand.","Joint proxy uses per-root margins for descriptive analysis only and is not the registered cohort-level scientific gate.","Paired Brier intervals resample test roots conditional on fitted FC01 data; they omit development-fit uncertainty.","Sham construction differs between cohorts, so changes are descriptive rather than randomized causal estimates."]};
}
const fs = require("node:fs");
const crypto = require("node:crypto");
if(process.argv.length!==4)throw Error("usage: node audit.js FC01.csv FC05.csv");
const inputs=process.argv.slice(2).map((p,i)=>{const b=fs.readFileSync(p);const sha=crypto.createHash("sha1").update(Buffer.from("blob "+b.length+"\0")).update(b).digest("hex");if(sha!==sources[i].blob)throw Error("Git blob mismatch: "+p);return b.toString("utf8");});
console.log(JSON.stringify(audit(inputs,sources),null,2));
