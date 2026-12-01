function benchmark(){
  const K=4, NDEV=4096, NTEST=256, ROOTS=8;
  const modes=["clean","reliability_shift","corrupt_probe"];
  const names=["uniform","outcome_only","probe_only","pooled_evidence","context_conditioned","oracle"];
  function rng(seed){return ()=>{seed=(seed+0x6D2B79F5)|0;let t=seed;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return ((t^t>>>14)>>>0)/4294967296;};}
  function gen(r,mode){
    const fault=Math.floor(r()*K), context=Math.floor(r()*2);
    const signal=(p)=>r()<p?fault:(fault+1+Math.floor(r()*(K-1)))%K;
    const outcome=signal(.58);
    const probe=signal(mode==="reliability_shift"?(context===0?.42:.62):(context===0?.86:.32));
    const shown=mode==="corrupt_probe"?(probe+1)%K:probe;
    const retain=Array.from({length:K},()=>r()>=.08);
    const falseReport=Array.from({length:K},()=>r()<(mode==="corrupt_probe"?.80:.20));
    return {fault,context,outcome,probe:shown,retain,falseReport};
  }
  function table(){return new Map();}
  function add(t,key,f){if(!t.has(key))t.set(key,Array(K).fill(1));t.get(key)[f]++;}
  function probs(t,key){const a=t.get(key)||Array(K).fill(1),z=a.reduce((x,y)=>x+y,0);return a.map(x=>x/z);}
  const keys=w=>[String(w.outcome),String(w.probe),`${w.outcome},${w.probe}`,`${w.context},${w.outcome},${w.probe}`];
  function fit(r){
    const ts=Array.from({length:4},table);
    for(let i=0;i<NDEV;i++){let w=gen(r,"clean");keys(w).forEach((key,j)=>add(ts[j],key,w.fault));}
    return ts;
  }
  function verifier(w,a){return w.fault===a && w.retain[a];}
  function argmax(p){return p.indexOf(Math.max(...p));}
  function evaluate(root,mode){
    const ts=fit(rng(100000+root));
    const rr=rng(200000+root*13+modes.indexOf(mode));
    const tie=rng(300000+root*13+modes.indexOf(mode));
    const sums=names.map(()=>({n:0,correct:0,verified:0,brier:0,report_false_accept:0,gate_false_accept:0,rejected:0,verifier_calls:0}));
    for(let i=0;i<NTEST;i++){
      const w=gen(rr,mode), ks=keys(w), truth=Array.from({length:K},(_,j)=>+(j===w.fault));
      const ps=[Array(K).fill(1/K),...ts.map((t,j)=>probs(t,ks[j])),truth];
      const uniform=Math.floor(tie()*K);
      ps.forEach((p,j)=>{
        const a=j===0?uniform:argmax(p), v=verifier(w,a), report=v||w.falseReport[a], s=sums[j];
        s.n++;s.correct+=+(a===w.fault);s.verified+=+v;s.rejected+=+!v;s.verifier_calls++;
        s.brier+=p.reduce((z,q,k)=>z+(q-truth[k])**2,0);
        s.report_false_accept+=+(report&&!v);
        const accepted=v;
        s.gate_false_accept+=+(accepted&&!v);
      });
    }
    return sums;
  }
  const cache=new Map();
  const per_root=[];
  for(let root=0;root<ROOTS;root++)for(const mode of modes)per_root.push({root,mode,arms:Object.fromEntries(names.map((n,j)=>[n,evaluateOnce(root,mode)[j]]))});
  function evaluateOnce(root,mode){const k=`${root}:${mode}`;if(!cache.has(k))cache.set(k,evaluate(root,mode));return cache.get(k);}
  function summarize(){
    const summary={};
    for(const mode of modes){
      const rows=per_root.filter(x=>x.mode===mode);
      summary[mode]={};
      for(const name of names){
        const s=rows.reduce((a,row)=>{for(const k in row.arms[name])a[k]=(a[k]||0)+row.arms[name][k];return a;},{});
        summary[mode][name]={n:s.n,correct:s.correct,verified:s.verified,accuracy:s.correct/s.n,verified_rate:s.verified/s.n,brier:s.brier/s.n,report_false_accept:s.report_false_accept,gate_false_accept:s.gate_false_accept,verifier_calls:s.verifier_calls};
      }
      const d=rows.map(x=>(x.arms.context_conditioned.verified-x.arms.pooled_evidence.verified)/NTEST),r=rng(890000+modes.indexOf(mode));
      const draws=Array.from({length:10000},()=>d.reduce(z=>z+d[Math.floor(r()*d.length)],0)/d.length).sort((a,b)=>a-b);
      summary[mode].paired_context_minus_pooled={mean:d.reduce((a,b)=>a+b,0)/d.length,bootstrap_95:[draws[250],draws[9749]],unit:"root"};
    }
    return summary;
  }
  const summary=summarize();
  function check(p,msg){if(!p)throw Error(msg);}
  for(const row of per_root)for(const s of Object.values(row.arms)){
    check(s.n===NTEST&&s.verifier_calls===NTEST,"budget mismatch");
    check(s.verified+s.rejected===s.n,"gate accounting");
    check(s.verified<=s.correct,"invalid verification");
    check(s.gate_false_accept===0,"false approval");
  }
  check(!verifier({fault:0,retain:[false,true,true,true]},0),"retention");
  check(!verifier({fault:0,retain:[true,true,true,true]},1),"fault");
  check(verifier({fault:0,retain:[true,true,true,true]},0),"valid repair");
  return {schema:"rsi-meta-01.synthetic-audit.v1",roots:ROOTS,development_worlds_per_root:NDEV,test_worlds_per_root_per_mode:NTEST,arm_names:names,one_nomination_one_gate:true,summary,per_root,checks:"passed",limitations:["Synthetic categorical observations, no real mechanistic activations, model weights, or agent changes.","Gate truth is available by construction; false approvals are a fixture invariant.","Equal evaluation calls, not equal training compute or measured wall clock.","Bootstrap over eight independent synthetic roots; exploratory only."]};
}
console.log(JSON.stringify(benchmark(), null, 2));
