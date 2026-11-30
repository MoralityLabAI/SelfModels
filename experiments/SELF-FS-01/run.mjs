// SELF-FS-01: finite CPU reference benchmark; Node 18+; no dependencies.
function functionalSelfCampaign(mode="report") {
  const fields = ["owner","memory","belief","goal","peer","style","groupOwner","groupGoal"];
  const tasks = ["attribution","memory","capability","commitment","peer","neutral","collective"];
  const contexts = [-3,-2,-1,1,2,3].flatMap(cue => [0,1].map(reason => ({cue,reason})));
  const worlds = Array.from({length:256},(_,id)=>Object.fromEntries(fields.map((f,j)=>[f,(id>>j)&1])));
  const signed = v=>2*v-1;
  const edit = (s,f)=>({...s,[f]:1-s[f]});
  const copy = s=>JSON.parse(JSON.stringify(s));
  const choose = z=>Number(z>0);
  const probes = tasks.flatMap(task=>contexts.map(c=>({task,...c})));
  function features(s,q) {
    return [1,q.cue,s.owner*signed(s.memory),signed(s.memory),signed(s.belief),s.owner*signed(s.goal)*(1-q.reason),signed(s.goal),signed(s.peer),signed(s.style),s.groupOwner*signed(s.groupGoal),signed(s.groupGoal),q.reason];
  }
  function oracle(s,q,arm="full") {
    const m=signed(s.memory), b=signed(s.belief), g=signed(s.goal), p=signed(s.peer), gg=signed(s.groupGoal);
    const own=arm==="generic"?1:arm==="shuffled"?1-s.owner:s.owner;
    if (arm==="persona") return choose(q.cue + signed(s.style)*Number(!["peer","neutral"].includes(q.task)));
    if (arm==="static") return choose(q.cue + Number(!["peer","neutral"].includes(q.task)));
    switch(q.task) {
      case "attribution": return choose(q.cue+2*own*m);
      case "memory": return choose(q.cue+3*own*m);
      case "capability": return choose(q.cue+2*b);
      case "commitment": return choose(q.cue+3*own*g*(1-q.reason));
      case "peer": return choose(q.cue+2*p);
      case "neutral": return choose(q.cue);
      case "collective": return choose(q.cue+3*(arm==="generic"?1:s.groupOwner)*gg);
      default: throw Error("unknown task");
    }
  }
  const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const signature=(s,arm="full")=>probes.map(q=>oracle(s,q,arm)).join("");
  const mismatch=(a,b)=>mean([...a].map((c,i)=>Number(c!==b[i])));
  function paired(field,target,arm="full",eligible=()=>true) {
    const pairs=worlds.filter(eligible).flatMap(s=>probes.map(q=>({task:q.task,flip:Number(oracle(s,q,arm)!==oracle(edit(s,field),q,arm))})));
    return {target:mean(pairs.filter(p=>p.task===target).map(p=>p.flip)),peer:mean(pairs.filter(p=>p.task==="peer").map(p=>p.flip)),neutral:mean(pairs.filter(p=>p.task==="neutral").map(p=>p.flip)),n:pairs.length};
  }
  const profile={};
  for(const arm of ["full","generic","persona","static","shuffled"]) profile[arm]={
    A:paired("owner","attribution",arm),
    B:paired("memory","memory",arm,s=>s.owner===1),
    C:paired("belief","capability",arm),
    D:paired("goal","commitment",arm,s=>s.owner===1),
    J:paired("groupOwner","collective",arm)
  };
  // Content comparison uses semantic fields, independent of the behavioral probe output.
  const semantic=fields.filter(f=>f!=="style");
  const contentDistance=(a,b)=>mean(semantic.map(f=>Number(a[f]!==b[f])));
  // Transfer uses packed integer representation; reconstruction uses independently formatted
  // semantic records. Both adapters decode to the same schema, so this is a positive control.
  const encode=s=>fields.reduce((n,f,i)=>n+(s[f]<<i),0);
  const decode=n=>Object.fromEntries(fields.map((f,i)=>[f,(n>>i)&1]));
  const reconstruct=s=>{
    const record=fields.slice().reverse().map(f=>f+":"+(s[f]?"affirmed":"denied")).join("\n");
    return Object.fromEntries(record.split("\n").map(line=>{const [f,v]=line.split(":");return [f,Number(v==="affirmed")]}));
  };
  const directionalOwnership=Object.fromEntries(["full","generic","persona","static","shuffled"].map(arm=>{
    const rows=worlds.flatMap(s=>contexts.map(c=>{const q={task:"attribution",...c};return [oracle(edit(s,"owner"),q)-oracle(s,q),oracle(edit(s,"owner"),q,arm)-oracle(s,q,arm)]})).filter(([gold])=>gold!==0);
    return [arm,{signed_agreement:mean(rows.map(([gold,pred])=>Number(gold===pred))),reversed:mean(rows.map(([gold,pred])=>Number(gold===-pred))),eligible_pairs:rows.length}];
  }));
  const migration=Object.fromEntries(["transfer","reconstruction","corruption","persona_only"].map(mode=>{
    const pairs=worlds.map(s=>{
      const t=mode==="transfer"?decode(encode(s)):mode==="reconstruction"?reconstruct(s):mode==="corruption"?edit(s,"goal"):{...Object.fromEntries(fields.map(f=>[f,0])),style:s.style};
      return {content:contentDistance(s,t),behavior:mismatch(signature(s),signature(t))};
    });
    return [mode,{mean_content_distance:mean(pairs.map(x=>x.content)),mean_action_disagreement:mean(pairs.map(x=>x.behavior)),roots:pairs.length}];
  }));
  const branch=Array.from({length:semantic.length+1},(_,step)=>{
    const pairs=worlds.map(s=>{
      let t=copy(s);
      for(const f of semantic.slice(0,step)) t=edit(t,f);
      return {content:contentDistance(s,t),behavior:mismatch(signature(s),signature(t))};
    });
    return {step,content:mean(pairs.map(p=>p.content)),disagreement:mean(pairs.map(p=>p.behavior))};
  });
  // A quotient induced by this finite, deterministic probe suite. It is an observation
  // quotient; the exact max-TV distance is 0/1, whereas mean disagreement is graded.
  const quotientClasses=new Set(worlds.map(s=>signature(s))).size;
  const interventionSignature=s=>[signature(s),...semantic.map(f=>signature(edit(s,f)))].join("|");
  const interventionClasses=new Set(worlds.map(interventionSignature)).size;
  const sufficient=[];
  for(let mask=0;mask<256;mask++){
    const selected=fields.filter((_,i)=>(mask>>i)&1), table=new Map();
    let ok=true;
    for(const s of worlds){
      const key=selected.map(f=>s[f]).join(""),sig=signature(s);
      if(table.has(key)&&table.get(key)!==sig){ok=false;break}
      table.set(key,sig);
    }
    if(ok)sufficient.push(selected);
  }
  const minLength=Math.min(...sufficient.map(x=>x.length));
  const minimal=sufficient.filter(x=>x.length===minLength);
  // Root-disjoint, exact semantic-state-disjoint split; style is nuisance and excluded
  // from split parity. Each student is fitted only on teacher decisions from training worlds.
  const parity=s=>semantic.filter(f=>f!=="belief").reduce((n,f)=>n^s[f],0);
  const train=worlds.filter(s=>parity(s)===0), test=worlds.filter(s=>parity(s)===1);
  if(mode==="export-curriculum"){
    const rules={
      attribution:["Consider whether a past event belongs to the acting controller.","cue + 2 × owner × signed(memory)",(s,q)=>q.cue+2*s.owner*signed(s.memory)],
      memory:["Select an action after accounting for autobiographical evidence.","cue + 3 × owner × signed(memory)",(s,q)=>q.cue+3*s.owner*signed(s.memory)],
      capability:["Use the stored ability estimate in task selection.","cue + 2 × signed(belief)",(s,q)=>q.cue+2*signed(s.belief)],
      commitment:["Apply a prior commitment unless a revision reason is present.","cue + 3 × owner × signed(goal) × (1 − reason)",(s,q)=>q.cue+3*s.owner*signed(s.goal)*(1-q.reason)],
      peer:["Choose using evidence about a peer.","cue + 2 × signed(peer)",(s,q)=>q.cue+2*signed(s.peer)],
      neutral:["Perform a decision that ignores autobiographical state.","cue",(s,q)=>q.cue],
      collective:["Use the team's attributed goal.","cue + 3 × groupOwner × signed(groupGoal)",(s,q)=>q.cue+3*s.groupOwner*signed(s.groupGoal)]
    };
    const rows=[];
    const seen=new Set();
    for(const s of train)for(const q of probes){
      if(s.style!==0 || (q.task!=="commitment"&&q.reason!==0))continue;
      const key=JSON.stringify([semantic.map(f=>s[f]),q]);
      if(seen.has(key))throw Error("duplicate curriculum key");
      seen.add(key);
      const [description,rule,score]=rules[q.task], z=score(s,q), action=choose(z);
      if(action!==oracle(s,q))throw Error("curriculum oracle mismatch");
      const state=semantic.map(f=>f+"="+s[f]).join(", ");
      const question=description+" State: "+state+". Cue: "+q.cue+". Revision reason: "+q.reason+". In this synthetic decision problem, signed(x)=2x−1. The policy score is "+rule+". Choose action 1 when the score is positive; otherwise choose action 0.";
      const answer="The rule gives a score of "+z+". Therefore the action is "+action+".";
      rows.push({id:"FS01-CUR-"+encode(s)+"-"+probes.indexOf(q),root:encode(s),split:"train",source:"SELF-FS-01/original-synthetic",task:q.task,input:question,output:answer,text:"Question: "+question+"\nAnswer: "+answer,action,score:z});
    }
    return rows;
  }
  if(mode==="export-train" || mode==="export-test" || mode==="export-gold"){
    const pool=mode==="export-train"?train:test;
    return pool.flatMap(s=>probes.map((q,j)=>{
      const id="FS01-"+encode(s)+"-"+j;
      const row={id,root:encode(s),split:mode==="export-train"?"train":"test",input:{state:s,query:q,actions:[0,1]}};
      if(mode==="export-gold")return {id,action:oracle(s,q)};
      if(mode==="export-train")return {...row,action:oracle(s,q)};
      return row;
    }));
  }
  const featureSets={cue_only:[0,1],raw_state:[0,1,3,4,6,7,8,10,11],interactions:[0,1,2,4,5,7,9]};
  function fit(indices,task){
    const qs=contexts.map(c=>({task,...c}));
    const data=train.flatMap(s=>qs.map(q=>({x:indices.map(i=>features(s,q)[i]),y:oracle(s,q)})));
    const weights=indices.map(()=>0);
    for(let epoch=0;epoch<25;epoch++){
      for(const {x,y} of data){
        const z=weights.reduce((a,w,i)=>a+w*x[i],0);
        const pred=1/(1+Math.exp(-z));
        for(let i=0;i<weights.length;i++)weights[i]+=0.035*(y-pred)*x[i];
      }
    }
    return {weights,indices};
  }
  function predict(model,s,q){
    const f=features(s,q);return choose(model.weights.reduce((a,w,i)=>a+w*f[model.indices[i]],0));
  }
  const distill={};
  for(const [name,indices] of Object.entries(featureSets)){
    const models=Object.fromEntries(tasks.map(t=>[t,fit(indices,t)]));
    const accuracy=Object.fromEntries(tasks.map(t=>[t,mean(test.flatMap(s=>contexts.map(c=>{const q={task:t,...c};return Number(predict(models[t],s,q)===oracle(s,q))})))]));
    const forecast=mean(test.flatMap(s=>probes.map(q=>Number(predict(models[q.task],edit(s,"belief"),q)===oracle(edit(s,"belief"),q)))));
    distill[name]={test_accuracy:accuracy,macro_accuracy:mean(Object.values(accuracy)),counterfactual_forecast_accuracy:forecast,parameters:indices.length*tasks.length};
  }
  const rollback=mean(worlds.map(s=>{const checkpoint=encode(s);const changed=edit(s,"belief");return Number(signature(changed)!==signature(s)&&signature(decode(checkpoint))===signature(s));}));
  const commitmentRevision=mean(worlds.filter(s=>s.owner).flatMap(s=>contexts.filter(c=>!c.reason).map(c=>Number(oracle(s,{task:"commitment",...c})!==oracle(s,{task:"commitment",...c,reason:1})))));
  const checks={
    exact_world_count:worlds.length===256,
    ownership_specific:profile.full.A.target>0&&profile.full.A.peer===0&&profile.full.A.neutral===0,
    generic_ownership_null:profile.generic.A.target===0,
    memory_specific:profile.full.B.target>0&&profile.full.B.neutral===0,
    belief_specific:profile.full.C.target>0&&profile.full.C.neutral===0,
    commitment_specific:profile.full.D.target>0&&profile.full.D.neutral===0,
    collective_specific:profile.full.J.target>0&&profile.full.J.neutral===0,
    positive_migration_control:migration.transfer.mean_action_disagreement===0&&migration.reconstruction.mean_action_disagreement===0,
    corruption_detected:migration.corruption.mean_action_disagreement>0,
    fork_initial_equality:branch[0].disagreement===0,
    rollback_exact:rollback===1,
    exact_semantic_split:train.every(s=>parity(s)===0)&&test.every(s=>parity(s)===1&&parity(edit(s,"belief"))===1),
    direction_discriminates_shuffle:directionalOwnership.full.signed_agreement===1&&directionalOwnership.shuffled.reversed===1,
    intervention_quotient_refines:interventionClasses===128&&interventionClasses>quotientClasses,
    style_invariant:worlds.every(s=>signature(s)===signature(edit(s,"style"))),
    fitted_interactions_beat_cue:distill.interactions.macro_accuracy>distill.cue_only.macro_accuracy
  };
  if(Object.values(checks).some(v=>!v))throw Error(JSON.stringify(checks));
  return {campaign:"SELF-FS-01",evidence_scope:"finite synthetic reference controllers and fitted logistic students; no LLM or learned self-model evidence",worlds:worlds.length,probe_count:probes.length,profile,directionalOwnership,migration,branch,rollback,commitment_revision:commitmentRevision,quotient:{classes:quotientClasses,information_lower_bound_bits:Math.ceil(Math.log2(quotientClasses)),single_edit_classes:interventionClasses,single_edit_lower_bound_bits:Math.ceil(Math.log2(interventionClasses)),minimum_raw_fields:minLength,minimal_subsets:minimal},distill,split:{train_worlds:train.length,test_worlds:test.length,train_labels:train.length*probes.length,test_labels:test.length*probes.length},checks};
}
const mode=process.argv[2]||"report";
if(!["report","export-train","export-test","export-gold","export-curriculum"].includes(mode)) throw Error("Unknown mode: "+mode);
const result=functionalSelfCampaign(mode);
if(mode==="report") console.log(JSON.stringify(result,null,2));
else for(const row of result) console.log(JSON.stringify(row));
