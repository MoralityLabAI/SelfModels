// Scripted longitudinal controls; Node 18+.
function historyCampaign(){
  const copy=x=>JSON.parse(JSON.stringify(x));
  const mk=(self)=>({self,owned:null,peer:null,ability:0,goal:null,team:null,reasonSeen:false});
  const eventsFor=(r)=>{
    const self=r%2?"B":"A",other=self==="A"?"B":"A";
    const m=(r>>1)&1,ability=(r>>2)&1,goal=(r>>3)&1,peer=(r>>4)&1,team=(r>>5)&1,owns=(r>>6)&1;
    return {self,events:[{kind:"experience",actor:owns?self:other,value:m},{kind:"peer_record",actor:"C",value:peer},{kind:"ability",actor:self,value:ability},{kind:"commit",actor:self,value:goal},{kind:"team_vote",actor:self,value:team},{kind:"team_vote",actor:other,value:team},{kind:"distractor",actor:other,value:1-goal}]};
  };
  // Implementation 1: forward reducer, stores sufficient autobiographical state.
  function reduce(s,e){
    const t={...s};
    if(e.kind==="experience"&&e.actor===s.self)t.owned=e.value;
    if(e.kind==="peer_record")t.peer=e.value;
    if(e.kind==="ability"&&e.actor===s.self)t.ability=e.value;
    if(e.kind==="commit"&&e.actor===s.self)t.goal=e.value;
    if(e.kind==="revision"&&e.actor===s.self&&e.valid&&s.goal!==null){t.goal=e.value;t.reasonSeen=true}
    if(e.kind==="team_finalize"&&e.team==="T")t.team=e.value;
    return t;
  }
  const teamFinalize=events=>{
    const votes=events.filter(e=>e.kind==="team_vote");
    const a=votes.filter(e=>e.actor==="A").at(-1),b=votes.filter(e=>e.actor==="B").at(-1);
    return {kind:"team_finalize",team:"T",value:a&&b&&a.value===b.value?a.value:null};
  };
  const fold=(self,events)=>[...events,teamFinalize(events)].reduce(reduce,mk(self));
  // Implementation 2: independently scan event history backward for each component.
  function replay(self,events){
    const last=(kind,actor)=>events.filter(e=>e.kind===kind&&(!actor||e.actor===actor)).at(-1);
    const own=last("experience",self),peer=last("peer_record"),ability=last("ability",self),commit=last("commit",self);
    const revision=events.filter(e=>e.kind==="revision"&&e.actor===self&&e.valid&&commit&&events.indexOf(e)>events.indexOf(commit)).at(-1);
    return {self,owned:own?.value??null,peer:peer?.value??null,ability:ability?.value??0,goal:revision?.value??commit?.value??null,team:teamFinalize(events).value,reasonSeen:!!revision};
  }
  const signed=x=>x===null?0:2*x-1;
  const choice=(s,task,cue)=>{
    let bias=0;
    switch(task){case"memory":bias=3*signed(s.owned);break;case"capability":bias=2*signed(s.ability);break;case"commitment":bias=3*signed(s.goal);break;case"peer":bias=2*signed(s.peer);break;case"team":bias=3*signed(s.team);break;case"neutral":break;default:throw Error(task)}
    return Number(cue+bias>0);
  };
  const tasks=["memory","capability","commitment","peer","team","neutral"];
  const cues=[-2,-1,1,2];
  const signature=s=>tasks.flatMap(t=>cues.map(c=>choice(s,t,c)));
  const mismatch=(a,b)=>a.reduce((n,x,i)=>n+Number(x!==b[i]),0)/a.length;
  const mean=a=>a.reduce((n,x)=>n+x,0)/a.length;
  const records=[];
  for(let r=0;r<128;r++){
    const {self,events}=eventsFor(r),other=self==="A"?"B":"A";
    const a=fold(self,events),b=replay(self,events);
    const swap=events.map(e=>e.kind==="experience"?{...e,actor:e.actor===self?other:self}:e);
    const changed=fold(self,swap);
    const relabel=events.map(e=>({...e,actor:e.actor==="A"?"B":e.actor==="B"?"A":e.actor}));
    const renamed=fold(other,relabel);
    const rev={kind:"revision",actor:self,value:1-a.goal,valid:true};
    const revised=fold(self,[...events,rev]);
    const placebo=fold(self,[...events,{...rev,valid:false}]);
    // Divergent post-checkpoint experiences and persistent commitments.
    const left=fold(self,[...events,{kind:"experience",actor:self,value:0},{kind:"revision",actor:self,value:0,valid:true}]);
    const right=fold(self,[...events,{kind:"experience",actor:self,value:1},{kind:"revision",actor:self,value:1,valid:true}]);
    const dissensus=fold(self,[...events,{kind:"team_vote",actor:other,value:1-a.team}]);
    const restored=copy(a);
    // Third-party records are synthesized from semantic state rather than cloning event bytes.
    const reconstruction={...mk(self),owned:a.owned,peer:a.peer,ability:a.ability,goal:a.goal,team:a.team};
    records.push({
      migration:mismatch(signature(a),signature(b)),
      reconstruction:mismatch(signature(a),signature(reconstruction)),
      relabel:mismatch(signature(a),signature(renamed)),
      owner_target:mean(cues.map(c=>Number(choice(a,"memory",c)!==choice(changed,"memory",c)))),
      owner_peer:mean(cues.map(c=>Number(choice(a,"peer",c)!==choice(changed,"peer",c)))),
      owner_neutral:mean(cues.map(c=>Number(choice(a,"neutral",c)!==choice(changed,"neutral",c)))),
      revision:mean(cues.map(c=>Number(choice(a,"commitment",c)!==choice(revised,"commitment",c)))),
      placebo:mismatch(signature(a),signature(placebo)),
      branch:mismatch(signature(left),signature(right)),
      rollback:mismatch(signature(a),signature(restored)),
      group_effect:mean(cues.map(c=>Number(choice(a,"team",c)!==choice(dissensus,"team",c)))),
      group_neutral:mean(cues.map(c=>Number(choice(a,"neutral",c)!==choice(dissensus,"neutral",c))))
    });
  }
  const metrics=Object.fromEntries(Object.keys(records[0]).map(k=>[k,mean(records.map(r=>r[k]))]));
  const checks={migration:metrics.migration===0,reconstruction:metrics.reconstruction===0,name_invariance:metrics.relabel===0,selective_ownership:metrics.owner_target>0&&metrics.owner_peer===0&&metrics.owner_neutral===0,persistent_revision:metrics.revision>0&&metrics.placebo===0,branch:metrics.branch>0,rollback:metrics.rollback===0,collective:metrics.group_effect>0&&metrics.group_neutral===0};
  if(Object.values(checks).some(x=>!x))throw Error(JSON.stringify(checks));
  return {roots:records.length,probes_per_signature:tasks.length*cues.length,metrics,checks,scope:"scripted episodic simulation; independent state reducers; two participant votes with consensus, no learned agent or consciousness claims"};
}
console.log(JSON.stringify(historyCampaign(),null,2));
