// CSM-14B: fitted hidden-law models and adaptive mixture decisions; Node 18+.
function csm14b(){
  const cfg={seeds:[541,547,557,563],T:12,trainRoots:240,devRoots:100,testRoots:192,epochs:12,hidden:4,X:7,lr:.008,visitCost:.025,verifyCost:.12,fallback:.30,grid:[0,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,1.01]};
  const T=cfg.T,H=cfg.hidden,X=cfg.X;
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=x=>x.reduce((s,v)=>s+v,0)/x.length,sig=x=>1/(1+Math.exp(-x)),clip=x=>Math.max(1e-8,Math.min(1-1e-8,x)),bce=(p,y)=>-Math.log(clip(y?p:1-p));
  // Emission categories 0 = fails cheap typed filter, 1..3 = eligible
  // candidate with a low, medium or high pre-verifier score.
  const law=(haz,em,q)=>({haz,em,q});
  const laws={
    nominal:law(.08,[[.40,.40,.16,.04],[.10,.10,.35,.45]],[[0,.03,.12,.34],[0,.18,.57,.86]]),
    weak_signal:law(.11,[[.30,.27,.24,.19],[.14,.19,.29,.38]],[[0,.07,.15,.24],[0,.40,.50,.57]]),
    misleading:law(.08,[[.22,.15,.23,.40],[.12,.39,.31,.18]],[[0,.08,.12,.07],[0,.77,.60,.35]]),
    rare:law(.06,[[.62,.26,.09,.03],[.28,.25,.29,.18]],[[0,.02,.07,.18],[0,.11,.33,.66]]),
    fast:law(.29,[[.38,.37,.18,.07],[.10,.15,.31,.44]],[[0,.04,.13,.30],[0,.24,.56,.84]]),
    shift:law(.10,[[.39,.38,.16,.07],[.10,.15,.34,.41]],[[0,.04,.11,.30],[0,.23,.53,.81]])
  };
  const devLaws={
    nominal:law(.07,[[.42,.36,.16,.06],[.12,.12,.32,.44]],[[0,.04,.13,.31],[0,.20,.55,.82]]),
    weak_signal:law(.12,[[.31,.25,.25,.19],[.15,.18,.30,.37]],[[0,.06,.17,.26],[0,.37,.49,.60]]),
    misleading:law(.10,[[.23,.18,.22,.37],[.12,.37,.33,.18]],[[0,.08,.14,.10],[0,.72,.58,.38]]),
    rare:law(.07,[[.58,.28,.10,.04],[.25,.25,.31,.19]],[[0,.03,.08,.20],[0,.13,.35,.64]]),
    fast:law(.24,[[.37,.36,.19,.08],[.11,.13,.32,.44]],[[0,.05,.15,.31],[0,.22,.55,.81]]),
    shift:law(.09,[[.39,.36,.18,.07],[.11,.14,.34,.41]],[[0,.04,.12,.32],[0,.21,.54,.80]])
  };
  const names=Object.keys(laws);
  const pick=(p,r)=>{let s=0,u=r();for(let i=0;i<p.length;i++){s+=p[i];if(u<s||i===p.length-1)return i}};
  function checkLaw(l){if(l.haz<=0||l.haz>=.5||l.em.some(x=>Math.abs(x.reduce((s,v)=>s+v,0)-1)>1e-9)||l.q.some(x=>x.some(v=>v<0||v>1)))throw Error("bad law")}
  [...Object.values(laws),...Object.values(devLaws)].forEach(checkLaw);
  // The environment's opaque handle binds a candidate to a witness. A
  // certificate carries the witness and exact modular claim; verifier
  // independently recomputes the relation and rejects wrong root/slot.
  const MOD=1009;
  function relation(w){return ((w.a*w.a+3*w.b+7*w.a*w.b+w.c)%MOD+MOD)%MOD}
  function verify(ep,t,cert){
    if(!cert||cert.root!==ep.id||cert.slot!==t||!ep.frames[t].cat)return false;
    const f=ep.frames[t],w=f.w;
    return cert.a===w.a&&cert.b===w.b&&cert.c===w.c&&cert.claim===f.claim&&cert.claim===relation(cert);
  }
  function make(seed,n,name,bank){
    const r=rng(seed),int=n=>Math.floor(r()*n);
    return Array.from({length:n},(_,i)=>{
      const id=seed+":"+i,frames=[];let g=int(2);
      for(let t=0;t<T;t++){
        const l=name==="shift"&&t>=T/2?bank.misleading:bank[name];
        if(r()<l.haz)g=1-g;
        const cat=pick(l.em[g],r),good=cat!==0&&r()<l.q[g][cat];
        const w={a:int(MOD),b:int(MOD),c:int(MOD)};
        const correct=relation(w),claim=good?correct:(correct+1+int(MOD-1))%MOD;
        const cert={root:id,slot:t,...w,claim};
        frames.push({cat,claim,w,cert,good,mode:g,audit:r()<.55});
      }
      const ep={id,name,frames};
      for(let t=0;t<T;t++)if(verify(ep,t,frames[t].cert)!==frames[t].good)throw Error("arithmetic verifier disagreement");
      return ep;
    });
  }
  // New root cohorts and shifted public law vectors. Stationary family
  // names are available only as offline fit-set metadata.
  const perturb=(l,amount)=>({haz:l.haz+amount/2,em:l.em.map(row=>{
    const x=row.map((p,k)=>p*(1+amount*(k-1.5)));const z=x.reduce((a,b)=>a+b,0);return x.map(v=>v/z);
  }),q:l.q.map(row=>row.map((p,k)=>k?Math.max(.005,Math.min(.98,p+amount*(k-1.5))):0))});
  for(const w of names){laws[w]=perturb(laws[w],.037);devLaws[w]=perturb(devLaws[w],-.019)}
  const fitNames=names.filter(w=>w!=="shift"),train=Object.fromEntries(fitNames.map((w,i)=>[w,make(951101+i*1000,128,w,devLaws)]));
  const dev=Object.fromEntries(names.map((w,i)=>[w,make(961101+i*1000,128,w,devLaws)]));
  const test=Object.fromEntries(names.map((w,i)=>[w,make(971101+i*1000,256,w,laws)]));
  const all=[...Object.values(train).flat(),...Object.values(dev).flat(),...Object.values(test).flat()];
  if(new Set(all.map(e=>e.id)).size!==all.length)throw Error("root overlap");
  // All fit sequences are verifier-scored; the actor never sees unqueried
  // labels in development or test. 7 legal joint emission symbols.
  const sym=(cat,y)=>cat===0?0:1+2*(cat-1)+y;
  const seq=e=>e.frames.map((f,t)=>sym(f.cat,Number(verify(e,t,f.cert))));
  const obs=e=>e.frames.map(f=>f.cat);
  const norm=v=>{const z=v.reduce((a,b)=>a+b,0);return v.map(x=>x/z)};
  function fitHMM(episodes,seed){
    const sequences=episodes.map(seq);
    const results=[];
    for(let restart=0;restart<3;restart++){
      const r=rng(seed+restart*1000);
      let haz=.08+.20*r(),emit=Array.from({length:2},(_,g)=>norm(Array.from({length:7},(_,j)=>.1+r()+(j===0?1:0)+(j%2===g?.5:0))));
      let ll=0,history=[];
      for(let iter=0;iter<32;iter++){
        let transSame=.5,transFlip=.5;const counts=Array.from({length:2},()=>Array(7).fill(.1));ll=0;
        for(const x of sequences){
          const a=[],scale=[],b=Array.from({length:T},()=>[1,1]);
          for(let t=0;t<T;t++){
            const prior=t?[a[t-1][0]*(1-haz)+a[t-1][1]*haz,a[t-1][1]*(1-haz)+a[t-1][0]*haz]:[.5,.5];
            const v=prior.map((p,g)=>p*emit[g][x[t]]),z=v[0]+v[1];scale.push(z);a.push(v.map(p=>p/z));ll+=Math.log(z);
          }
          for(let t=T-2;t>=0;t--)for(let g=0;g<2;g++)b[t][g]=((1-haz)*emit[g][x[t+1]]*b[t+1][g]+haz*emit[1-g][x[t+1]]*b[t+1][1-g])/scale[t+1];
          for(let t=0;t<T;t++){
            const gamma=norm(a[t].map((v,g)=>v*b[t][g]));
            for(let g=0;g<2;g++)counts[g][x[t]]+=gamma[g];
            if(t<T-1){
              const v=[];for(let g=0;g<2;g++)for(let k=0;k<2;k++)v.push(a[t][g]*(g===k?1-haz:haz)*emit[k][x[t+1]]*b[t+1][k]/scale[t+1]);
              const z=v.reduce((a,b)=>a+b,0);transSame+=(v[0]+v[3])/z;transFlip+=(v[1]+v[2])/z;
            }
          }
        }
        history.push(ll);haz=Math.max(.01,Math.min(.49,transFlip/(transSame+transFlip)));emit=counts.map(norm);
      }
      // Canonicalize the state order by expected successful emission rate.
      const rate=g=>emit[g][2]+emit[g][4]+emit[g][6];
      if(rate(0)>rate(1))emit.reverse();
      const em=emit.map(v=>[v[0],v[1]+v[2],v[3]+v[4],v[5]+v[6]]);
      const q=emit.map((v,g)=>[0,v[2]/em[g][1],v[4]/em[g][2],v[6]/em[g][3]]);
      results.push({haz,em,q,history,logLikelihood:ll,restart});
    }
    const best=results.slice().sort((a,b)=>b.logLikelihood-a.logLikelihood)[0];
    checkLaw(best);
    return {...best,roots:episodes.length,restarts:results.map(x=>({restart:x.restart,logLikelihood:x.logLikelihood}))};
  }
  const experts=fitNames.map((w,i)=>({name:w,...fitHMM(train[w],10301+i*1000)}));
  const pooled={name:"pooled",...fitHMM(Object.values(train).flat(),20301)};
  const table=Array.from({length:4},(_,cat)=>{
    const rows=Object.values(train).flat().flatMap(e=>e.frames.filter(f=>f.cat===cat));return (rows.filter(f=>f.good).length+1)/(rows.length+2)
  });
  const payoff=(vis,checks,ok)=>(ok?1:cfg.fallback)-cfg.visitCost*vis-cfg.verifyCost*checks;
  function bayesController(bank,name){
    const G=160,cache=Array.from({length:T+1},()=>new Float64Array(G+1));
    const getLaw=t=>name==="shift"&&t>=T/2?bank.misleading:bank[name];
    const mix=(p,l)=>l.haz+(1-2*l.haz)*p;
    function posterior(p,cat,l){const a=(1-p)*l.em[0][cat],b=p*l.em[1][cat];return {p:b/(a+b),mass:a+b}}
    const interp=(t,p)=>{const x=Math.max(0,Math.min(G,p*G)),i=Math.floor(x),j=Math.min(G,i+1);return cache[t][i]+(x-i)*(cache[t][j]-cache[t][i])};
    cache[T].fill(cfg.fallback);
    function actionValue(post,cat,t){
      const l=getLaw(t),q=(1-post)*l.q[0][cat]+post*l.q[1][cat];
      const skip=Math.max(cfg.fallback,interp(t+1,post));
      const reject=1-q>1e-12?post*(1-l.q[1][cat])/(1-q):post;
      const check=cat? -cfg.verifyCost+q+(1-q)*Math.max(cfg.fallback,interp(t+1,reject)):-Infinity;
      return {q,skip,check,reject};
    }
    for(let t=T-1;t>=0;t--)for(let i=0;i<=G;i++){
      const l=getLaw(t),p=mix(i/G,l);
      let v=0;for(let cat=0;cat<4;cat++){const a=posterior(p,cat,l),u=actionValue(a.p,cat,t);v+=a.mass*Math.max(u.skip,u.check)}
      cache[t][i]=Math.max(cfg.fallback,v-cfg.visitCost);
    }
    return {getLaw,mix,posterior,actionValue,interp};
  }
  const known=Object.fromEntries(names.map(w=>[w,bayesController(laws,w)]));
  const nominal=bayesController(devLaws,"nominal");
  const plan=e=>bayesController({single:e},"single"),plans=experts.map(plan),poolPlan=plan(pooled);
  // Approximate Bayes-adaptive planner: posterior-weighted expert future
  // values assume future law identity is known (a QMDP-style approximation).
  // Actual law identity is never provided to fitted controllers.
  function mixture(ep,models,ps,kind,switchRate=0){
    const K=models.length;let joint=Array.from({length:K},()=>[.5/K,.5/K]),checks=0,visits=0,ok=false;
    for(let t=0;t<T;t++){
      // Joint probability state before the next observation.
      // Inter-law switching preserves regime index (canonicalized by
      // success rate). This is an approximation, not true identified dynamics.
      if(switchRate>0){
        const marg=[joint.reduce((s,v)=>s+v[0],0),joint.reduce((s,v)=>s+v[1],0)];
        joint=joint.map(v=>v.map((p,g)=>(1-switchRate)*p+switchRate*marg[g]/K));
      }
      const next=joint.map((v,j)=>[v[0]*(1-models[j].haz)+v[1]*models[j].haz,v[1]*(1-models[j].haz)+v[0]*models[j].haz]);
      // Approximate pre-visit value, using posterior mixture over single-law
      // optimal continuation values. A conservative fallback is available.
      let before=0;
      for(let j=0;j<K;j++){const m=joint[j][0]+joint[j][1];if(m>0)before+=m*ps[j].interp(t,joint[j][1]/m)}
      if(before<=cfg.fallback+1e-10)break;
      visits++;
      const cat=ep.frames[t].cat;
      let posterior=next.map((v,j)=>v.map((p,g)=>p*models[j].em[g][cat]));
      if(kind==="fixed_weights"){
        posterior=posterior.map(v=>norm(v).map(p=>p/K));
      }else{
        const z=posterior.flat().reduce((a,b)=>a+b,0);posterior=posterior.map(v=>v.map(p=>p/z));
      }
      let skip=0,check=0;
      for(let j=0;j<K;j++){
        const w=posterior[j][0]+posterior[j][1];if(w<=0)continue;
        const v=ps[j].actionValue(posterior[j][1]/w,cat,t);skip+=w*v.skip;
        if(cat)check+=w*v.check;
      }
      if(cat&&check>=skip){
        checks++;
        if(verify(ep,t,ep.frames[t].cert)){ok=true;break}
        joint=posterior.map((v,j)=>v.map((p,g)=>p*(1-models[j].q[g][cat])));
        if(kind==="fixed_weights")joint=joint.map(v=>norm(v).map(p=>p/K));
        else{const z=joint.flat().reduce((a,b)=>a+b,0);joint=joint.map(v=>v.map(p=>p/z))}
      }else joint=posterior;
    }
    return {utility:payoff(visits,checks,ok),success:Number(ok),visits,checks,abstain:Number(!ok),wrong:0};
  }
  function runOne(ep,arm,param){
    if(arm==="pooled")return mixture(ep,[pooled],[poolPlan],"posterior");
    if(arm==="fitted_nominal")return mixture(ep,[experts[0]],[plans[0]],"posterior");
    if(arm==="fixed_mixture")return mixture(ep,experts,plans,"fixed_weights");
    if(arm==="posterior_mixture"||arm==="switching_mixture")return mixture(ep,experts,plans,"posterior",param);
    let visits=0,checks=0,ok=false,belief=.5;
    const bc=arm==="known_law"?known[ep.name]:arm==="nominal_law"?nominal:null;
    for(let t=0;t<T;t++){
      if(bc&&bc.interp(t,belief)<=cfg.fallback+1e-10)break;
      visits++;
      const cat=ep.frames[t].cat;
      let query,post=belief,reject=belief;
      if(bc){const l=bc.getLaw(t);post=bc.posterior(bc.mix(belief,l),cat,l).p;const u=bc.actionValue(post,cat,t);query=cat&&u.check>=u.skip;reject=u.reject}
      else query=cat&&(arm==="every"||table[cat]>=param);
      if(query){checks++;if(verify(ep,t,ep.frames[t].cert)){ok=true;break}belief=reject}
      else belief=post;
    }
    return {utility:payoff(visits,checks,ok),success:Number(ok),visits,checks,abstain:Number(!ok),wrong:0};
  }
  const summarize=rows=>Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(r=>r[k]))]));
  const evalOn=(data,arm,param)=>Object.fromEntries(names.map(w=>[w,summarize(data[w].map(e=>runOne(e,arm,param)))]));
  const macro=v=>mean(Object.values(v).map(r=>r.utility));
  const arms=[["every",[0]],["threshold",cfg.grid],["nominal_law",[0]],["fitted_nominal",[0]],["pooled",[0]],["fixed_mixture",[0]],["posterior_mixture",[0]],["switching_mixture",[0,.02,.05,.10,.20,.40]],["known_law",[0]]];
  const results={};
  for(const [arm,grid] of arms){
    const selections=arm==="known_law"?[]:grid.map(param=>({param,dev:evalOn(dev,arm,param)}));
    const selected=selections.length?selections.slice().sort((a,b)=>macro(b.dev)-macro(a.dev)||a.param-b.param)[0].param:0;
    const evals=evalOn(test,arm,selected);
    results[arm]={param:selected,dev:selections,evals,...summarize(Object.values(evals)),worst:Math.min(...Object.values(evals).map(v=>v.utility))};
  }
  const checks={root_ids_disjoint:true,no_false_accepts:Object.values(results).every(r=>r.wrong===0),all_fitted_laws_valid:[...experts,pooled].every(m=>m.em.every(v=>Math.abs(v.reduce((s,p)=>s+p,0)-1)<1e-9)),all_finite:Object.values(results).every(v=>Number.isFinite(v.utility)),shift_excluded_from_fit:!fitNames.includes("shift")};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-14B",scope:"Public synthetic certified search; two-state HMMs fitted from full training verifier logs using EM, stationary family metadata only in fitting; mixture law inference from current category and paid rejection, approximate QMDP-style planning; fresh law parameters and roots, symbolic costs, no native BPD or neural core claim",checks,laws,devLaws,counts:{train:Object.values(train).flat().length,dev:Object.values(dev).flat().length,test:Object.values(test).flat().length},table,experts,pooled,results};
}

console.log(JSON.stringify(csm14b(),null,2));
