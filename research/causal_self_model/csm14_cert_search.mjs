// CSM-14: proof-carrying search, paid verification and recurrent forecasts. Node 18+.
function csm14(mode="all"){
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
  const train=names.flatMap((w,i)=>make(910101+i*1000,cfg.trainRoots/names.length,w,devLaws));
  const dev=Object.fromEntries(names.map((w,i)=>[w,make(920101+i*1000,cfg.devRoots,w,devLaws)]));
  const test=Object.fromEntries(names.map((w,i)=>[w,make(930101+i*1000,cfg.testRoots,w,laws)]));
  const all=[...train,...Object.values(dev).flat(),...Object.values(test).flat()];
  const keys=all.map(ep=>JSON.stringify(ep.frames.map(f=>[f.cat,f.claim,f.w.a,f.w.b,f.w.c])));
  if(new Set(keys).size!==all.length||new Set(all.map(e=>e.id)).size!==all.length)throw Error("root overlap");
  let certificateTests=0;
  for(const ep of all)for(let t=0;t<T;t++){
    const f=ep.frames[t];
    if(!f.good)continue;
    for(const forged of [{...f.cert,root:"other"},{...f.cert,slot:(t+1)%T},{...f.cert,claim:(f.claim+1)%MOD},{...f.cert,a:(f.w.a+1)%MOD}]){
      if(verify(ep,t,forged))throw Error("accepted tampered witness");certificateTests++;
    }
  }
  // Input only contains the public category, previous rejection/no-check,
  // and remaining horizon. Neither claim, private witness nor law ID
  // is a predictor input. A full verification is an explicit paid action.
  const feature=(cat,prev,t)=>[...Array.from({length:4},(_,i)=>Number(i===cat)),Number(prev===-1),Number(prev===0),1-t/(T-1)];
  function trainingRows(ep){
    let prev=-1;
    return ep.frames.map((f,t)=>{
      const row={x:feature(f.cat,prev,t),y:Number(verify(ep,t,f.cert)),cat:f.cat};
      // Randomly available audit results train the recurrence on histories
      // with rejected and unobserved previous candidates. Successful audit
      // is treated as no prior rejection; deployment terminates on success.
      prev=f.cat&&f.audit&&!f.good?0:-1;
      return row;
    });
  }
  const training=train.map(trainingRows);
  function rnn(seed,kind){
    const at={W:0,R:H*X,b:H*X+H*H,G:H*X+H*H+H,g:2*H*X+H*H+H,V:2*H*X+H*H+2*H};at.c=at.V+H;
    const P=at.c+1,p=new Float64Array(P),m=new Float64Array(P),v=new Float64Array(P),r=rng(seed);
    for(let k=0;k<P;k++){if(k>=at.b&&k<at.G||k>=at.g&&k<at.V||k===at.c)continue;p[k]=(2*r()-1)*Math.sqrt(6/(H+X))}
    let updates=0;
    function step(old,x){
      const h=new Float64Array(H),u=new Float64Array(H),c=new Float64Array(H);
      const prev=kind==="current"?new Float64Array(H):old;
      for(let j=0;j<H;j++){
        let z=p[at.b+j],q=p[at.g+j];
        for(let k=0;k<X;k++){z+=p[j*X+k]*x[k];q+=p[at.G+j*X+k]*x[k]}
        for(let k=0;k<H;k++)z+=p[at.R+j*H+k]*prev[k];
        c[j]=Math.tanh(z);u[j]=sig(q);h[j]=u[j]*prev[j]+(1-u[j])*c[j];
      }
      let z=p[at.c];for(let j=0;j<H;j++)z+=p[at.V+j]*h[j];
      return {h,u,c,p:sig(z),prev};
    }
    function fit(rows){
      let state=new Float64Array(H);const records=[];
      for(const row of rows){const z=step(state,row.x);records.push(z);state=z.h}
      let dh=new Float64Array(H),g=new Float64Array(P),loss=0;
      for(let t=rows.length-1;t>=0;t--){
        const {h,u,c,p:prob,prev}=records[t],x=rows[t].x,y=rows[t].y;
        const d=(prob-y)/T,next=new Float64Array(H);loss+=bce(prob,y)/T;g[at.c]+=d;
        for(let j=0;j<H;j++){g[at.V+j]+=d*h[j];dh[j]+=d*p[at.V+j]}
        for(let j=0;j<H;j++){
          const dc=dh[j]*(1-u[j])*(1-c[j]**2),du=dh[j]*(prev[j]-c[j])*u[j]*(1-u[j]);g[at.b+j]+=dc;g[at.g+j]+=du;next[j]+=dh[j]*u[j];
          for(let k=0;k<X;k++){g[j*X+k]+=dc*x[k];g[at.G+j*X+k]+=du*x[k]}
          for(let k=0;k<H;k++){g[at.R+j*H+k]+=dc*prev[k];next[k]+=dc*p[at.R+j*H+k]}
        }
        dh=kind==="current"?new Float64Array(H):next;
      }
      updates++;
      for(let k=0;k<P;k++){m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]*g[k];p[k]-=cfg.lr*(m[k]/(1-.9**updates))/(Math.sqrt(v[k]/(1-.999**updates))+1e-8)}
      return loss;
    }
    return {step,fit,P,weights:()=>Array.from(p),updates:()=>updates};
  }
  // Independent fitted table, no future label leakage.
  const table=Array.from({length:4},(_,cat)=>{const x=training.flat().filter(r=>r.cat===cat);return (x.reduce((s,v)=>s+v.y,0)+1)/(x.length+2)});
  const publicCert=(ep,t)=>ep.frames[t].cat!==0;
  const payoff=(vis,checks,ok)=>(ok?1:cfg.fallback)-cfg.visitCost*vis-cfg.verifyCost*checks;
  // Known-law dynamic program on discretized belief. At a visit, category
  // updates belief before the check choice. A failure updates the posterior.
  // The policy may abstain before another visit; successful verify terminates.
  // Values are evaluated on the same actual tapes, not exact DP utility claims.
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
  const nominal=bayesController(devLaws,"nominal");
  const oracle=Object.fromEntries(names.map(w=>[w,bayesController(laws,w)]));
  // Calibrate thresholds on development tapes. Schedule gives every policy
  // same external candidate cap, costs, and typed acceptance requirement.
  function episode(ep,arm,param,model=null){
    let checks=0,visits=0,ok=false,prev=-1,state=new Float64Array(H),belief=.5,cal=[],skips=0;
    let acceptedAt=null,wrong=0;
    const bc=arm==="bayes_nominal"?nominal:arm==="bayes_law"?oracle[ep.name]:null;
    for(let t=0;t<T;t++){
      if(bc&&bc.interp(t,belief)<=cfg.fallback+1e-10)break;
      visits++;
      const cat=ep.frames[t].cat,eligible=publicCert(ep,t);
      let p,query=false,nextBelief=belief,rejectBelief=belief,stopAfterReject=false,stopAfterSkip=false;
      if(bc){
        const l=bc.getLaw(t),post=bc.posterior(bc.mix(belief,l),cat,l).p,u=bc.actionValue(post,cat,t);
        p=u.q;query=eligible&&u.check>=u.skip;nextBelief=post;rejectBelief=u.reject;
        stopAfterReject=bc.interp(t+1,rejectBelief)<=cfg.fallback+1e-10;stopAfterSkip=bc.interp(t+1,nextBelief)<=cfg.fallback+1e-10;
      }else{
        if(model){const a=model.step(state,feature(cat,prev,t));state=a.h;p=a.p}
        else p=table[cat];
        if(arm==="every")query=eligible;
        else if(arm==="cadence")query=eligible&&((t+1)%param===0||t===T-1);
        else if(arm==="score")query=eligible&&cat>=param;
        else if(arm==="threshold")query=eligible&&p>=param;
        else if(arm==="current"||arm==="recurrent")query=eligible&&p>=param;
        else if(arm==="recurrent_horizon"){
          // A fixed horizon-dependent threshold; calibrated scalar offset,
          // no access to remaining hidden candidate outcomes.
          const threshold=Math.max(.05,param-.25*(t/(T-1)));
          query=eligible&&p>=threshold;
        }else if(arm==="unsafe_score"){
          if(eligible&&p>=param){ok=ep.frames[t].good;wrong=Number(!ok);acceptedAt=t;break}
        }else throw Error("unknown policy "+arm);
      }
      if(eligible)cal.push({p,y:Number(ep.frames[t].good)});
      prev=-1;
      if(query){
        checks++;
        const cert=ep.frames[t].cert;
        if(verify(ep,t,cert)){
          ok=true;acceptedAt=t;break;
        }
        prev=0;belief=rejectBelief;
        if(stopAfterReject)break;
      }else{
        if(eligible)skips++;
        belief=nextBelief;if(stopAfterSkip)break;
      }
    }
    if(ok&&arm!=="unsafe_score"&&(acceptedAt===null||!verify(ep,acceptedAt,ep.frames[acceptedAt].cert)))throw Error("uncertified stop");
    return {utility:payoff(visits,checks,ok),success:Number(ok),visits,checks,abstain:Number(!ok&&wrong===0),wrong,skips,
            brier:cal.length?mean(cal.map(v=>(v.p-v.y)**2)):0,eligible_predictions:cal.length};
  }
  function summarize(rs){return Object.fromEntries(Object.keys(rs[0]).map(k=>[k,mean(rs.map(v=>v[k]))]))}
  const devAll=Object.values(dev).flat();
  function select(arm,grid,model=null){
    const rows=grid.map(param=>({param,...summarize(devAll.map(e=>episode(e,arm,param,model)))}));
    return {chosen:rows.slice().sort((a,b)=>b.utility-a.utility||a.checks-b.checks||a.param-b.param)[0].param,rows};
  }
  function evaluate(arm,param,model=null){return Object.fromEntries(names.map(w=>[w,summarize(test[w].map(e=>episode(e,arm,param,model)))]))}
  const fixed={};
  for(const [arm,grid] of [["every",[0]],["cadence",[1,2,3,4,6,12]],["score",[1,2,3,4]],["threshold",cfg.grid],["bayes_nominal",[0]],["bayes_law",[0]]]){
    // Law-informed control is evaluation-only: no hidden law on development
    // selection is required because it has no calibrated scalar parameter.
    const chosen=arm==="bayes_law"?{chosen:0,rows:[]}:select(arm,grid);
    fixed[arm]={selection:chosen,evals:evaluate(arm,chosen.chosen)};
  }
  const fits=[];
  for(const seed of cfg.seeds)for(const kind of ["current","recurrent"]){
    const model=rnn(seed,kind),r=rng(seed+70000),loss=[];
    for(let epoch=0;epoch<cfg.epochs;epoch++){
      const ids=training.map((_,i)=>i);
      for(let i=ids.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}
      loss.push(mean(ids.map(i=>model.fit(training[i]))));
    }
    const variants=kind==="recurrent"?["recurrent","recurrent_horizon"]:["current"];
    fits.push({seed,kind,parameters:model.P,updates:model.updates(),loss:[loss[0],loss.at(-1)],weights:model.weights(),variants:Object.fromEntries(variants.map(arm=>{
      const selection=select(arm,cfg.grid,model);
      return [arm,{selection,evals:evaluate(arm,selection.chosen,model)}];
    }))});
  }
  const avgWorld=e=>mean(Object.values(e).map(v=>v.utility));
  const summarizeArms={...Object.fromEntries(Object.entries(fixed).map(([arm,v])=>[arm,v.evals]))};
  for(const arm of ["current","recurrent","recurrent_horizon"]){
    const a=fits.filter(f=>f.variants[arm]);
    summarizeArms[arm]=Object.fromEntries(names.map(w=>[w,summarize(a.map(f=>f.variants[arm].evals[w]))]));
  }
  const summary=Object.fromEntries(Object.entries(summarizeArms).map(([arm,evals])=>[arm,{...summarize(Object.values(evals)),worst_utility:Math.min(...Object.values(evals).map(v=>v.utility)),evals}]));
  const pairs=cfg.seeds.map(seed=>{
    const a=fits.find(f=>f.seed===seed&&f.kind==="recurrent"),b=fits.find(f=>f.seed===seed&&f.kind==="current");
    return {seed,recurrent_minus_current:avgWorld(a.variants.recurrent.evals)-avgWorld(b.variants.current.evals),horizon_minus_threshold:avgWorld(a.variants.recurrent_horizon.evals)-avgWorld(fixed.threshold.evals),horizon_minus_every:avgWorld(a.variants.recurrent_horizon.evals)-avgWorld(fixed.every.evals)};
  });
  const checks={distinct_roots:true,certificate_tamper_checks:certificateTests,zero_wrong_acceptances:Object.values(summary).every(v=>v.wrong===0),matched_parameter_count:new Set(fits.map(f=>f.parameters)).size===1,matched_training_updates:new Set(fits.map(f=>f.updates)).size===1,finite:fits.every(f=>f.loss.every(Number.isFinite)),loss_decreased:fits.every(f=>f.loss[1]<f.loss[0])};
  if(Object.entries(checks).some(([k,v])=>k!=="certificate_tamper_checks"&&!v)||certificateTests===0)throw Error(JSON.stringify(checks));
  return {campaign:"CSM-14",cfg,scope:"bounded exogenous search stream with exact arithmetic witness checks; learned recurrent verifier-success forecast, no native transformer or BPD in this opportunity qualification; all costs symbolic, no hardware timing; public development laws, roots distinct, seeds share cohorts; no external actions",laws,devLaws,root_counts:{train:train.length,dev:devAll.length,test:Object.values(test).flat().length},table,checks,summary,pairs,fixed,fits};
}
console.log(JSON.stringify(csm14(),null,2));
