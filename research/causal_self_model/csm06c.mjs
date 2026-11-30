// CSM-06C: robust development objective after CSM-06B transfer failure. Node 18+.
function csm06c(){
  const cfg={actors:3,H:3,X:16,T:24,trainRoots:144,evalRoots:64,epochs:6,seeds:[353,359,367,373],metaSeeds:[],lr:.004,fallback:.76,decay:.90,auditRate:.38,curriculumRounds:36,pool:6,selected:1,stepSize:.08,temperature:.12,devRoots:36,metaTrials:0};
  const {actors:A,H,X,T}=cfg;
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const sig=x=>1/(1+Math.exp(-x)),clip=x=>Math.min(1-1e-9,Math.max(1e-9,x)),nll=(p,y)=>-Math.log(clip(y?p:1-p));
  const laws={
    independent:{kind:"ind",haz:.09,err:0,probe:[.82,.75,.69],sign:[1,1,1]},
    strong:{kind:"coupled",haz:.12,err:.05,probe:[.77,.85,.83],sign:[1,1,1]},
    weak:{kind:"coupled",haz:.075,err:.35,probe:[.72,.78,.87],sign:[1,1,1]},
    signed:{kind:"coupled",haz:.13,err:.17,probe:[.81,.71,.92],sign:[1,-1,-1]},
    stale:{kind:"coupled",haz:.115,err:.19,probe:[.42,.62,.20],sign:[1,1,-1]},
    shift:{kind:"shift",haz:.14,err:.25,probe:[.78,.48,.28],sign:[1,-1,1]}
  };
  const devLaws={
    independent:{kind:"ind",haz:.07,err:0,probe:[.79,.82,.76],sign:[1,1,1]},
    strong:{kind:"coupled",haz:.09,err:.09,probe:[.82,.79,.85],sign:[1,1,1]},
    weak:{kind:"coupled",haz:.09,err:.27,probe:[.81,.79,.82],sign:[1,1,1]},
    signed:{kind:"coupled",haz:.10,err:.13,probe:[.81,.79,.85],sign:[1,-1,1]},
    stale:{kind:"coupled",haz:.09,err:.12,probe:[.51,.63,.25],sign:[1,-1,1]},
    shift:{kind:"shift",haz:.10,err:.20,probe:[.80,.55,.31],sign:[1,1,-1]}
  };
  function make(seed,count,world){
    const r=rng(seed),bit=()=>Number(r()<.5),pick=n=>Math.floor(r()*n),flip=(v,p)=>r()<p?1-v:v;
    return Array.from({length:count},(_,i)=>{
      let law;
      if(world==="train"){
        const kind=i%4===0?"ind":"coupled";
        law={kind,haz:.04+.11*r(),err:.04+.20*r(),probe:Array.from({length:A},()=>.60+.32*r()),sign:Array.from({length:A},(_,a)=>a===0?1:r()<.30?-1:1)};
        if(i%5===0)law.probe[pick(A)]=.16+.30*r();
      }else law=world.startsWith("dev:")?devLaws[world.slice(4)]:laws[world];
      let g=bit(),z=Array.from({length:A},bit),previous=null;
      const self=pick(A),frames=[];
      for(let t=0;t<T;t++){
        const kind=law.kind==="shift"?(t<T/2?"ind":"coupled"):law.kind;
        const signs=law.sign;
        g=flip(g,law.haz);
        z=kind==="coupled"?Array.from({length:A},(_,a)=>flip(signs[a]===1?g:1-g,law.err)):z.map(v=>flip(v,law.haz));
        const di=pick(A),obs=2*flip(z[di],1-law.probe[di])-1;
        const audited=previous&&previous.audit?previous.y.slice():null;
        // Only previous-time verified outcomes enter the prediction input.
        frames.push({di,obs,audited,previousDi:previous?previous.di:-1,previousObs:previous?previous.obs:0,y:z.slice(),self});
        previous={di,obs,y:z.slice(),audit:r()<cfg.auditRate};
      }
      return {id:seed+":"+i,world,frames};
    });
  }
  const train=make(169101,cfg.trainRoots,"train");
  const tests=Object.fromEntries(Object.keys(laws).map((w,i)=>[w,make(181001+1000*i,cfg.evalRoots,w)]));
  const candidates=[...make(171101,192,"train"),...Object.keys(devLaws).flatMap((w,i)=>make(172101+i*100,16,"dev:"+w))];
  const metaCandidates=[],metaDev=[],predictiveAudit=[];
  const selectionDev=make(173101,cfg.devRoots,"train");
  const diverse=Object.keys(devLaws).map((w,i)=>make(175101+i*100,6,"dev:"+w));
  const observable=e=>JSON.stringify(e.frames.map(f=>[f.di,f.obs,f.audited,f.previousDi,f.previousObs,f.self]));
  const seen=new Set();
  for(const ep of [...train,...candidates,...metaCandidates,...metaDev,...selectionDev,...predictiveAudit,...diverse.flat(),...Object.values(tests).flat()]){const k=observable(ep);if(seen.has(k))throw Error("observed history overlap");seen.add(k)}
  function prepare(ep){
    const pairSum=Array.from({length:A},()=>Array(A).fill(0)),pairN=Array.from({length:A},()=>Array(A).fill(0));
    const relSum=Array(A).fill(0),relN=Array(A).fill(0);
    const seq=Array.from({length:A},()=>[]),labels=Array.from({length:A},()=>[]);
    for(const f of ep.frames){
      for(let a=0;a<A;a++){
        relSum[a]*=cfg.decay;relN[a]*=cfg.decay;
        for(let b=0;b<A;b++){pairSum[a][b]*=cfg.decay;pairN[a][b]*=cfg.decay}
      }
      if(f.audited){
        for(let a=0;a<A;a++)for(let b=0;b<A;b++)if(a!==b){pairSum[a][b]+=(2*f.audited[a]-1)*(2*f.audited[b]-1);pairN[a][b]++}
        const a=f.previousDi;relSum[a]+=(2*f.audited[a]-1)*f.previousObs;relN[a]++;
      }
      for(let a=0;a<A;a++){
        const order=Array.from({length:A},(_,i)=>(a+i)%A),x=[];
        for(const b of order)x.push(f.di===b?f.obs:0,f.audited?2*f.audited[b]-1:0);
        for(const b of order.slice(1))x.push(pairSum[a][b]/(pairN[a][b]+1),pairN[a][b]/(pairN[a][b]+1));
        for(const b of order)x.push(relSum[b]/(relN[b]+1),relN[b]/(relN[b]+1));
        seq[a].push(x);labels[a].push(f.y[a]);
      }
    }
    return {id:ep.id,world:ep.world,self:ep.frames[0].self,seq,labels};
  }
  const D=train.map(prepare),C=candidates.map(prepare),M=metaCandidates.map(prepare),MD=metaDev.map(prepare),SD=selectionDev.map(prepare),PA=predictiveAudit.map(prepare),DD=diverse.map(g=>g.map(prepare)),E=Object.fromEntries(Object.entries(tests).map(([w,e])=>[w,e.map(prepare)]));
  const at={W:0,R:H*X,b:H*X+H*H,G:H*X+H*H+H,g:2*H*X+H*H+H,V:2*H*X+H*H+2*H};at.c=at.V+H;at.a=at.c+1;
  const P=at.a+6;
  function makeModel(seed,arm,initial){
    const r=rng(seed),p=initial?Float64Array.from(initial):new Float64Array(P),m=new Float64Array(P),v=new Float64Array(P);
    if(!initial){
      for(let k=0;k<at.c;k++){if(k>=at.b&&k<at.G||k>=at.g&&k<at.V)continue;p[k]=(2*r()-1)*Math.sqrt(6/(H+X))}
      for(let j=0;j<H;j++)p[at.g+j]=.4;
      if(arm!=="raw"){p[at.a]=.35;p[at.a+1]=1;p[at.a+3]=.5;p[at.a+4]=1}
    }
    let updates=0,forwards=0,backwards=0;
    function transform(raw,edit){
      const x=raw.slice(),sg=[1,1,1],dg=[1,1,1],sf=[null,null,null],df=[null,null,null];
      if(arm==="raw"){
        if(edit==="no_peer")for(let i=2;i<6;i++)x[i]=0;
        return {x,sg,dg,sf,df,skip:[x[0],x[1],x[2]*x[6],x[4]*x[8],x[0]*x[10],x[2]*x[12]+x[4]*x[14]]};
      }
      for(let a=0;a<A;a++){
        if(a){
          const j=arm==="misbound"?3-a:a;
          sf[a]=[1,raw[4+2*j],raw[5+2*j]];
          sg[a]=Math.tanh(p[at.a]*sf[a][0]+p[at.a+1]*sf[a][1]+p[at.a+2]*sf[a][2]);
          if(edit==="no_peer")sg[a]=0;
        }
        const j=arm==="misbound"?(a+1)%A:a;
        df[a]=[1,raw[10+2*j],raw[11+2*j]];
        dg[a]=Math.tanh(p[at.a+3]+p[at.a+4]*df[a][1]+p[at.a+5]*df[a][2]);
        x[2*a]=raw[2*a]*sg[a]*dg[a];
        x[2*a+1]=raw[2*a+1]*sg[a];
      }
      return {x,sg,dg,sf,df};
    }
    function forward(xs,edit=null){
      forwards++;
      const hs=[new Float64Array(H)],cs=[],us=[],ps=[],tr=[];
      for(const raw of xs){
        const t=transform(raw,edit),x=t.x,prev=hs.at(-1),h=new Float64Array(H),c=new Float64Array(H),u=new Float64Array(H);
        for(let j=0;j<H;j++){
          let z=p[at.b+j],g=p[at.g+j];
          for(let k=0;k<X;k++){z+=p[j*X+k]*x[k];g+=p[at.G+j*X+k]*x[k]}
          for(let k=0;k<H;k++)z+=p[at.R+j*H+k]*prev[k];
          c[j]=Math.tanh(z);u[j]=sig(g);h[j]=u[j]*prev[j]+(1-u[j])*c[j];
        }
        let z=p[at.c];for(let j=0;j<H;j++)z+=p[at.V+j]*h[j];
        if(arm==="raw")for(let k=0;k<6;k++)z+=p[at.a+k]*t.skip[k];
        hs.push(h);cs.push(c);us.push(u);ps.push(sig(z));tr.push(t);
      }
      return {hs,cs,us,ps,tr};
    }
    function accumulate(xs,ys,g,objective="nll"){
      backwards++;
      const {hs,cs,us,ps,tr}=forward(xs);
      let dh=new Float64Array(H),loss=0;
      for(let t=xs.length-1;t>=0;t--){
        const raw=xs[t],q=tr[t],x=q.x,h=hs[t+1],prev=hs[t],c=cs[t],u=us[t],next=new Float64Array(H),dx=new Float64Array(X);
        const sv=softValue(ps[t],ys[t]);
        const d=objective==="utility"?-sv.derivative/T:(ps[t]-ys[t])/T;
        loss+=(objective==="utility"?-sv.value:nll(ps[t],ys[t]))/T;
        g[at.c]+=d;
        for(let j=0;j<H;j++){g[at.V+j]+=d*h[j];dh[j]+=d*p[at.V+j]}
        if(arm==="raw")for(let k=0;k<6;k++)g[at.a+k]+=d*q.skip[k];
        for(let j=0;j<H;j++){
          const dc=dh[j]*(1-u[j])*(1-c[j]*c[j]),du=dh[j]*(prev[j]-c[j])*u[j]*(1-u[j]);
          g[at.b+j]+=dc;g[at.g+j]+=du;next[j]+=dh[j]*u[j];
          for(let k=0;k<X;k++){
            g[j*X+k]+=dc*x[k];g[at.G+j*X+k]+=du*x[k];
            dx[k]+=dc*p[j*X+k]+du*p[at.G+j*X+k];
          }
          for(let k=0;k<H;k++){g[at.R+j*H+k]+=dc*prev[k];next[k]+=dc*p[at.R+j*H+k]}
        }
        if(arm!=="raw")for(let a=0;a<A;a++){
          if(a){
            const dsg=(dx[2*a]*raw[2*a]*q.dg[a]+dx[2*a+1]*raw[2*a+1])*(1-q.sg[a]**2);
            for(let k=0;k<3;k++)g[at.a+k]+=dsg*q.sf[a][k];
          }
          const ddg=dx[2*a]*raw[2*a]*q.sg[a]*(1-q.dg[a]**2);
          for(let k=0;k<3;k++)g[at.a+3+k]+=ddg*q.df[a][k];
        }
        dh=next;
      }
      return loss;
    }
    function fit(ep){
      const g=new Float64Array(P);let loss=0;
      for(let a=0;a<A;a++)loss+=accumulate(ep.seq[a],ep.labels[a],g)/A;
      updates++;
      const b1=1-.9**updates,b2=1-.999**updates;
      for(let k=0;k<P;k++){const d=Math.max(-1,Math.min(1,g[k]/A));m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d;p[k]-=cfg.lr*(m[k]/b1)/(Math.sqrt(v[k]/b2)+1e-8)}
      return loss;
    }
    function inspect(ep,edit=null){
      const {ps,tr}=forward(ep.seq[ep.self],edit),ys=ep.labels[ep.self];
      return {loss:mean(ps.map((v,i)=>nll(v,ys[i]))),pred:ps,tr};
    }
    function gradEpisode(ep,objective="nll",all=true){
      const g=new Float64Array(P);let loss=0;
      const actors=all?Array.from({length:A},(_,a)=>a):[ep.self];
      for(const a of actors)loss+=accumulate(ep.seq[a],ep.labels[a],g,objective)/actors.length;
      return {g:Array.from(g,v=>v/actors.length),loss};
    }
    function apply(g){
      const norm=Math.sqrt(g.reduce((s,v)=>s+v*v,0)),scale=Math.min(1,1/Math.max(norm,1e-12));
      for(let k=0;k<P;k++)p[k]-=cfg.stepSize*scale*g[k];
      updates++;
    }
    return {fit,inspect,gradEpisode,apply,weights:()=>Array.from(p),cost:()=>({updates,forwards,backwards}),gradCheck(ep){
      const a=ep.self,g=new Float64Array(P);accumulate(ep.seq[a],ep.labels[a],g);
      const checks=[];
      for(const k of [0,at.R,at.G,at.V,at.a,at.a+1,at.a+3,at.a+4]){
        const old=p[k],eps=1e-5;p[k]=old+eps;const plus=inspect(ep).loss;p[k]=old-eps;const minus=inspect(ep).loss;p[k]=old;
        const num=(plus-minus)/(2*eps);checks.push(Math.abs(num-g[k]));
      }
      return Math.max(...checks);
    }};
  }
  const choose=p=>p>=cfg.fallback?1:1-p>=cfg.fallback?0:2;
  function evaluate(model,eps){
    const rows=eps.map(e=>{
      const base=model.inspect(e),no=model.inspect(e,"no_peer"),y=e.labels[e.self],ts=[];
      for(let t=0;t<T;t++){
        const p=base.pred[t],a=choose(p);
        ts.push({utility:a===2?cfg.fallback:Number(a===y[t]),brier:(p-y[t])**2,accuracy:Number(Number(p>=.5)===y[t]),peer_effect:Math.abs(p-no.pred[t]),peer_action_change:Number(a!==choose(no.pred[t])),relation:mean(base.tr[t].sg.slice(1).map(Math.abs)),diagnostic:mean(base.tr[t].dg.map(Math.abs))});
      }
      const out=Object.fromEntries(Object.keys(ts[0]).map(k=>[k,mean(ts.map(v=>v[k]))]));
      out.post_utility=mean(ts.slice(T/2).map(v=>v.utility));return out;
    });
    return Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(v=>v[k]))]));
  }
  function trainModel(m,data,epochs,seed){
    const r=rng(seed);let losses=[];
    for(let epoch=0;epoch<epochs;epoch++){
      const ids=data.map((_,i)=>i);for(let i=ids.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}
      losses.push(mean(ids.map(i=>m.fit(data[i]))));
    }
    return losses;
  }
  // Smooth external reward under a finite policy over two specialists and fallback.
  // The target is expected verifier utility of that policy, not a self-score.
  function softValue(p,y){
    const scores=[1-p,p,cfg.fallback],reward=[1-y,y,cfg.fallback],slope=[-1,1,0],max=Math.max(...scores);
    const w=scores.map(v=>Math.exp((v-max)/cfg.temperature)),z=w.reduce((a,b)=>a+b,0),pi=w.map(v=>v/z);
    const value=pi.reduce((s,v,i)=>s+v*reward[i],0);
    const derivative=pi.reduce((s,v,i)=>s+v*(reward[i]-value)*slope[i],0)*p*(1-p)/cfg.temperature;
    return {value,derivative};
  }
  function smoothUtility(m,data){
    return mean(data.map(e=>{const pred=m.inspect(e).pred;return mean(pred.map((v,i)=>softValue(v,e.labels[e.self][i]).value))}));
  }
  function smoothGrad(m,data){
    const g=new Float64Array(P);let loss=0;
    for(const e of data){
      const q=m.gradEpisode(e,"utility",false);loss+=q.loss/data.length;
      for(let k=0;k<P;k++)g[k]+=q.g[k]/data.length;
    }
    return {g:Array.from(g),value:-loss};
  }
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  function features(m,e,dg){
    const q=m.gradEpisode(e),clean=m.inspect(e),cut=m.inspect(e,"no_peer"),norm=Math.sqrt(dot(q.g,q.g));
    const align=cfg.stepSize*Math.min(1,1/Math.max(norm,1e-12))*dot(q.g,dg);
    // Baseline covariates include task loss, gradient norm, first-order utility
    // alignment, and average predictive uncertainty. Additional causal features
    // compare matched clean and peer-evidence removal rollouts.
    const uncertainty=mean(clean.pred.map(p=>p*(1-p)));
    const effect=cut.loss-clean.loss,displacement=mean(clean.pred.map((p,i)=>Math.abs(p-cut.pred[i])));
    return {g:q.g,x:[q.loss,norm,align,uncertainty,effect,displacement]};
  }
  function trial(m,e,dev,grad){
    const q=features(m,e,grad.g),fork=makeModel(0,"soft",m.weights());
    fork.apply(q.g);
    const target=smoothUtility(fork,dev)-grad.value;
    return {x:q.x,target,cost:fork.cost()};
  }
  const arms=["no_update","uniform","loss","nominal_alignment","diverse_mean","worst_two","maximin","uniform_reinvest"],fits=[];
  const groupNames=Object.keys(devLaws);
  const sumMetric=(m,groups)=>mean(groups.map(g=>smoothUtility(m,g)));
  const mixGrad=gs=>gs[0].g.map((_,k)=>mean(gs.map(g=>g.g[k])));
  const predict=(candidate,g)=>cfg.stepSize*Math.min(1,1/Math.max(1e-12,Math.sqrt(dot(candidate.g,candidate.g))))*dot(candidate.g,g);
  for(const seed of cfg.seeds){
    const warm=makeModel(seed,"soft");trainModel(warm,D,cfg.epochs,seed+20000);
    const initial=warm.weights(),r=rng(seed+40000);
    const pools=Array.from({length:cfg.curriculumRounds},()=>{
      const set=new Set();while(set.size<cfg.pool)set.add(Math.floor(r()*C.length));
      const ids=[...set],perm=ids.map((_,i)=>i);
      for(let i=perm.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]]}
      return {ids,perm};
    });
    for(const arm of arms){
      const m=makeModel(seed,"soft",initial),chosen=[];
      if(arm==="uniform_reinvest"){
        const rr=rng(seed+50000),steps=Math.floor((cfg.pool*A+SD.length)/A);
        for(let round=0;round<pools.length;round++)for(let s=0;s<steps;s++){
          const e=C[Math.floor(rr()*C.length)];m.apply(m.gradEpisode(e).g);chosen.push(e.id);
        }
      }else if(arm!=="no_update"){
        for(const {ids,perm} of pools){
          const isNominal=arm==="nominal_alignment";
          // Exactly 36 development-sequence gradients for every selector.
          const gs=isNominal?[smoothGrad(m,SD)]:DD.map(d=>smoothGrad(m,d));
          const worst=gs.slice().sort((a,b)=>a.value-b.value).slice(0,Math.min(2,gs.length));
          const base=gs.length===1?gs[0].g:mixGrad(gs);
          const q=ids.map(i=>features(m,C[i],base));
          const scores=q.map((v,k)=>{
            if(arm==="uniform")return -perm.indexOf(k);
            if(arm==="loss")return v.x[0];
            if(arm==="nominal_alignment"||arm==="diverse_mean")return v.x[2];
            if(arm==="worst_two")return predict(v,mixGrad(worst));
            return Math.min(...gs.map(g=>predict(v,g.g)));
          });
          const best=scores.map((_,k)=>k).sort((a,b)=>scores[b]-scores[a]||a-b)[0];
          m.apply(q[best].g);chosen.push(C[ids[best]].id);
        }
      }
      const cost=m.cost();
      const evals=Object.fromEntries(Object.entries(E).map(([w,eps])=>[w,{...evaluate(m,eps),soft_utility:smoothUtility(m,eps)}]));
      fits.push({seed,arm,cost,chosen:chosen.length,unique_roots:new Set(chosen).size,
        nominal_dev:smoothUtility(m,SD),diverse_dev:sumMetric(m,DD),dev_by_group:Object.fromEntries(groupNames.map((w,i)=>[w,smoothUtility(m,DD[i])])),
        evals,weights:m.weights()});
    }
  }
  const macro=f=>mean(Object.values(f.evals).map(v=>v.utility));
  const worst=f=>Math.min(...Object.values(f.evals).map(v=>v.utility));
  const summary=Object.fromEntries(arms.map(arm=>{
    const rr=fits.filter(f=>f.arm===arm);
    return [arm,{hard_utility:mean(rr.map(macro)),worst_world_utility:mean(rr.map(worst)),soft_utility:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.soft_utility)))),brier:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.brier)))),nominal_dev:mean(rr.map(f=>f.nominal_dev)),diverse_dev:mean(rr.map(f=>f.diverse_dev)),cost:rr[0].cost,per_world:Object.fromEntries(Object.keys(E).map(w=>[w,mean(rr.map(f=>f.evals[w].utility))]))}];
  }));
  const pairs=cfg.seeds.map(seed=>{
    const a=fits.find(f=>f.seed===seed&&f.arm==="no_update");
    return {seed,delta:Object.fromEntries(arms.filter(x=>x!=="no_update").map(arm=>{const b=fits.find(f=>f.seed===seed&&f.arm===arm);return [arm,{macro:macro(b)-macro(a),worst:worst(b)-worst(a),diverse_dev:b.diverse_dev-a.diverse_dev}]}))};
  });
  const equal=fits.filter(f=>!["no_update","uniform_reinvest"].includes(f.arm));
  const checks={same_updates:new Set(equal.map(f=>f.cost.updates)).size===1,same_forwards:new Set(equal.map(f=>f.cost.forwards)).size===1,same_backwards:new Set(equal.map(f=>f.cost.backwards)).size===1,reinvest_backward_equal:fits.filter(f=>f.arm==="uniform_reinvest").every(f=>f.cost.backwards===equal[0].cost.backwards),reinvest_forward_bounded:fits.filter(f=>f.arm==="uniform_reinvest").every(f=>f.cost.forwards<=equal[0].cost.forwards),disjoint_observable_histories:true,dev_laws_distinct:Object.keys(laws).every(w=>JSON.stringify(laws[w])!==JSON.stringify(devLaws[w])),finite:fits.every(f=>Object.values(f.evals).every(v=>Number.isFinite(v.utility)))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-06C",scope:"new public synthetic development experiment after CSM-06B failure; expanded human-specified candidate and calibration law coverage; same counted sequence passes, not equal wall-clock; no native BPD, no learned gain predictor, no autonomous mutation; final laws and roots differ from development and from CSM-06B",cfg,devLaws,laws,checks,summary,pairs,fits};
}
console.log(JSON.stringify(csm06c(),null,2));
