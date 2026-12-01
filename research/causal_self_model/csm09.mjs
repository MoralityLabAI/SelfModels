// CSM-09 / CSM-06A: signed soft gating and matched curriculum; Node 18+.
function csm09(mode="architecture"){
  const cfg={actors:3,H:3,X:16,T:24,trainRoots:192,evalRoots:96,epochs:14,seeds:[251,257,263,269],lr:.004,fallback:.76,decay:.90,auditRate:.38,curriculumRounds:48,pool:8,selected:4};
  const {actors:A,H,X,T}=cfg;
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const sig=x=>1/(1+Math.exp(-x)),clip=x=>Math.min(1-1e-9,Math.max(1e-9,x)),nll=(p,y)=>-Math.log(clip(y?p:1-p));
  const laws={
    independent:{kind:"ind",haz:.06,err:0,probe:[.84,.84,.84],sign:[1,1,1]},
    strong:{kind:"coupled",haz:.08,err:.07,probe:[.84,.84,.84],sign:[1,1,1]},
    weak:{kind:"coupled",haz:.08,err:.29,probe:[.84,.84,.84],sign:[1,1,1]},
    signed:{kind:"coupled",haz:.09,err:.10,probe:[.84,.84,.84],sign:[1,-1,1]},
    stale:{kind:"coupled",haz:.08,err:.11,probe:[.53,.64,.22],sign:[1,-1,1]},
    shift:{kind:"shift",haz:.10,err:.18,probe:[.86,.56,.21],sign:[1,1,-1]}
  };
  function make(seed,count,world){
    const r=rng(seed),bit=()=>Number(r()<.5),pick=n=>Math.floor(r()*n),flip=(v,p)=>r()<p?1-v:v;
    return Array.from({length:count},(_,i)=>{
      let law;
      if(world==="train"){
        const kind=i%4===0?"ind":"coupled";
        law={kind,haz:.04+.11*r(),err:.04+.20*r(),probe:Array.from({length:A},()=>.60+.32*r()),sign:Array.from({length:A},(_,a)=>a===0?1:r()<.30?-1:1)};
        if(i%5===0)law.probe[pick(A)]=.16+.30*r();
      }else law=laws[world];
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
  const train=make(99101,cfg.trainRoots,"train");
  const tests=Object.fromEntries(Object.keys(laws).map((w,i)=>[w,make(101001+1000*i,cfg.evalRoots,w)]));
  const candidates=make(111101,384,"train");
  const observable=e=>JSON.stringify(e.frames.map(f=>[f.di,f.obs,f.audited,f.previousDi,f.previousObs,f.self]));
  const seen=new Set();
  for(const ep of [...train,...candidates,...Object.values(tests).flat()]){const k=observable(ep);if(seen.has(k))throw Error("observed history overlap");seen.add(k)}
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
  const D=train.map(prepare),C=candidates.map(prepare),E=Object.fromEntries(Object.entries(tests).map(([w,e])=>[w,e.map(prepare)]));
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
    function accumulate(xs,ys,g){
      backwards++;
      const {hs,cs,us,ps,tr}=forward(xs);
      let dh=new Float64Array(H),loss=0;
      for(let t=xs.length-1;t>=0;t--){
        const raw=xs[t],q=tr[t],x=q.x,h=hs[t+1],prev=hs[t],c=cs[t],u=us[t],next=new Float64Array(H),dx=new Float64Array(X);
        const d=(ps[t]-ys[t])/T;loss+=nll(ps[t],ys[t])/T;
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
    return {fit,inspect,weights:()=>Array.from(p),cost:()=>({updates,forwards,backwards}),gradCheck(ep){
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
  const arms=["raw","soft","misbound"],fits=[];
  if(mode==="architecture"){
    for(const seed of cfg.seeds)for(const arm of arms){
      const model=makeModel(seed,arm),gradError=model.gradCheck(D[0]);
      if(gradError>1e-6)throw Error("gradient check "+gradError);
      const loss=trainModel(model,D,cfg.epochs,seed+10000);
      const trainCost=model.cost(),evals=Object.fromEntries(Object.entries(E).map(([w,eps])=>[w,evaluate(model,eps)]));
      fits.push({seed,arm,parameters:P,state_coordinates:A*H,gate_weights:model.weights().slice(at.a),weights:model.weights(),gradient_error:gradError,loss:[loss[0],loss.at(-1)],trainCost,evals});
    }
    const summary=Object.fromEntries(arms.map(a=>{
      const rr=fits.filter(f=>f.arm===a);
      return [a,Object.fromEntries(Object.keys(E).map(w=>[w,Object.fromEntries(Object.keys(rr[0].evals[w]).map(k=>[k,mean(rr.map(f=>f.evals[w][k]))]))]))];
    }));
    const checks={disjoint_observable_histories:true,parameters_equal:fits.every(f=>f.parameters===P),all_gradient_checks:fits.every(f=>f.gradient_error<1e-6),loss_decreased:fits.every(f=>f.loss[1]<f.loss[0]),matched_updates:new Set(fits.map(f=>f.trainCost.updates)).size===1};
    if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
    return {campaign:"CSM-09",scope:"public synthetic exogenous logged histories; learned signed relation and diagnostic gates; no hidden regime tag, no native BPD, matched allocated parameters and updates but distinct operations and effective capacity; rolling audit statistics additional to recurrent state",cfg,laws,checks,parameters:P,state_coordinates:A*H,summary,fits};
  }
  if(mode!=="curriculum")throw Error("unknown mode");
  const choices=["uniform","loss","mechanistic","shuffled"];
  for(const seed of cfg.seeds){
    const warm=makeModel(seed,"soft");trainModel(warm,D,7,seed+10000);
    const initial=warm.weights(),r=rng(seed+22000);
    const pools=Array.from({length:cfg.curriculumRounds},()=>{
      const set=new Set();while(set.size<cfg.pool)set.add(Math.floor(r()*C.length));
      const indices=[...set],perm=indices.map((_,i)=>i);
      for(let i=perm.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]]}
      return {indices,perm};
    });
    for(const arm of choices){
      const m=makeModel(seed,"soft",initial),effects=[];
      for(const {indices,perm} of pools){
        const scores=indices.map(i=>{
          const base=m.inspect(C[i]).loss,altered=m.inspect(C[i],"no_peer").loss;
          return {base,effect:Math.max(0,altered-base)};
        });
        const score=scores.map((v,i)=>arm==="uniform"?-perm.indexOf(i):arm==="loss"?v.base:v.base+.5*(arm==="mechanistic"?v.effect:scores[perm[i]].effect));
        const selected=score.map((_,i)=>i).sort((a,b)=>score[b]-score[a]||a-b).slice(0,cfg.selected);
        effects.push(...selected.map(i=>scores[i].effect));for(const i of selected)m.fit(C[indices[i]]);
      }
      const cost=m.cost(),evals=Object.fromEntries(Object.entries(E).map(([w,eps])=>[w,evaluate(m,eps)]));
      fits.push({seed,arm,cost,mean_selected_effect:mean(effects),evals});
    }
  }
  const summary=Object.fromEntries(choices.map(a=>{
    const rr=fits.filter(f=>f.arm===a);
    return [a,{utility:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.utility)))),brier:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.brier)))),selected_effect:mean(rr.map(f=>f.mean_selected_effect)),per_world:Object.fromEntries(Object.keys(E).map(w=>[w,mean(rr.map(f=>f.evals[w].utility))]))}];
  }));
  const checks={matched_updates:new Set(fits.map(f=>f.cost.updates)).size===1,matched_forward_calls:new Set(fits.map(f=>f.cost.forwards)).size===1,matched_backward_calls:new Set(fits.map(f=>f.cost.backwards)).size===1,disjoint_observable_histories:true};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-06A",scope:"actual synthetic supervised continuation using matched root pools, verifier loss and finite removal of peer evidence as a mechanistic proxy; no native BPD basis; all arms incur diagnostics equally; no cheaper-arm reinvestment, public holdout, no independent confirmation",cfg,checks,summary,fits};
}
console.log(JSON.stringify(csm09(process.argv[2]||'architecture'),null,2));
