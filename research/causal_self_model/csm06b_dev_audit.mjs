// Replays stored final weights against fixed development cohorts. Node 18+.
import {readFileSync} from "node:fs";
function csm06b(mode="all", metaInput=null){
  const cfg={actors:3,H:3,X:16,T:24,trainRoots:144,evalRoots:64,epochs:6,seeds:[331,337,347,349],metaSeeds:[311,313,317],lr:.004,fallback:.76,decay:.90,auditRate:.38,curriculumRounds:48,pool:6,selected:1,stepSize:.08,temperature:.12,devRoots:12,metaTrials:24};
  const {actors:A,H,X,T}=cfg;
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const sig=x=>1/(1+Math.exp(-x)),clip=x=>Math.min(1-1e-9,Math.max(1e-9,x)),nll=(p,y)=>-Math.log(clip(y?p:1-p));
  const laws={
    independent:{kind:"ind",haz:.10,err:0,probe:[.78,.88,.66],sign:[1,1,1]},
    strong:{kind:"coupled",haz:.11,err:.06,probe:[.75,.89,.79],sign:[1,1,1]},
    weak:{kind:"coupled",haz:.07,err:.33,probe:[.79,.73,.90],sign:[1,1,1]},
    signed:{kind:"coupled",haz:.12,err:.14,probe:[.86,.72,.90],sign:[1,1,-1]},
    stale:{kind:"coupled",haz:.10,err:.16,probe:[.46,.58,.18],sign:[1,-1,1]},
    shift:{kind:"shift",haz:.12,err:.23,probe:[.74,.44,.26],sign:[1,-1,-1]}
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
  const train=make(129101,cfg.trainRoots,"train");
  const tests=Object.fromEntries(Object.keys(laws).map((w,i)=>[w,make(151001+1000*i,cfg.evalRoots,w)]));
  const candidates=make(131101,256,"train");
  const metaCandidates=make(132101,144,"train");
  const metaDev=make(133101,cfg.devRoots,"train");
  const selectionDev=make(134101,cfg.devRoots,"train");
  const predictiveAudit=make(135101,16,"train");
  const observable=e=>JSON.stringify(e.frames.map(f=>[f.di,f.obs,f.audited,f.previousDi,f.previousObs,f.self]));
  const seen=new Set();
  for(const ep of [...train,...candidates,...metaCandidates,...metaDev,...selectionDev,...predictiveAudit,...Object.values(tests).flat()]){const k=observable(ep);if(seen.has(k))throw Error("observed history overlap");seen.add(k)}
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
  const D=train.map(prepare),C=candidates.map(prepare),M=metaCandidates.map(prepare),MD=metaDev.map(prepare),SD=selectionDev.map(prepare),PA=predictiveAudit.map(prepare),E=Object.fromEntries(Object.entries(tests).map(([w,e])=>[w,e.map(prepare)]));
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
  function regress(rows,indices,shuffled=false){
    const X=rows.map(r=>indices.map(i=>r.x[i]));
    const mu=indices.map((_,j)=>mean(X.map(x=>x[j])));
    const sd=indices.map((_,j)=>Math.max(1e-8,Math.sqrt(mean(X.map(x=>(x[j]-mu[j])**2)))));
    const ym=mean(rows.map(r=>r.target)),ys=Math.max(1e-8,Math.sqrt(mean(rows.map(r=>(r.target-ym)**2))));
    const vectors=X.map(x=>[1,...x.map((v,j)=>(v-mu[j])/sd[j])]),w=Array(indices.length+1).fill(0);
    // deterministic ridge fit by full-batch gradient descent in standardized space.
    for(let step=0;step<300;step++){
      const g=w.map(()=>0);
      for(let i=0;i<rows.length;i++){
        const err=dot(w,vectors[i])-(rows[i].target-ym)/ys;
        for(let j=0;j<w.length;j++)g[j]+=err*vectors[i][j]/rows.length;
      }
      for(let j=0;j<w.length;j++)w[j]-=.035*(g[j]+(j?.08*w[j]:0));
    }
    return {indices,mu,sd,ym,ys,w};
  }
  function forecast(reg,x){return reg.ym+reg.ys*dot(reg.w,[1,...reg.indices.map((i,j)=>(x[i]-reg.mu[j])/reg.sd[j])])}
  function metrics(y,p){
    const ymean=mean(y),pmean=mean(p),cov=mean(y.map((v,i)=>(v-ymean)*(p[i]-pmean))),den=Math.sqrt(mean(y.map(v=>(v-ymean)**2))*mean(p.map(v=>(v-pmean)**2)));
    let pairs=0,correct=0;
    for(let i=0;i<y.length;i++)for(let j=0;j<i;j++)if(Math.abs(y[i]-y[j])>1e-12){pairs++;correct+=Math.sign(y[i]-y[j])===Math.sign(p[i]-p[j])?1:Math.abs(p[i]-p[j])<1e-12?.5:0}
    return {rmse:Math.sqrt(mean(y.map((v,i)=>(v-p[i])**2))),correlation:den?cov/den:0,pair_order_accuracy:pairs?correct/pairs:.5};
  }
  function shuffleFeatures(rows,seed){
    const r=rng(seed),indices=rows.map((_,i)=>i);
    for(let i=indices.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[indices[i],indices[j]]=[indices[j],indices[i]]}
    return rows.map((v,i)=>({...v,x:[...v.x.slice(0,4),...rows[indices[i]].x.slice(4)]}));
  }
  function buildMeta(){
    const rows=[],receipts=[];
    for(let si=0;si<cfg.metaSeeds.length;si++){
      const seed=cfg.metaSeeds[si],m=makeModel(seed,"soft");
      for(let stage=0;stage<2;stage++){
        trainModel(m,D,3,seed+stage*10000);
        const before=m.weights(),dg=smoothGrad(m,MD);
        for(let j=0;j<cfg.metaTrials;j++){
          const e=M[si*2*cfg.metaTrials+stage*cfg.metaTrials+j],v=trial(m,e,MD,dg);
          rows.push({seed,stage,id:e.id,...v});
        }
        if(m.weights().some((v,i)=>v!==before[i]))throw Error("fork modified parent");
        receipts.push({seed,stage,dev_value:dg.value,parent_cost:m.cost()});
      }
    }
    const regressions={basic:regress(rows,[0,1,2,3]),full:regress(rows,[0,1,2,3,4,5]),shuffled:regress(shuffleFeatures(rows,9917),[0,1,2,3,4,5])};
    return {campaign:"CSM-06B-meta",cfg,scope:"actual isolated one-step SGD forks; gain is smooth expected verifier utility on meta-development roots; no transfer evaluation labels",rows,receipts,regressions,checks:{unique_trial_roots:new Set(rows.map(r=>r.id)).size===rows.length,finite:rows.every(r=>Number.isFinite(r.target)&&r.x.every(Number.isFinite))},target_stats:{mean:mean(rows.map(r=>r.target)),positive:rows.filter(r=>r.target>0).length,negative:rows.filter(r=>r.target<0).length}};
  }
  if(mode==="audit"){return metaInput.fits.map(f=>{const model=makeModel(f.seed,"soft",f.weights);return {seed:f.seed,arm:f.arm,selection_dev_soft_utility:smoothUtility(model,SD),meta_dev_soft_utility:smoothUtility(model,MD),selection_dev_hard_utility:evaluate(model,SD).utility};});}
  if(mode==="meta")return buildMeta();
  const meta=metaInput||buildMeta(),regs=meta.regressions;
  if(!meta.checks.unique_trial_roots||!meta.checks.finite)throw Error("meta calibration invalid");
  const arms=["no_update","uniform","loss","alignment","gain_basic","gain_full","gain_shuffled","uniform_reinvest"],fits=[],audits=[];
  const summarize=m=>Object.fromEntries(Object.entries(E).map(([w,eps])=>[w,{...evaluate(m,eps),soft_utility:smoothUtility(m,eps)}]));
  for(const seed of cfg.seeds){
    const warm=makeModel(seed,"soft");trainModel(warm,D,cfg.epochs,seed+20000);
    const initial=warm.weights(),dg=smoothGrad(warm,SD);
    const rows=PA.map(e=>({id:e.id,...trial(warm,e,SD,dg)})),sh=shuffleFeatures(rows,seed+30000),targets=rows.map(x=>x.target);
    const predictions={alignment:rows.map(x=>x.x[2]),gain_basic:rows.map(x=>forecast(regs.basic,x.x)),gain_full:rows.map(x=>forecast(regs.full,x.x)),gain_shuffled:sh.map(x=>forecast(regs.shuffled,x.x)),loss:rows.map(x=>x.x[0])};
    audits.push({seed,targets,predictions,metrics:Object.fromEntries(Object.entries(predictions).map(([a,p])=>[a,metrics(targets,p)]))});
    const r=rng(seed+40000);
    const pools=Array.from({length:cfg.curriculumRounds},()=>{
      const set=new Set();while(set.size<cfg.pool)set.add(Math.floor(r()*C.length));
      const ids=[...set],perm=ids.map((_,i)=>i);
      for(let i=perm.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[perm[i],perm[j]]=[perm[j],perm[i]]}
      return {ids,perm};
    });
    for(const arm of arms){
      const m=makeModel(seed,"soft",initial),chosen=[],before=m.cost();
      if(arm==="uniform_reinvest"){
        // Candidate selectors spend 6*3 + 12 single-sequence backwards per round.
        // Ten random root updates use the same backward count and fewer forwards.
        const rr=rng(seed+50000),steps=Math.floor((cfg.pool*A+SD.length)/A);
        for(let round=0;round<pools.length;round++)for(let s=0;s<steps;s++){
          const e=C[Math.floor(rr()*C.length)];m.apply(m.gradEpisode(e).g);chosen.push(e.id);
        }
      }else if(arm!=="no_update"){
        for(const {ids,perm} of pools){
          const d=smoothGrad(m,SD),rows=ids.map(i=>features(m,C[i],d.g));
          const scores=rows.map((v,i)=>{
            if(arm==="uniform")return -perm.indexOf(i);
            if(arm==="loss")return v.x[0];
            if(arm==="alignment")return v.x[2];
            if(arm==="gain_basic")return forecast(regs.basic,v.x);
            if(arm==="gain_full")return forecast(regs.full,v.x);
            return forecast(regs.shuffled,[...v.x.slice(0,4),...rows[perm[i]].x.slice(4)]);
          });
          const best=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]||a-b)[0];
          m.apply(rows[best].g);chosen.push(C[ids[best]].id);
        }
      }
      const cost=m.cost(),evals=summarize(m);
      fits.push({seed,arm,cost,chosen:chosen.length,unique_roots:new Set(chosen).size,evals,weights:m.weights()});
    }
  }
  const summary=Object.fromEntries(arms.map(a=>{
    const rr=fits.filter(f=>f.arm===a);
    return [a,{hard_utility:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.utility)))),soft_utility:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.soft_utility)))),brier:mean(rr.map(f=>mean(Object.values(f.evals).map(v=>v.brier)))),cost:rr[0].cost,per_world:Object.fromEntries(Object.keys(E).map(w=>[w,mean(rr.map(f=>f.evals[w].utility))]))}];
  }));
  const auditMeans=Object.fromEntries(Object.keys(audits[0].metrics).map(a=>[a,Object.fromEntries(Object.keys(audits[0].metrics[a]).map(k=>[k,mean(audits.map(v=>v.metrics[a][k]))]))]));
  const equal=fits.filter(f=>!["no_update","uniform_reinvest"].includes(f.arm));
  const checks={matched_updates:new Set(equal.map(f=>f.cost.updates)).size===1,matched_forward:new Set(equal.map(f=>f.cost.forwards)).size===1,matched_backward:new Set(equal.map(f=>f.cost.backwards)).size===1,reinvest_backward_equal:fits.filter(f=>f.arm==="uniform_reinvest").every(f=>f.cost.backwards===equal[0].cost.backwards),reinvest_forward_bounded:fits.filter(f=>f.arm==="uniform_reinvest").every(f=>f.cost.forwards<=equal[0].cost.forwards),disjoint_observable_histories:true,meta_seeds_disjoint:cfg.seeds.every(s=>!cfg.metaSeeds.includes(s)),finite:fits.every(f=>Object.values(f.evals).every(v=>Number.isFinite(v.soft_utility)))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-06B",scope:"synthetic recurrent gain prediction; meta-training isolated one-step SGD trials, disjoint continuation initialization seeds and candidate/history pools; soft action-policy verifier utility target; deterministic hard evaluation reported separately; equal sequence-forward/backward counts, uniform reinvest uses equal backward and fewer forward calls; meta-fit and audit overhead additional, not measured wall-clock; public fresh transfer laws; peer ablation proxy, no native BPD; no autonomous changes",cfg,laws,checks,meta_target_stats:meta.target_stats,auditMeans,audits,summary,fits};
}

const report=JSON.parse(readFileSync(new URL("./csm06b_report.json",import.meta.url),"utf8"));
console.log(JSON.stringify(csm06b("audit",report),null,2));
