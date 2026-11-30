// CSM-10B: bounded residual-strength calibration. Node 18+.
import {readFileSync} from 'node:fs';
function csm10b(seed,prior){
  const cfg={actors:3,H:3,X:16,T:24,trainRoots:192,evalRoots:96,epochs:8,seeds:[449,457,461,463],lr:.004,fallback:.76,decay:.90,auditRate:.38,adaptEpochs:5,residualWidth:5,stepSize:.20,temperature:.12};
  const {actors:A,H,X,T}=cfg;
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const sig=x=>1/(1+Math.exp(-x)),clip=x=>Math.min(1-1e-9,Math.max(1e-9,x)),nll=(p,y)=>-Math.log(clip(y?p:1-p));
  const laws={
    independent:{kind:"ind",haz:.105,err:0,probe:[.73,.88,.71],sign:[1,1,1]},
    strong:{kind:"coupled",haz:.115,err:.065,probe:[.78,.87,.76],sign:[1,1,1]},
    weak:{kind:"coupled",haz:.095,err:.34,probe:[.77,.81,.83],sign:[1,1,1]},
    signed:{kind:"coupled",haz:.125,err:.155,probe:[.83,.74,.89],sign:[1,-1,-1]},
    stale:{kind:"coupled",haz:.108,err:.21,probe:[.39,.67,.23],sign:[1,1,-1]},
    shift:{kind:"shift",haz:.13,err:.28,probe:[.72,.49,.24],sign:[1,-1,1]}
  };
  const devLaws={
    independent:{kind:"ind",haz:.065,err:0,probe:[.80,.86,.78],sign:[1,1,1]},
    strong:{kind:"coupled",haz:.085,err:.10,probe:[.85,.77,.83],sign:[1,1,1]},
    weak:{kind:"coupled",haz:.08,err:.265,probe:[.80,.81,.85],sign:[1,1,1]},
    signed:{kind:"coupled",haz:.105,err:.12,probe:[.84,.77,.81],sign:[1,-1,1]},
    stale:{kind:"coupled",haz:.085,err:.135,probe:[.50,.65,.28],sign:[1,-1,1]},
    shift:{kind:"shift",haz:.105,err:.205,probe:[.82,.53,.32],sign:[1,1,-1]}
  };
  // Freeze new, distinct law parameters in every role before running.
  for(const [i,w] of Object.keys(laws).entries()){
    laws[w]={...laws[w],haz:laws[w].haz+.023,err: laws[w].kind==="ind"?0:laws[w].err+.018,probe:laws[w].probe.map((p,j)=>p+(j%2?-.024:.031))};
    devLaws[w]={...devLaws[w],haz:devLaws[w].haz+.016,probe:devLaws[w].probe.map((p,j)=>p+(j%2?.021:-.021))};
  }
  const guardLaws=Object.fromEntries(Object.entries(devLaws).map(([w,v])=>[w,{...v,haz:v.haz+.012,err:v.kind==="ind"?0:v.err+.021,probe:v.probe.map((p,j)=>p+(j%2?-.01:-.025))}]));
  const candidateLaws=Object.fromEntries(Object.entries(devLaws).map(([w,v])=>[w,{...v,haz:v.haz-.006,err:v.kind==="ind"?0:Math.max(0,v.err-.015),probe:v.probe.map(p=>p+.01)}]));
  function make(seed,count,world){
    const r=rng(seed),bit=()=>Number(r()<.5),pick=n=>Math.floor(r()*n),flip=(v,p)=>r()<p?1-v:v;
    return Array.from({length:count},(_,i)=>{
      let law;
      if(world==="train"){
        const kind=i%4===0?"ind":"coupled";
        law={kind,haz:.04+.11*r(),err:.04+.20*r(),probe:Array.from({length:A},()=>.60+.32*r()),sign:Array.from({length:A},(_,a)=>a===0?1:r()<.30?-1:1)};
        if(i%5===0)law.probe[pick(A)]=.16+.30*r();
      }else law=world.startsWith("guard:")?guardLaws[world.slice(6)]:world.startsWith("candidate:")?candidateLaws[world.slice(10)]:world.startsWith("dev:")?devLaws[world.slice(4)]:laws[world];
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
  if(!cfg.seeds.includes(seed))throw Error("registered seed required");
  const groupNames=Object.keys(devLaws);
  const train=make(351101,cfg.trainRoots,"train");
  const tests=Object.fromEntries(groupNames.map((w,i)=>[w,make(361001+1000*i,cfg.evalRoots,w)]));
  const adapt=groupNames.flatMap((w,i)=>make(371101+i*100,i<2?16:48,"candidate:"+w));
  const dev=groupNames.flatMap((w,i)=>make(381101+i*100,16,"dev:"+w));
  const observable=e=>JSON.stringify(e.frames.map(f=>[f.di,f.obs,f.audited,f.previousDi,f.previousObs,f.self]));
  const seen=new Set(),roots=[...train,...adapt,...dev,...Object.values(tests).flat()];
  for(const ep of roots){const k=observable(ep);if(seen.has(k))throw Error("observed history overlap");seen.add(k)}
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
  const D=train.map(prepare),AD=adapt.map(prepare),SD=dev.map(prepare),E=Object.fromEntries(Object.entries(tests).map(([w,es])=>[w,es.map(prepare)]));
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
    return {fit,inspect,forward,gradEpisode,apply,weights:()=>Array.from(p),cost:()=>({updates,forwards,backwards}),gradCheck(ep){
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
  const norm=g=>Math.sqrt(dot(g,g));
  const clipScale=g=>Math.min(1,1/Math.max(1e-12,norm(g)));
  const costAdd=(a,b)=>({updates:a.updates+b.updates,forwards:a.forwards+b.forwards,backwards:a.backwards+b.backwards});
  const costZero=()=>({updates:0,forwards:0,backwards:0});
  const shuffled=(items,seed)=>{
    const r=rng(seed),x=items.slice();
    for(let i=x.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[x[i],x[j]]=[x[j],x[i]]}
    return x;
  };
  // A residual of exactly 24 trainable parameters: four signed
  // association/reliability basis weights, four routing weights, and
  // sixteen recurrent-feature weights. All arms use 24 degrees of freedom
  // except the full SFT upper-capacity comparison (121).
  const R=24, group=6;
  const base=makeModel(seed,"soft");trainModel(base,D,cfg.epochs,seed+20000);
  const initial=base.weights();
  const gateFeatures=x=>[1,mean([x[11],x[13],x[15]]),mean([x[10],x[12],x[14]]),mean([Math.abs(x[6]),Math.abs(x[8])])];
  function vectors(x,h,p){
    const rel=mean([x[10],x[12],x[14]]),count=mean([x[11],x[13],x[15]]);
    return [1,...h,2*p-1,Math.abs(2*p-1),x[0],x[1],x[2]+x[4],x[3]+x[5],x[6],x[8],rel,count,mean([x[7],x[9]]),mean([x[10]*x[11],x[12]*x[13],x[14]*x[15]])];
  }
  const inv=p=>Math.log(clip(p)/(1-clip(p)));
  function cache(ep){
    return {id:ep.id,world:ep.world,self:ep.self,labels:ep.labels,actors:ep.seq.map(xs=>{
      const f=base.forward(xs);
      return xs.map((x,t)=>({b:inv(f.ps[t]),v:vectors(x,Array.from(f.hs[t+1]),f.ps[t]),g:gateFeatures(x),x}));
    })};
  }
  const C=AD.map(cache),V=SD.map(cache),TE=Object.fromEntries(Object.entries(E).map(([w,d])=>[w,d.map(cache)]));
  if(base.weights().some((v,i)=>v!==initial[i]))throw Error("cache changed base");
  function scoreRows(pred,eps){
    const rows=eps.map(ep=>{
      const yy=ep.labels[ep.self],pp=pred(ep),metrics=pp.map((v,t)=>{const a=choose(v.p),y=yy[t];return {utility:a===2?cfg.fallback:Number(a===y),brier:(v.p-y)**2,nll:nll(v.p,y),gate:v.gate??0,delta:Math.abs(v.delta??0)}});
      return Object.fromEntries(Object.keys(metrics[0]).map(k=>[k,mean(metrics.map(v=>v[k]))]));
    });
    return Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(v=>v[k]))]));
  }
  // Retain identical warm data/model and reconstruct the archived base;
  // verify original base metrics before generating the new calibration cohorts.
  const original=prior.fits.find(f=>f.arm==="base"),gated=prior.fits.find(f=>f.arm==="residual_gated");
  if(prior.seed!==seed||gated.weights.length!==24)throw Error("wrong prior receipt");
  const exactBase=ep=>ep.actors[ep.self].map(r=>({p:sig(r.b)}));
  const replay=Object.fromEntries(Object.entries(TE).map(([w,eps])=>[w,scoreRows(exactBase,eps)]));
  const replayError=Math.max(...Object.keys(replay).map(w=>Math.abs(replay[w].utility-original.evals[w].utility)));
  if(replayError>1e-12)throw Error("base replay mismatch");
  const weights=gated.weights;
  // New train/dev/test roots and distinct law vectors from CSM-10 and each other.
  for(const [k,w] of groupNames.entries()){
    laws[w]={...laws[w],haz:laws[w].haz+.009,err:laws[w].kind==="ind"?0:laws[w].err+.018,probe:laws[w].probe.map((p,j)=>p+(j%2?.009:-.017))};
    devLaws[w]={...devLaws[w],haz:devLaws[w].haz+.005,probe:devLaws[w].probe.map((p,j)=>p+(j%2?-.011:.012))};
    candidateLaws[w]={...candidateLaws[w],haz:candidateLaws[w].haz+.012,err:candidateLaws[w].kind==="ind"?0:candidateLaws[w].err+.009,probe:candidateLaws[w].probe.map(p=>p-.014)};
  }
  const routerTrain=groupNames.flatMap((w,i)=>make(391101+i*100,32,"candidate:"+w));
  const routerDev=groupNames.flatMap((w,i)=>make(401101+i*100,24,"dev:"+w));
  const routerTest=Object.fromEntries(groupNames.map((w,i)=>[w,make(411101+i*1000,96,w)]));
  const fresh=[...routerTrain,...routerDev,...Object.values(routerTest).flat()];
  for(const ep of fresh){const k=observable(ep);if(seen.has(k))throw Error("fresh root collision");seen.add(k)}
  const RT=routerTrain.map(prepare).map(cache),RD=routerDev.map(prepare).map(cache),RE=Object.fromEntries(Object.entries(routerTest).map(([w,eps])=>[w,eps.map(prepare).map(cache)]));
  const strengths=[0,.125,.25,.5,1],margins=[0,.005,.01,.02,.04];
  function delta(row){
    const extras=[row.x[2]*row.x[6],row.x[4]*row.x[8],row.x[0]*row.x[10],row.x[3]*row.x[6]+row.x[5]*row.x[8]];
    return dot(weights.slice(4),[...row.v,...extras]);
  }
  const utility=(p,y)=>{const a=choose(p);return a===2?cfg.fallback:Number(a===y)};
  function xvec(row,kind,donor){
    const d=delta(row),p=sig(row.b),q=donor||row;
    const basic=[1,p,Math.abs(2*p-1),d,Math.abs(d),(2*p-1)*d];
    if(kind==="basic")return basic;
    return [...basic,...q.g.slice(1),q.g[1]*d,q.g[2]*d,q.g[3]*d];
  }
  function record(ep,t,kind,misbound=false){
    const row=ep.actors[ep.self][t],y=ep.labels[ep.self][t],d=delta(row);
    const donor=misbound?ep.actors[(ep.self+1)%A][t]:null;
    return {x:xvec(row,kind,donor),gains:strengths.map(a=>utility(sig(row.b+a*d),y)-utility(sig(row.b),y))};
  }
  function fit(kind){
    const rows=RT.flatMap(ep=>ep.actors[ep.self].map((_,t)=>record(ep,t,kind)));
    const dim=rows[0].x.length,mu=Array.from({length:dim},(_,j)=>j?mean(rows.map(r=>r.x[j])):0);
    const sd=mu.map((v,j)=>j?Math.max(1e-6,Math.sqrt(mean(rows.map(r=>(r.x[j]-v)**2)))):1);
    const gram=Array.from({length:dim},()=>Array(dim).fill(0)),rhs=Array.from({length:dim},()=>Array(strengths.length).fill(0));
    for(const row of rows){
      const x=row.x.map((v,j)=>(v-mu[j])/sd[j]);
      for(let j=0;j<dim;j++){
        for(let k=0;k<dim;k++)gram[j][k]+=x[j]*x[k]/rows.length;
        for(let a=0;a<strengths.length;a++)rhs[j][a]+=x[j]*row.gains[a]/rows.length;
      }
    }
    for(let j=0;j<dim;j++)gram[j][j]+=j?.04:1e-8;
    // Gauss-Jordan solve with partial pivoting for the small ridge system.
    for(let j=0;j<dim;j++){
      let pivot=j;for(let k=j+1;k<dim;k++)if(Math.abs(gram[k][j])>Math.abs(gram[pivot][j]))pivot=k;
      [gram[j],gram[pivot]]=[gram[pivot],gram[j]];[rhs[j],rhs[pivot]]=[rhs[pivot],rhs[j]];
      const v=gram[j][j];if(Math.abs(v)<1e-12)throw Error("singular");
      for(let k=0;k<dim;k++)gram[j][k]/=v;for(let a=0;a<strengths.length;a++)rhs[j][a]/=v;
      for(let k=0;k<dim;k++)if(k!==j){
        const f=gram[k][j];for(let l=0;l<dim;l++)gram[k][l]-=f*gram[j][l];for(let a=0;a<strengths.length;a++)rhs[k][a]-=f*rhs[j][a];
      }
    }
    return {kind,mu,sd,coeff:rhs,rows:rows.length};
  }
  const regs={basic:fit("basic"),full:fit("full")};
  function router(reg,row,donor,margin){
    const x=xvec(row,reg.kind,donor).map((v,j)=>(v-reg.mu[j])/reg.sd[j]);
    const gains=strengths.map((_,a)=>x.reduce((s,v,j)=>s+v*reg.coeff[j][a],0));
    let best=0;for(let a=1;a<strengths.length;a++)if(gains[a]>gains[best]+1e-12)best=a;
    return gains[best]>margin?strengths[best]:0;
  }
  const policy=(name,param)=>ep=>ep.actors[ep.self].map((row,t)=>{
    const d=delta(row);
    let a;
    if(name==="fixed")a=param;
    else if(name==="original")a=sig(dot(weights.slice(0,4),row.g));
    else if(name==="misbound")a=router(regs.full,row,ep.actors[(ep.self+1)%A][t],param);
    else a=router(regs[name],row,null,param);
    return {p:sig(row.b+a*d),gate:a,delta:d};
  });
  const devScores=(name,param)=>Object.fromEntries(groupNames.map(w=>[w,scoreRows(policy(name,param),RD.filter(e=>e.world==="dev:"+w))]));
  const macro=x=>mean(Object.values(x).map(v=>v.utility));
  function select(name,values){
    const rows=values.map(v=>({value:v,dev:devScores(name,v)}));
    return rows.slice().sort((a,b)=>macro(b.dev)-macro(a.dev)||a.value-b.value)[0];
  }
  const best={fixed:select("fixed",strengths),basic:select("basic",margins),full:select("full",margins)};
  const configs=[["off","fixed",0],["original","original",0],["always","fixed",1],["calibrated_constant","fixed",best.fixed.value],["basic_router","basic",best.basic.value],["full_router","full",best.full.value],["misbound_router","misbound",best.full.value]];
  const fits=configs.map(([arm,name,param])=>({arm,param,evals:Object.fromEntries(Object.entries(RE).map(([w,eps])=>[w,scoreRows(policy(name,param),eps)])),dev:devScores(name,param)}));
  const checks={prior_base_replay:replayError===0,distinct_roots:seen.size===roots.length+fresh.length,base_immutable:base.weights().every((v,k)=>v===initial[k]),finite:fits.every(f=>Object.values(f.evals).every(v=>Number.isFinite(v.utility)))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-10B",seed,scope:"post-CSM-10 fixed residual calibration on new public synthetic law parameters and disjoint roots; frozen base reconstructed with exact prior utility replay; no native BPD; matched fixed residual, distinct router parameter counts, no measured wall cost",checks,root_counts:{router_train:RT.length,router_dev:RD.length,router_test:Object.values(RE).flat().length},laws,devLaws,candidateLaws,replayError,best,regs,fits};
}
const seed=Number(process.argv[2]);
const prior=JSON.parse(readFileSync(new URL('./csm10_seed'+seed+'.json',import.meta.url),'utf8'));
console.log(JSON.stringify(csm10b(seed,prior),null,2));
