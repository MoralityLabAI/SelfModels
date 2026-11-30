// CSM-06E: fresh guard cohorts and abstention; Node 18+.
function csm06e(seed){
  const cfg={actors:3,H:3,X:16,T:24,trainRoots:144,evalRoots:96,epochs:6,seeds:[431,433,439,443],lr:.004,fallback:.76,decay:.90,auditRate:.38,rounds:12,pool:4,horizon:4,stepSize:.20,temperature:.12,devPerLaw:6,guardPerLaw:8,z:1.64,groupFloor:-.003,protectedHardFloor:-.02};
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
    laws[w]={...laws[w],haz:laws[w].haz+.014,err: laws[w].kind==="ind"?0:laws[w].err+.012,probe:laws[w].probe.map((p,j)=>p+(j%2?-.018:.022))};
    devLaws[w]={...devLaws[w],haz:devLaws[w].haz+.008,probe:devLaws[w].probe.map((p,j)=>p+(j%2?.015:-.013))};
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
  const train=make(291101,cfg.trainRoots,"train");
  const tests=Object.fromEntries(groupNames.map((w,i)=>[w,make(301001+1000*i,cfg.evalRoots,w)]));
  const candidates=groupNames.map((w,i)=>make(311101+i*100,40,"candidate:"+w));
  const dev=groupNames.map((w,i)=>make(321101+i*100,cfg.devPerLaw,"dev:"+w));
  // Each round has a fresh guard cohort, disjoint even across rounds.
  const guard=Array.from({length:cfg.rounds},(_,r)=>groupNames.map((w,i)=>make(331101+r*1000+i*100,cfg.guardPerLaw,"guard:"+w)));
  const observable=e=>JSON.stringify(e.frames.map(f=>[f.di,f.obs,f.audited,f.previousDi,f.previousObs,f.self]));
  const seen=new Set(),roots=[...train,...candidates.flat(),...dev.flat(),...guard.flat(2),...Object.values(tests).flat()];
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
  const D=train.map(prepare),C=candidates.map(g=>g.map(prepare)),SD=dev.map(g=>g.map(prepare)),GD=guard.map(gs=>gs.map(g=>g.map(prepare))),E=Object.fromEntries(Object.entries(tests).map(([w,es])=>[w,es.map(prepare)]));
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
  const norm=g=>Math.sqrt(dot(g,g));
  const clipScale=g=>Math.min(1,1/Math.max(1e-12,norm(g)));
  const costAdd=(a,b)=>({updates:a.updates+b.updates,forwards:a.forwards+b.forwards,backwards:a.backwards+b.backwards});
  const costZero=()=>({updates:0,forwards:0,backwards:0});
  const shuffled=(items,seed)=>{
    const r=rng(seed),x=items.slice();
    for(let i=x.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[x[i],x[j]]=[x[j],x[i]]}
    return x;
  };
  const rowScores=(m,data)=>data.map(e=>{
    const p=m.inspect(e).pred,y=e.labels[e.self];
    return {soft:mean(p.map((v,i)=>softValue(v,y[i]).value)),hard:mean(p.map((v,i)=>{const a=choose(v);return a===2?cfg.fallback:Number(a===y[i])}))};
  });
  const groupScores=(m,groups)=>groups.map(g=>rowScores(m,g));
  const macro=(gs,key)=>mean(gs.map(g=>mean(g.map(v=>v[key]))));
  function guardReceipt(before,after){
    const group=before.map((rows,i)=>{
      const soft=rows.map((v,j)=>after[i][j].soft-v.soft),hard=rows.map((v,j)=>after[i][j].hard-v.hard);
      const mu=mean(soft),varMean=soft.reduce((s,v)=>s+(v-mu)**2,0)/(soft.length*(soft.length-1));
      return {law:groupNames[i],soft:mu,hard:mean(hard),varMean,roots:soft.length};
    });
    const gain=mean(group.map(g=>g.soft)),se=Math.sqrt(group.reduce((s,g)=>s+g.varMean,0))/group.length;
    const lcb=gain-cfg.z*se;
    const groupOK=group.every(g=>g.soft>=cfg.groupFloor);
    const protectedOK=group.filter(g=>g.law==="independent"||g.law==="strong").every(g=>g.hard>=cfg.protectedHardFloor);
    return {gain,se,lcb,group,groupOK,protectedOK,meanPass:gain>0,conservativePass:lcb>0&&groupOK&&protectedOK};
  }
  const warm=makeModel(seed,"soft");trainModel(warm,D,cfg.epochs,seed+20000);
  const initial=warm.weights(),r=rng(seed+40000);
  const pools=Array.from({length:cfg.rounds},(_,round)=>{
    // Rotate a fixed set of four of six laws; no test outcomes used to sample.
    const lawIds=Array.from({length:cfg.pool},(_,i)=>(round*cfg.pool+i)%groupNames.length);
    const blocks=lawIds.map(law=>{
      const set=new Set();while(set.size<cfg.horizon)set.add(Math.floor(r()*C[law].length));
      return {law,items:[...set].map(i=>C[law][i])};
    });
    return {blocks,perm:shuffled(blocks.map((_,i)=>i),Math.floor(r()*2147483647))};
  });
  const arms=["no_update","uniform","loss","balanced_loss","exact_dev","guard_loss_mean","guard_loss_lcb","guard_balanced_lcb","guard_exact_lcb","uniform_reinvest"],fits=[];
  for(const arm of arms){
    let m=makeModel(seed,"soft",initial),total=costZero(),accepted=0,chosen=[],rounds=[];
    const exposure=Array(groupNames.length).fill(0);
    if(arm==="uniform_reinvest"){
      const rr=rng(seed+50000),all=C.flat(),n=cfg.pool*cfg.horizon*cfg.rounds;
      for(let j=0;j<n;j++){const e=all[Math.floor(rr()*all.length)];m.apply(m.gradEpisode(e).g);chosen.push(e.id)}
      total=m.cost();accepted=n/cfg.horizon;
    }else if(arm!=="no_update"){
      for(let round=0;round<pools.length;round++){
        const {blocks,perm}=pools[round],before=m.weights(),devBefore=groupScores(m,SD);
        const rows=blocks.map(block=>{
          const loss=mean(block.items.map(e=>m.inspect(e).loss));
          const fork=makeModel(seed,"soft",before);
          for(const e of block.items)fork.apply(fork.gradEpisode(e).g);
          const devAfter=groupScores(fork,SD);
          return {law:block.law,ids:block.items.map(e=>e.id),loss,gain:macro(devAfter,"soft")-macro(devBefore,"soft"),fork};
        });
        if(m.weights().some((v,i)=>v!==before[i]))throw Error("fork changed parent");
        const score=rows.map((v,i)=>{
          if(arm==="uniform")return -perm.indexOf(i);
          if(arm.includes("exact"))return v.gain;
          if(arm.includes("balanced"))return v.loss-10*exposure[v.law];
          return v.loss;
        });
        const best=score.map((_,i)=>i).sort((a,b)=>score[b]-score[a]||a-b)[0],v=rows[best];
        // Only selected candidate reaches a fresh guard; no retry/search on guard.
        const audit=guardReceipt(groupScores(m,GD[round]),groupScores(v.fork,GD[round]));
        const pass=arm==="guard_loss_mean"?audit.meanPass:arm.includes("_lcb")?audit.conservativePass:true;
        total=costAdd(total,m.cost());for(const x of rows)total=costAdd(total,x.fork.cost());
        if(pass){accepted++;exposure[v.law]++;chosen.push(...v.ids)}
        m=makeModel(seed,"soft",pass?v.fork.weights():before);
        rounds.push({round,law:groupNames[v.law],ids:v.ids,dev_gain:v.gain,guard:audit,accepted:pass});
      }
    }
    const after=m.weights();
    const evals=Object.fromEntries(Object.entries(E).map(([w,eps])=>[w,{...evaluate(m,eps),soft_utility:smoothUtility(m,eps)}]));
    fits.push({seed,arm,cost:total,committed_updates:chosen.length,accepted,attempted:arm==="no_update"?0:arm==="uniform_reinvest"?accepted:cfg.rounds,unique_roots:new Set(chosen).size,exposure,rounds,evals,dev_utility:macro(groupScores(m,SD),"soft"),weights:after});
  }
  const equal=fits.filter(f=>!["no_update","uniform_reinvest"].includes(f.arm)),ref=equal[0].cost,re=fits.find(f=>f.arm==="uniform_reinvest");
  const checks={
    distinct_observable_histories:seen.size===roots.length,distinct_law_parameters:groupNames.every(w=>new Set([laws[w],devLaws[w],guardLaws[w],candidateLaws[w]].map(JSON.stringify)).size===4),
    identical_scored_cost:equal.every(f=>JSON.stringify(f.cost)===JSON.stringify(ref)),reinvest_backward_equal:re.cost.backwards===ref.backwards,reinvest_forward_bounded:re.cost.forwards<=ref.forwards,
    one_guard_per_round:equal.every(f=>f.rounds.length===cfg.rounds),gate_receipts_consistent:equal.every(f=>f.committed_updates===f.rounds.filter(r=>r.accepted).length*cfg.horizon&&f.rounds.every(r=>f.arm==="guard_loss_mean"?r.accepted===r.guard.meanPass:f.arm.includes("_lcb")?r.accepted===r.guard.conservativePass:r.accepted)),
    finite:fits.every(f=>Object.values(f.evals).every(v=>Number.isFinite(v.utility)))
  };
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-06E",seed,cfg,scope:"public synthetic offline training experiment; exact four-update forks and independent fresh guard cohorts; confidence score is a heuristic, no coverage claim; all selectors pay identical counted sequence calls, not wall time; no native BPD or external model mutation",laws,devLaws,guardLaws,candidateLaws,root_count:roots.length,checks,fits};
}
console.log(JSON.stringify(csm06e(Number(process.argv[2])),null,2));
