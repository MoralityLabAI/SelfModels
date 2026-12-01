// CSM-06D: finite-horizon measured gain and exact lookahead; Node 18+.
import {readFileSync} from "node:fs";
function csm06d(mode="meta",meta=null,onlySeed=null){
  const cfg={actors:3,H:3,X:16,T:24,trainRoots:144,evalRoots:64,epochs:6,seeds:[401,409,419,421],metaSeeds:[379,383,389],lr:.004,fallback:.76,decay:.90,auditRate:.38,rounds:12,pool:4,horizon:4,stepSize:.20,temperature:.12,devPerLaw:4,metaBlocksPerStage:12,auditBlocks:16};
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
  const groupNames=Object.keys(devLaws);
  const train=make(199101,cfg.trainRoots,"train"),metaTrain=make(199201,cfg.trainRoots,"train");
  const tests=Object.fromEntries(Object.keys(laws).map((w,i)=>[w,make(211001+1000*i,cfg.evalRoots,w)]));
  const candidates=[...make(201101,120,"train"),...groupNames.flatMap((w,i)=>make(202101+i*100,20,"dev:"+w))];
  // Meta-training candidates use unique roots in every measured four-update block.
  const metaCandidates=groupNames.flatMap((w,i)=>make(203101+i*100,48,"dev:"+w));
  const metaDev=groupNames.flatMap((w,i)=>make(204101+i*100,cfg.devPerLaw,"dev:"+w));
  const selectionDev=groupNames.flatMap((w,i)=>make(205101+i*100,cfg.devPerLaw,"dev:"+w));
  const predictiveAudit=[...make(206101,16,"train"),...groupNames.flatMap((w,i)=>make(207101+i*100,8,"dev:"+w))];
  const observable=e=>JSON.stringify(e.frames.map(f=>[f.di,f.obs,f.audited,f.previousDi,f.previousObs,f.self]));
  const seen=new Set();
  for(const ep of [...train,...metaTrain,...candidates,...metaCandidates,...metaDev,...selectionDev,...predictiveAudit,...Object.values(tests).flat()]){const k=observable(ep);if(seen.has(k))throw Error("observed history overlap");seen.add(k)}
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
  const D=train.map(prepare),MT=metaTrain.map(prepare),C=candidates.map(prepare),M=metaCandidates.map(prepare),MD=metaDev.map(prepare),SD=selectionDev.map(prepare),PA=predictiveAudit.map(prepare),E=Object.fromEntries(Object.entries(tests).map(([w,e])=>[w,e.map(prepare)]));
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
  function blockTrial(m,block,dev,dg){
    const rows=block.map(e=>features(m,e,dg.g));
    const sum=Array(P).fill(0);
    for(const r of rows)for(let k=0;k<P;k++)sum[k]+=r.g[k]*clipScale(r.g);
    const coherence=norm(sum)/Math.max(1e-12,rows.reduce((a,r)=>a+norm(r.g)*clipScale(r.g),0));
    const x=[mean(rows.map(r=>r.x[0])),mean(rows.map(r=>r.x[1])),
      cfg.stepSize*dot(sum,dg.g),mean(rows.map(r=>r.x[3])),coherence,
      mean(rows.map(r=>r.x[4])),mean(rows.map(r=>r.x[5]))];
    // Every candidate is forked from exactly the same parent, then executes
    // four sequential true gradients, with recomputation at each update.
    const fork=makeModel(0,"soft",m.weights());
    for(const e of block)fork.apply(fork.gradEpisode(e).g);
    const target=smoothUtility(fork,dev)-dg.value;
    return {x,target,weights:fork.weights(),cost:fork.cost(),ids:block.map(e=>e.id)};
  }
  function regress(rows,indices){
    const mu=indices.map(i=>mean(rows.map(r=>r.x[i])));
    const sd=indices.map((i,j)=>Math.max(1e-8,Math.sqrt(mean(rows.map(r=>(r.x[i]-mu[j])**2)))));
    // Predict the finite-step residual after the first-order alignment term.
    const residual=rows.map(r=>r.target-r.x[2]),ym=mean(residual),ys=Math.max(1e-8,Math.sqrt(mean(residual.map(y=>(y-ym)**2))));
    const xx=rows.map(r=>[1,...indices.map((i,j)=>(r.x[i]-mu[j])/sd[j])]),w=Array(indices.length+1).fill(0);
    for(let t=0;t<400;t++){
      const g=w.map(()=>0);
      for(let i=0;i<rows.length;i++){
        const err=dot(w,xx[i])-(residual[i]-ym)/ys;
        for(let j=0;j<w.length;j++)g[j]+=err*xx[i][j]/rows.length;
      }
      for(let j=0;j<w.length;j++)w[j]-=.025*(g[j]+(j?.10*w[j]:0));
    }
    return {indices,mu,sd,ym,ys,w};
  }
  function forecast(r,x){return x[2]+r.ym+r.ys*dot(r.w,[1,...r.indices.map((i,j)=>(x[i]-r.mu[j])/r.sd[j])])}
  function scramble(rows,seed){
    const perm=shuffled(rows,seed);
    return rows.map((r,i)=>({...r,x:[...r.x.slice(0,5),...perm[i].x.slice(5)]}));
  }
  function metrics(y,p){
    const ym=mean(y),pm=mean(p),den=Math.sqrt(mean(y.map(v=>(v-ym)**2))*mean(p.map(v=>(v-pm)**2)));
    let n=0,correct=0;
    for(let i=0;i<y.length;i++)for(let j=0;j<i;j++)if(Math.abs(y[i]-y[j])>1e-12){n++;correct+=Math.abs(p[i]-p[j])<1e-12?.5:Number(Math.sign(p[i]-p[j])===Math.sign(y[i]-y[j]))}
    return {rmse:Math.sqrt(mean(y.map((v,i)=>(v-p[i])**2))),correlation:den?mean(y.map((v,i)=>(v-ym)*(p[i]-pm)))/den:0,pair_order_accuracy:n?correct/n:.5};
  }
  function buildMeta(){
    const data=shuffled(M,217001),rows=[],parents=[];let cursor=0;
    for(const seed of cfg.metaSeeds){
      const m=makeModel(seed,"soft");
      for(let stage=0;stage<2;stage++){
        trainModel(m,MT,3,seed+10000*stage);
        const before=m.weights(),dg=smoothGrad(m,MD);
        for(let j=0;j<cfg.metaBlocksPerStage;j++){
          const block=data.slice(cursor,cursor+=cfg.horizon),v=blockTrial(m,block,MD,dg);
          rows.push({seed,stage,ids:v.ids,x:v.x,target:v.target,cost:v.cost});
        }
        if(before.some((v,i)=>v!==m.weights()[i]))throw Error("fork mutated parent");
        parents.push({seed,stage,baseline:dg.value,cost:m.cost()});
      }
    }
    if(cursor!==M.length||new Set(rows.flatMap(r=>r.ids)).size!==cursor)throw Error("meta root reuse");
    const regressions={basic:regress(rows,[0,1,2,3,4]),full:regress(rows,[0,1,2,3,4,5,6]),shuffled:regress(scramble(rows,218001),[0,1,2,3,4,5,6])};
    return {campaign:"CSM-06D-meta",cfg,scope:"72 isolated four-step forks on separate meta-training and calibration histories; no final evaluation labels used",rows,parents,regressions,checks:{unique_meta_roots:true,finite:rows.every(r=>Number.isFinite(r.target)&&r.x.every(Number.isFinite))},target_stats:{positive:rows.filter(r=>r.target>0).length,negative:rows.filter(r=>r.target<0).length,mean:mean(rows.map(r=>r.target)),first_order:metrics(rows.map(r=>r.target),rows.map(r=>r.x[2]))}};
  }
  if(mode==="meta")return buildMeta();
  if(!meta||!meta.checks.finite||!meta.checks.unique_meta_roots)throw Error("invalid frozen meta receipt");
  if(mode!=="continue"||!cfg.seeds.includes(onlySeed))throw Error("explicit registered seed required");
  const seed=onlySeed,warm=makeModel(seed,"soft");trainModel(warm,D,cfg.epochs,seed+20000);
  const initial=warm.weights(),r=rng(seed+40000);
  const auditData=shuffled(PA,219001+seed),dg=smoothGrad(warm,SD);
  const audits=Array.from({length:cfg.auditBlocks},(_,j)=>blockTrial(warm,auditData.slice(j*cfg.horizon,(j+1)*cfg.horizon),SD,dg));
  const sh=scramble(audits,seed+30000),targets=audits.map(a=>a.target);
  const pred={alignment:audits.map(a=>a.x[2]),basic:audits.map(a=>forecast(meta.regressions.basic,a.x)),full:audits.map(a=>forecast(meta.regressions.full,a.x)),shuffled:sh.map(a=>forecast(meta.regressions.shuffled,a.x))};
  const audit={rows:audits.map(({ids,x,target,cost})=>({ids,x,target,cost})),metrics:Object.fromEntries(Object.entries(pred).map(([k,p])=>[k,metrics(targets,p)]))};
  const pools=Array.from({length:cfg.rounds},()=>{
    const ids=new Set();while(ids.size<cfg.pool*cfg.horizon)ids.add(Math.floor(r()*C.length));
    const list=[...ids],blocks=Array.from({length:cfg.pool},(_,i)=>list.slice(i*cfg.horizon,(i+1)*cfg.horizon).map(k=>C[k]));
    return {blocks,perm:shuffled(blocks.map((_,i)=>i),Math.floor(r()*2147483647))};
  });
  const arms=["no_update","uniform","loss","alignment","gain_basic","gain_full","gain_shuffled","exact_dev","uniform_reinvest"],fits=[];
  for(const arm of arms){
    let m=makeModel(seed,"soft",initial),total=costZero(),chosen=[],rounds=[];
    if(arm==="uniform_reinvest"){
      // Full matched selection cost: 24 dev backwards + 4*4*3 parent
      // backwards + 4*4*3 fork backwards = 120 sequence backwards/round.
      const rr=rng(seed+50000),n=(SD.length+2*cfg.pool*cfg.horizon*A)/A;
      for(let i=0;i<cfg.rounds*n;i++){const e=C[Math.floor(rr()*C.length)];m.apply(m.gradEpisode(e).g);chosen.push(e.id)}
      total=m.cost();
    }else if(arm!=="no_update"){
      for(const {blocks,perm} of pools){
        const d=smoothGrad(m,SD),rows=blocks.map(b=>blockTrial(m,b,SD,d));
        total=costAdd(total,m.cost());for(const q of rows)total=costAdd(total,q.cost);
        const score=rows.map((v,i)=>{
          if(arm==="uniform")return -perm.indexOf(i);
          if(arm==="loss")return v.x[0];
          if(arm==="alignment")return v.x[2];
          if(arm==="gain_basic")return forecast(meta.regressions.basic,v.x);
          if(arm==="gain_full")return forecast(meta.regressions.full,v.x);
          if(arm==="gain_shuffled")return forecast(meta.regressions.shuffled,[...v.x.slice(0,5),...rows[perm[i]].x.slice(5)]);
          return v.target;
        });
        const best=score.map((_,i)=>i).sort((a,b)=>score[b]-score[a]||a-b)[0];
        // Commit only the chosen fork in simulation; all other fork weights discarded.
        m=makeModel(seed,"soft",rows[best].weights);chosen.push(...rows[best].ids);
        rounds.push({selected:best,gain:rows[best].target,oracle_gain:Math.max(...rows.map(v=>v.target)),first_order:rows[best].x[2]});
      }
    }
    const evals=Object.fromEntries(Object.entries(E).map(([w,eps])=>[w,{...evaluate(m,eps),soft_utility:smoothUtility(m,eps)}]));
    fits.push({seed,arm,cost:total,committed_updates:chosen.length,unique_roots:new Set(chosen).size,dev_utility:smoothUtility(m,SD),mean_selected_gain:rounds.length?mean(rounds.map(v=>v.gain)):null,rounds,evals,weights:m.weights()});
  }
  const equal=fits.filter(r=>!["no_update","uniform_reinvest"].includes(r.arm)),ref=equal[0].cost,reinvest=fits.find(r=>r.arm==="uniform_reinvest").cost;
  const checks={identical_executed_cost:equal.every(f=>JSON.stringify(f.cost)===JSON.stringify(ref)),same_committed_updates:equal.every(f=>f.committed_updates===cfg.rounds*cfg.horizon),reinvest_backward_equal:reinvest.backwards===ref.backwards,reinvest_forward_bounded:reinvest.forwards<=ref.forwards,disjoint_observable_histories:true,dev_laws_distinct:groupNames.every(w=>JSON.stringify(laws[w])!==JSON.stringify(devLaws[w])),finite:fits.every(f=>Object.values(f.evals).every(v=>Number.isFinite(v.utility)))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-06D",seed,cfg,scope:"public synthetic development only; actual four-update candidate forks; meta and continuation learner seeds and all root pools separate; matched paid sequence-call work across selectors, uniform reinvestment matches backwards, not measured wall-clock; synthetic peer-removal features, no fitted BPD; no external mutation",laws,devLaws,checks,audit,fits};
}
const mode=process.argv[2]||"meta";
const meta=mode==="continue"?JSON.parse(readFileSync(new URL("./csm06d_meta.json",import.meta.url),"utf8")):null;
console.log(JSON.stringify(csm06d(mode,meta,Number(process.argv[3])),null,2));
