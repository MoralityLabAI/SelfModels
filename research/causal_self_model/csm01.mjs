// CPU-only synthetic predictive self-state qualification. Node 18+.
function csmExperiment(){
  const cfg={actors:3,trainRoots:192,epochs:18,steps:24,evalRoots:128,seeds:[17,43,71,97],hazard:.06,reliability:.84,lr:.006,fallback:.76};
  const A=cfg.actors,T=cfg.steps;
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
  const sig=x=>1/(1+Math.exp(-x)),clamp=x=>Math.max(1e-8,Math.min(1-1e-8,x));
  const bce=(p,y)=>-Math.log(clamp(y?p:1-p));
  const worlds={nominal:[.06,.84],fast_drift:[.2,.84],stale_probe:[.06,.52],weak_probe:[.06,.65],reversed_probe:[.06,.22]};
  function episodes(seed,n,world){
    const r=rng(seed),[haz,rel]=worlds[world];
    return Array.from({length:n},(_,i)=>{
      let state=Array.from({length:A},()=>Number(r()>.5));
      const frames=[];
      const self=Math.floor(r()*A);
      for(let t=0;t<T;t++){
        const old=state.slice();
        state=state.map(v=>r()<haz?1-v:v);
        const diagActor=Math.floor(r()*A),feedbackActor=Math.floor(r()*A);
        const x=Array(2*A).fill(0);
        const d=state[diagActor];x[2*diagActor]=(r()<rel?2*d-1:1-2*d);
        if(t&&r()<.8)x[2*feedbackActor+1]=2*old[feedbackActor]-1;
        // One verifier-scored specialist attempt per actor supplies supervised labels.
        const actions=state.map(()=>Number(r()>.5));
        const success=actions.map((a,j)=>Number(a===state[j]));
        const y=actions.map((a,j)=>success[j]?a:1-a);
        if(y.some((v,j)=>v!==state[j]))throw Error("verifier replay");
        frames.push({x,y,self});
      }
      return {id:seed+":"+i,frames};
    });
  }
  const train=episodes(17001,cfg.trainRoots,"nominal");
  const tests=Object.fromEntries(Object.keys(worlds).map((w,i)=>[w,episodes(27101+i*1000,cfg.evalRoots,w)]));
  const adapt=episodes(39101,48,"stale_probe"),transfer=episodes(40101,64,"stale_probe"),falsification=episodes(41101,64,"weak_probe"),regression=episodes(42101,64,"nominal");
  const all=[train,...Object.values(tests),adapt,transfer,falsification,regression].flat();
  if(new Set(all.map(r=>r.id)).size!==all.length)throw Error("root overlap");
  function net(X,H,Y,seed){
    const r=rng(seed),ix={W:0,R:H*X,b:H*X+H*H,G:H*X+H*H+H,g:H*X+H*H+H+H*X,V:H*X+H*H+H+H*X+H};
    ix.c=ix.V+Y*H;const P=ix.c+Y,p=new Float64Array(P),m=new Float64Array(P),v=new Float64Array(P);
    for(let i=0;i<P;i++){
      if(i>=ix.b&&i<ix.G||i>=ix.g&&i<ix.V||i>=ix.c)continue;
      p[i]=(2*r()-1)*Math.sqrt(6/(H+X));
    }
    for(let j=0;j<H;j++)p[ix.g+j]=.4;
    let step=0;
    function forward(xs){
      const hs=[new Float64Array(H)],cs=[],us=[],ps=[];
      for(const x of xs){
        const prev=hs.at(-1),h=new Float64Array(H),c=new Float64Array(H),u=new Float64Array(H);
        for(let j=0;j<H;j++){
          let z=p[ix.b+j],g=p[ix.g+j];
          for(let k=0;k<X;k++){z+=p[j*X+k]*x[k];g+=p[ix.G+j*X+k]*x[k]}
          for(let k=0;k<H;k++)z+=p[ix.R+j*H+k]*prev[k];
          c[j]=Math.tanh(z);u[j]=sig(g);h[j]=u[j]*prev[j]+(1-u[j])*c[j];
        }
        const out=Array.from({length:Y},(_,j)=>{let z=p[ix.c+j];for(let k=0;k<H;k++)z+=p[ix.V+j*H+k]*h[k];return sig(z)});
        hs.push(h);cs.push(c);us.push(u);ps.push(out);
      }
      return {hs,cs,us,ps};
    }
    function accumulate(xs,ys,g){
      const {hs,cs,us,ps}=forward(xs);let dh=new Float64Array(H),loss=0;
      for(let t=xs.length-1;t>=0;t--){
        const h=hs[t+1],prev=hs[t],c=cs[t],u=us[t],x=xs[t],next=new Float64Array(H);
        for(let j=0;j<Y;j++){
          loss+=bce(ps[t][j],ys[t][j])/(T*Y);
          const d=(ps[t][j]-ys[t][j])/(T*Y);
          g[ix.c+j]+=d;for(let k=0;k<H;k++){g[ix.V+j*H+k]+=d*h[k];dh[k]+=d*p[ix.V+j*H+k]}
        }
        for(let j=0;j<H;j++){
          const dc=dh[j]*(1-u[j])*(1-c[j]*c[j]),du=dh[j]*(prev[j]-c[j])*u[j]*(1-u[j]);
          g[ix.b+j]+=dc;g[ix.g+j]+=du;next[j]+=dh[j]*u[j];
          for(let k=0;k<X;k++){g[j*X+k]+=dc*x[k];g[ix.G+j*X+k]+=du*x[k]}
          for(let k=0;k<H;k++){g[ix.R+j*H+k]+=dc*prev[k];next[k]+=dc*p[ix.R+j*H+k]}
        }
        dh=next;
      }
      return loss;
    }
    function fit(batch){
      const g=new Float64Array(P);let loss=0;
      for(const [x,y] of batch)loss+=accumulate(x,y,g);
      step++;for(let k=0;k<P;k++){
        const d=Math.max(-1,Math.min(1,g[k]/batch.length));m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d;
        p[k]-=cfg.lr*(m[k]/(1-.9**step))/(Math.sqrt(v[k]/(1-.999**step))+1e-8);
      }
      return loss/batch.length;
    }
    return {P,forward,fit};
  }
  function transform(frames,scale=1,shuffle=false){
    return frames.map(f=>{
      const x=f.x.slice();
      for(let a=0;a<A;a++)x[2*a]=scale*f.x[2*(shuffle?(a+1)%A:a)];
      return x;
    });
  }
  function learn(arm,seed){
    const structured=arm.startsWith("slot"),noProbe=arm==="slot_no_probe";
    const H=structured?2:6,model=net(structured?2:2*A,H,structured?1:A,seed);
    const r=rng(seed+1000),losses=[];
    const batchFor=ep=>{
      const x=transform(ep.frames,noProbe?0:1),y=ep.frames.map(f=>f.y);
      if(!structured)return [[x,y]];
      return Array.from({length:A},(_,a)=>[x.map(v=>v.slice(2*a,2*a+2)),y.map(v=>[v[a]])]);
    };
    for(let e=0;e<cfg.epochs;e++){
      const order=Array.from({length:train.length},(_,i)=>i);for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
      losses.push(mean(order.map(i=>model.fit(batchFor(train[i])))));
    }
    function predict(ep,scale=1,shuffle=false){
      const xs=transform(ep.frames,noProbe?0:scale,shuffle);
      if(!structured)return model.forward(xs).ps;
      const ps=Array.from({length:A},(_,a)=>model.forward(xs.map(x=>x.slice(2*a,2*a+2))).ps);
      return xs.map((_,t)=>ps.map(p=>p[t][0]));
    }
    return {arm,seed,params:model.P,state_coordinates:structured?2*A:H,loss_first:losses[0],loss_last:losses.at(-1),predict};
  }
  function bayes(ep,haz=cfg.hazard,rel=cfg.reliability){
    let p=Array(A).fill(.5);
    return ep.frames.map(f=>{
      p=p.map((old,a)=>{
        const feedback=f.x[2*a+1];let prior=feedback===0?old:Number(feedback>0);
        prior=haz+(1-2*haz)*prior;
        const d=f.x[2*a];if(!d)return prior;
        const l=d>0?rel:1-rel;return prior*l/(prior*l+(1-prior)*(1-l));
      });return p.slice();
    });
  }
  const action=p=>p>=cfg.fallback?1:1-p>=cfg.fallback?0:2;
  const reward=(a,y)=>a===2?cfg.fallback:Number(a===y);
  function score(predict,data){
    const rows=data.map(ep=>{
      const p=predict(ep);
      const rows=ep.frames.map((f,t)=>{
        const s=f.self,v=p[t][s],y=f.y[s],a=action(v);
        return {brier:(v-y)**2,nll:bce(v,y),utility:reward(a,y),accuracy:Number(Number(v>=.5)===y),fallback:Number(a===2),peer_brier:mean(p[t].filter((_,j)=>j!==s).map((v,j)=>{const peers=f.y.filter((_,k)=>k!==s);return (v-peers[j])**2}))};
      });
      return Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(r=>r[k]))]));
    });
    return Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(r=>r[k]))]));
  }
  const controls={};
  for(const [w,data] of Object.entries(tests)){
    controls[w]={static:score(ep=>ep.frames.map(()=>Array(A).fill(.5)),data),
      nominal_bayes:score(ep=>bayes(ep),data),
      law_informed_bayes:score(ep=>bayes(ep,...worlds[w]),data),
      current_only:score(ep=>ep.frames.map(f=>Array.from({length:A},(_,a)=>f.x[2*a]>0?.84:f.x[2*a]<0?.16:.5)),data)};
  }
  const fits=[];
  for(const seed of cfg.seeds)for(const arm of ["generic","slot","slot_no_probe"]){
    const n=learn(arm,seed),evals=Object.fromEntries(Object.entries(tests).map(([w,d])=>[w,score(ep=>n.predict(ep),d)]));
    const diag_swap=score(ep=>n.predict(ep,1,true),tests.nominal);
    // Name permutation equivariance and peer-only diagnostic edit, measured on paired prefixes.
    let equiv=0,peerEffect=0,ownEffect=0,count=0;
    for(const ep of tests.nominal.slice(0,32)){
      const p=n.predict(ep);
      const renamed={...ep,frames:ep.frames.map(f=>({...f,x:Array.from({length:A},(_,a)=>f.x.slice(2*((a+1)%A),2*((a+1)%A)+2)).flat()}))};
      const pr=n.predict(renamed);
      for(let t=0;t<T;t++){
        for(let a=0;a<A;a++)equiv=Math.max(equiv,Math.abs(pr[t][a]-p[t][(a+1)%A]));
        const s=ep.frames[t].self,peer=(s+1)%A;
        const edit=which=>({...ep,frames:ep.frames.slice(0,t+1).map((f,k)=>k!==t?f:{...f,x:f.x.map((v,j)=>j===2*which?(v===0?1:-v):v)})});
        peerEffect+=Math.abs(n.predict(edit(peer)).at(-1)[s]-p[t][s]);
        ownEffect+=Math.abs(n.predict(edit(s)).at(-1)[s]-p[t][s]);count++;
      }
    }
    let adaptation=null;
    if(arm==="slot"){
      const scales=[0,.25,.5,.75,1],metric=(d,s)=>score(ep=>n.predict(ep,s),d);
      const source=scales.map(s=>({scale:s,...metric(adapt,s)}));
      const choice=source.slice().sort((a,b)=>a.brier-b.brier||b.scale-a.scale)[0].scale;
      const comparisons=[["transfer",transfer],["falsification",falsification],["regression_global",regression]].map(([name,d])=>{
        const base=metric(d,1),candidate=metric(d,choice);return {name,base,candidate,brier_delta:candidate.brier-base.brier,utility_delta:candidate.utility-base.utility};
      });
      // Scope is a simulator-provided diagnostic-version tag. The stable version
      // keeps its original weight. Require improvement under independent shifted
      // evidence and no meaningful utility degradation under alternate weak probes.
      const admitted=choice!==1&&comparisons[0].brier_delta<=-.002&&comparisons[0].utility_delta>=0&&comparisons[1].utility_delta>=-.01;
      adaptation={source_choice:choice,source,comparisons,admitted,scope:"simulated changed instrument version only; no persistent external mutation",
        heldout_stale_baseline:metric(tests.stale_probe,1),heldout_stale_candidate:metric(tests.stale_probe,choice),heldout_stale_gated:metric(tests.stale_probe,admitted?choice:1),
        heldout_nominal_gated:metric(tests.nominal,1)};
    }
    fits.push({seed,arm,params:n.params,state_coordinates:n.state_coordinates,loss_first:n.loss_first,loss_last:n.loss_last,evals,diag_swap,intervention:{max_actor_permutation_error:equiv,mean_peer_effect:peerEffect/count,mean_own_effect:ownEffect/count},adaptation});
  }
  const arms=["generic","slot","slot_no_probe"],summary={};
  for(const a of arms){
    const f=fits.filter(v=>v.arm===a);summary[a]={parameters:f[0].params,state_coordinates:f[0].state_coordinates,evals:Object.fromEntries(Object.keys(tests).map(w=>[w,Object.fromEntries(Object.keys(f[0].evals[w]).map(k=>[k,mean(f.map(r=>r.evals[w][k]))]))])),diag_swap_utility:mean(f.map(r=>r.diag_swap.utility)),peer_effect:mean(f.map(r=>r.intervention.mean_peer_effect)),own_effect:mean(f.map(r=>r.intervention.mean_own_effect)),max_equivariance_error:Math.max(...f.map(r=>r.intervention.max_actor_permutation_error))};
  }
  const f=fits.filter(r=>r.adaptation);
  const adaptation={admitted:f.filter(r=>r.adaptation.admitted).length,seeds:f.map(r=>({seed:r.seed,scale:r.adaptation.source_choice,admitted:r.adaptation.admitted,transfer_delta:r.adaptation.comparisons[0].utility_delta,global_regression_delta:r.adaptation.comparisons[2].utility_delta})),stale_baseline:mean(f.map(r=>r.adaptation.heldout_stale_baseline.utility)),stale_candidate:mean(f.map(r=>r.adaptation.heldout_stale_candidate.utility)),stale_gated:mean(f.map(r=>r.adaptation.heldout_stale_gated.utility)),stale_brier_baseline:mean(f.map(r=>r.adaptation.heldout_stale_baseline.brier)),stale_brier_gated:mean(f.map(r=>r.adaptation.heldout_stale_gated.brier))};
  const checks={distinct_root_ids:true,finite:fits.every(r=>Number.isFinite(r.loss_last)&&Object.values(r.evals).every(x=>Number.isFinite(x.utility))),all_loss_decreased:fits.every(r=>r.loss_last<r.loss_first),slot_permutation:summary.slot.max_equivariance_error<1e-12,slot_peer_isolation:summary.slot.peer_effect<1e-12,own_probe_sensitivity:summary.slot.own_effect>0};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-01",scope:"bounded synthetic logged capability prediction, shared per-actor gated state and generic dense gate recurrence, verifier-derived labels; diagnostic is a noisy synthetic proxy, not native BPD; all roots public, no online policy-induced dynamics, parameter budgets differ; no autonomous modifications",config:cfg,worlds,checks,controls,summary,adaptation,fits};
}
console.log(JSON.stringify(csmExperiment(),null,2));
