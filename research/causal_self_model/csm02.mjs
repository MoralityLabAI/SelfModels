// CSM-02/03: matched query-conditioned recurrent predictors; Node 18+.
function csm02(){
  const cfg={actors:3,hidden:3,trainRoots:192,steps:20,epochs:14,evalRoots:144,seeds:[211,223,227,229,233,239],lr:.005,fallback:.76};
  const A=cfg.actors,H=cfg.hidden,X=10,Y=1,T=cfg.steps;
  const laws={independent:{coupled:false,hazard:.06,error:0,probe:.84},coupled:{coupled:true,hazard:.08,error:.08,probe:.84},weak_coupling:{coupled:true,hazard:.08,error:.28,probe:.84},fast_coupled:{coupled:true,hazard:.20,error:.08,probe:.84},coupled_stale:{coupled:true,hazard:.08,error:.08,probe:.52}};
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
  const sigmoid=x=>1/(1+Math.exp(-x));
  const clip=p=>Math.max(1e-9,Math.min(1-1e-9,p));
  const nll=(p,y)=>-Math.log(clip(y?p:1-p));
  const bits=(m,k)=>Array.from({length:k},(_,i)=>(m>>i)&1);
  function generate(seed,n,world){
    const law=laws[world],r=rng(seed),bit=()=>Number(r()<.5),noise=(b,p)=>r()<p?1-b:b;
    return Array.from({length:n},(_,i)=>{
      let global=bit(),state=Array.from({length:A},()=>law.coupled?noise(global,law.error):bit());
      const self=Math.floor(r()*A),frames=[];
      for(let t=0;t<T;t++){
        const old=state.slice();
        global=noise(global,law.hazard);
        state=law.coupled?Array.from({length:A},()=>noise(global,law.error)):state.map(v=>noise(v,law.hazard));
        const evidence=Array(2*A).fill(0),di=Math.floor(r()*A),fi=Math.floor(r()*A);
        evidence[2*di]=2*noise(state[di],1-law.probe)-1;
        if(t&&r()<.8)evidence[2*fi+1]=2*old[fi]-1;
        const attempts=Array.from({length:A},bit),outcomes=attempts.map((a,j)=>Number(a===state[j]));
        const y=attempts.map((a,j)=>outcomes[j]?a:1-a);
        if(y.some((v,j)=>v!==state[j]))throw Error("verifier mismatch");
        frames.push({x:evidence,y,self,coupled:Number(law.coupled)});
      }
      return {id:seed+":"+i,world,frames};
    });
  }
  const train=[...generate(51001,cfg.trainRoots/2,"independent"),...generate(52001,cfg.trainRoots/2,"coupled")];
  const test=Object.fromEntries(Object.keys(laws).map((w,i)=>[w,generate(61001+i*1000,cfg.evalRoots,w)]));
  const trainKeys=new Set(train.map(e=>JSON.stringify(e.frames.map(f=>[f.x,f.self,f.coupled]))));
  const observed=new Set(trainKeys),counts={train:train.length};
  for(const [w,eps] of Object.entries(test)){
    counts[w]=eps.length;
    for(const ep of eps){const k=JSON.stringify(ep.frames.map(f=>[f.x,f.self,f.coupled]));if(observed.has(k))throw Error("observed history overlap");observed.add(k)}
  }
  const names=["absolute","relative","scoped","local"];
  // Same parameter layout, recurrent state count, training labels, optimizer steps,
  // batch dimensions, and sequence lengths. Relative reordering is invertible
  // given the actor ID. Scoped and local arms explicitly mask peer observations.
  function encode(ep,actor,arm){
    return ep.frames.map(f=>{
      let data=arm==="absolute"?f.x.slice():Array.from({length:A},(_,j)=>f.x.slice(2*((actor+j)%A),2*((actor+j)%A)+2)).flat();
      if(arm==="local"||(arm==="scoped"&&!f.coupled))data=data.map((v,j)=>j<2?v:0);
      return [...data,...Array.from({length:A},(_,j)=>Number(j===actor)),f.coupled];
    });
  }
  function model(seed){
    const r=rng(seed);
    const at={W:0,R:H*X,b:H*X+H*H,G:H*X+H*H+H,g:2*H*X+H*H+H,V:2*H*X+H*H+2*H};
    at.c=at.V+H;const P=at.c+1,p=new Float64Array(P),m=new Float64Array(P),v=new Float64Array(P);
    for(let i=0;i<P;i++){if(i>=at.b&&i<at.G||i>=at.g&&i<at.V||i===at.c)continue;p[i]=(r()*2-1)*Math.sqrt(6/(H+X))}
    for(let j=0;j<H;j++)p[at.g+j]=.4;
    let steps=0;
    function forward(xs,quant=0){
      const hs=[new Float64Array(H)],cs=[],us=[],ps=[];
      const levels=(1<<quant)-1;
      for(const x of xs){
        const prev=hs.at(-1),h=new Float64Array(H),c=new Float64Array(H),u=new Float64Array(H);
        for(let j=0;j<H;j++){
          let z=p[at.b+j],g=p[at.g+j];
          for(let k=0;k<X;k++){z+=p[j*X+k]*x[k];g+=p[at.G+j*X+k]*x[k]}
          for(let k=0;k<H;k++)z+=p[at.R+j*H+k]*prev[k];
          c[j]=Math.tanh(z);u[j]=sigmoid(g);h[j]=u[j]*prev[j]+(1-u[j])*c[j];
          if(quant)h[j]=2*Math.round((h[j]+1)*levels/2)/levels-1;
        }
        let z=p[at.c];for(let j=0;j<H;j++)z+=p[at.V+j]*h[j];
        hs.push(h);cs.push(c);us.push(u);ps.push(sigmoid(z));
      }
      return {hs,cs,us,ps};
    }
    function accumulate(xs,ys,grad){
      const {hs,cs,us,ps}=forward(xs);let dh=new Float64Array(H),loss=0;
      for(let t=xs.length-1;t>=0;t--){
        const h=hs[t+1],prev=hs[t],c=cs[t],u=us[t],x=xs[t],next=new Float64Array(H);
        loss+=nll(ps[t],ys[t])/T;const d=(ps[t]-ys[t])/T;
        grad[at.c]+=d;
        for(let k=0;k<H;k++){grad[at.V+k]+=d*h[k];dh[k]+=d*p[at.V+k]}
        for(let j=0;j<H;j++){
          const dc=dh[j]*(1-u[j])*(1-c[j]*c[j]),du=dh[j]*(prev[j]-c[j])*u[j]*(1-u[j]);
          grad[at.b+j]+=dc;grad[at.g+j]+=du;next[j]+=dh[j]*u[j];
          for(let k=0;k<X;k++){grad[j*X+k]+=dc*x[k];grad[at.G+j*X+k]+=du*x[k]}
          for(let k=0;k<H;k++){grad[at.R+j*H+k]+=dc*prev[k];next[k]+=dc*p[at.R+j*H+k]}
        }
        dh=next;
      }
      return loss;
    }
    function fit(ep,arm){
      const grad=new Float64Array(P);let loss=0;
      for(let actor=0;actor<A;actor++)loss+=accumulate(encode(ep,actor,arm),ep.frames.map(f=>f.y[actor]),grad)/A;
      steps++;for(let k=0;k<P;k++){
        const d=Math.max(-1,Math.min(1,grad[k]/A));m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d;
        p[k]-=cfg.lr*(m[k]/(1-.9**steps))/(Math.sqrt(v[k]/(1-.999**steps))+1e-8);
      }
      return loss;
    }
    return {P,fit,forward,weights:()=>Array.from(p)};
  }
  function policy(p){return p>=cfg.fallback?1:1-p>=cfg.fallback?0:2}
  function score(predict,eps){
    return eps.map(ep=>{
      const forecasts=predict(ep),metrics=ep.frames.map((f,t)=>{
        const p=forecasts[t],y=f.y[f.self],a=policy(p);
        return {brier:(p-y)**2,logloss:nll(p,y),utility:a===2?cfg.fallback:Number(a===y),accuracy:Number(Number(p>=.5)===y),fallback:Number(a===2)};
      });
      return Object.fromEntries(Object.keys(metrics[0]).map(k=>[k,avg(metrics.map(m=>m[k]))]));
    });
  }
  const summarize=rows=>Object.fromEntries(Object.keys(rows[0]).map(k=>[k,avg(rows.map(r=>r[k]))]));
  function exact(ep){
    const law=laws[ep.world],K=law.coupled?2*A+0:0; // enumerate joint states including common regime
    const states=law.coupled?Array.from({length:16},(_,m)=>({g:(m>>3)&1,z:bits(m,A)})):Array.from({length:8},(_,m)=>({g:0,z:bits(m,A)}));
    const initial=s=>law.coupled?.5*s.z.reduce((v,b)=>v*(b===s.g?1-law.error:law.error),1):1/8;
    const trans=states.map(s=>states.map(t=>law.coupled?(s.g===t.g?1-law.hazard:law.hazard)*t.z.reduce((v,b)=>v*(b===t.g?1-law.error:law.error),1):s.z.reduce((v,b,i)=>v*(b===t.z[i]?1-law.hazard:law.hazard),1)));
    let p=states.map(initial);
    const norm=q=>{const total=q.reduce((a,b)=>a+b,0);if(!(total>0))throw Error("zero likelihood");return q.map(x=>x/total)};
    return ep.frames.map(f=>{
      p=norm(p.map((v,i)=>v*states[i].z.reduce((s,b,a)=>s*Number(f.x[2*a+1]===0||f.x[2*a+1]===2*b-1),1)));
      p=states.map((_,j)=>p.reduce((a,b,i)=>a+b*trans[i][j],0));
      p=norm(p.map((v,i)=>v*states[i].z.reduce((s,b,a)=>s*(f.x[2*a]===0?1:f.x[2*a]===2*b-1?law.probe:1-law.probe),1)));
      return p.reduce((v,q,i)=>v+q*states[i].z[f.self],0);
    });
  }
  const bayes=Object.fromEntries(Object.entries(test).map(([w,eps])=>[w,summarize(score(exact,eps))]));
  const fits=[];
  for(const seed of cfg.seeds)for(const arm of names){
    const n=model(seed),r=rng(seed+900),loss=[];
    for(let epoch=0;epoch<cfg.epochs;epoch++){
      const order=Array.from({length:train.length},(_,i)=>i);
      for(let i=order.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
      loss.push(avg(order.map(i=>n.fit(train[i],arm))));
    }
    const predict=(ep,q=0)=>n.forward(encode(ep,ep.frames[0].self,arm),q).ps;
    const evals=Object.fromEntries(Object.entries(test).map(([w,eps])=>[w,summarize(score(predict,eps))]));
    const quantized=Object.fromEntries([1,2,4,8].map(q=>[q,Object.fromEntries(["independent","coupled","weak_coupling"].map(w=>[w,summarize(score(ep=>predict(ep,q),test[w]))]))]));
    const interventions={};
    for(const w of ["independent","coupled"]){
      let peer=0,own=0,rename=0,changes=0,count=0;
      for(const ep of test[w].slice(0,48)){
        const p=predict(ep),renamed={...ep,frames:ep.frames.map(f=>({...f,self:(f.self+1)%A,x:Array.from({length:A},(_,a)=>f.x.slice(2*((a+A-1)%A),2*((a+A-1)%A)+2)).flat()}))};
        const q=predict(renamed);
        for(let t=0;t<T;t++){
          rename+=Math.abs(p[t]-q[t]);
          const s=ep.frames[t].self,peerActor=(s+1)%A;
          const edit=a=>({...ep,frames:ep.frames.slice(0,t+1).map((f,k)=>k===t?{...f,x:f.x.map((v,j)=>j===2*a?(v===0?1:-v):v)}:f)});
          const pp=predict(edit(peerActor)).at(-1),po=predict(edit(s)).at(-1);
          peer+=Math.abs(pp-p[t]);own+=Math.abs(po-p[t]);changes+=Number(policy(pp)!==policy(p[t]));count++;
        }
      }
      interventions[w]={peer_effect:peer/count,own_effect:own/count,actor_rename_error:rename/count,peer_action_change_rate:changes/count,n:count};
    }
    fits.push({seed,arm,parameters:n.P,state_coordinates:A*H,optimizer_steps:cfg.epochs*train.length,first_loss:loss[0],final_loss:loss.at(-1),evals,quantized,interventions,weights:n.weights()});
  }
  const summary=Object.fromEntries(names.map(a=>{
    const rs=fits.filter(f=>f.arm===a);
    return [a,{parameters:rs[0].parameters,state_coordinates:rs[0].state_coordinates,evals:Object.fromEntries(Object.keys(test).map(w=>[w,summarize(rs.map(r=>r.evals[w]))])),interventions:Object.fromEntries(["independent","coupled"].map(w=>[w,summarize(rs.map(r=>r.interventions[w]))])),quantized:Object.fromEntries([1,2,4,8].map(q=>[q,Object.fromEntries(["independent","coupled","weak_coupling"].map(w=>[w,summarize(rs.map(r=>r.quantized[q][w]))]))]))}];
  }));
  const paired=cfg.seeds.map(seed=>Object.fromEntries(["seed","relative","scoped","local"].map(a=>a==="seed"?[a,seed]:[a,Object.fromEntries(Object.keys(test).map(w=>[w,fits.find(r=>r.seed===seed&&r.arm===a).evals[w].utility-fits.find(r=>r.seed===seed&&r.arm==="absolute").evals[w].utility]))])));
  const checks={equal_parameter_count:new Set(fits.map(f=>f.parameters)).size===1,equal_state_count:new Set(fits.map(f=>f.state_coordinates)).size===1,equal_steps:new Set(fits.map(f=>f.optimizer_steps)).size===1,all_loss_decreased:fits.every(f=>f.final_loss<f.first_loss),no_exact_observed_history_overlap:observed.size===train.length+Object.values(test).reduce((n,a)=>n+a.length,0),local_peer_zero:summary.local.interventions.independent.peer_effect===0&&summary.local.interventions.coupled.peer_effect===0,scoped_independent_peer_zero:summary.scoped.interventions.independent.peer_effect===0};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"CSM-02/03",scope:"actual CPU-trained gated RNNs on public synthetic logged capability histories; equal allocated parameters, recurrent coordinates and optimizer steps; scoped/local mask inactive inputs, so effective capacity differs; no native BPD, online closed-loop or independent task-law confirmation; quantization applied at every transition during inference",config:cfg,laws,root_counts:counts,checks,bayes,summary,paired,fits};
}
console.log(JSON.stringify(csm02(),null,2));
