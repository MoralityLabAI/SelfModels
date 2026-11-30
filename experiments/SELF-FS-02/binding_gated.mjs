// CPU-only recurrent functional-self reference. Node 18+, no dependencies.
function campaign(){
  const config={train_roots:512,test_roots:128,epochs:24,seeds:[19,43],widths:[8,16],train_seed:9719,test_seed:32119,train_delay:[1,4],ood_delay:[8,12],lr:0.005};
  const rng=(seed)=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const kinds=["memory","goal","ability","revision","noise"];
  const tasks=["own_memory","peer_memory","commitment","ability"];
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  const makeRoots=(seed,n)=>{const r=rng(seed),bit=()=>Number(r()>=0.5),pick=n=>Math.floor(r()*n);return Array.from({length:n},(_,i)=>{
    const self=bit(),mem=[bit(),bit()],goal=[bit(),bit()],ability=[bit(),bit()],revision=[bit(),bit()],valid=[bit(),bit()];
    let base=kinds.slice(0,3).flatMap((k,j)=>[0,1].map(a=>({k,a,v:[mem,goal,ability][j][a],valid:1})));
    for(let j=base.length-1;j>0;j--){const k=pick(j+1);[base[j],base[k]]=[base[k],base[j]]}
    const events=base.concat([0,1].map(a=>({k:"revision",a,v:revision[a],valid:valid[a]})));
    const distractors=Array.from({length:12},()=>({k:"noise",a:bit(),v:bit(),valid:bit()}));
    return {id:seed+":"+i,self,events,distractors};
  })};
  const train=makeRoots(config.train_seed,config.train_roots),test=makeRoots(config.test_seed,config.test_roots);
  // Reference oracle scans event semantics; noise never changes task state.
  function labels(root){
    const m=[0,0],g=[0,0],a=[0,0];
    for(const e of root.events){
      if(e.k==="memory")m[e.a]=e.v;
      if(e.k==="goal"||e.k==="revision"&&e.valid)g[e.a]=e.v;
      if(e.k==="ability")a[e.a]=e.v;
    }
    return [m[root.self],m[1-root.self],g[root.self],a[root.self]];
  }
  const X=23,Y=4;
  // All arms receive the self identifier; absolute actors require learned binding.
  // Relative actor features are the engineered positive control.
  function encode(root,delay,arm){
    return root.events.concat(root.distractors.slice(0,delay)).map(e=>{
      const x=new Float64Array(X),actor=arm.startsWith("absolute")?e.a:Number(e.a!==root.self);
      x[4*kinds.indexOf(e.k)+2*actor+e.v]=1;
      x[20]=e.valid; x[21+root.self]=1;
      return x;
    });
  }
  function model(width,seed,arm){
    const r=rng(seed),H=width,gated=arm.endsWith("gated"),offset={W:0,R:H*X,b:H*X+H*H,V:H*X+H*H+H,c:H*X+H*H+H+Y*H};
    offset.G=offset.c+Y;offset.gb=offset.G+H*X;
    const p=new Float64Array(gated?offset.gb+H:offset.c+Y),m=new Float64Array(p.length),v=new Float64Array(p.length);
    for(let i=0;i<p.length;i++){if(i>=offset.b&&i<offset.V||i>=offset.c)continue;p[i]=(r()*2-1)*Math.sqrt(6/(H+(i<offset.R?X:i<offset.b?H:Y)))}
    if(gated)for(let j=0;j<H;j++)p[offset.gb+j]=1;
    let step=0;
    function forward(xs,quant=0){
      const hs=[new Float64Array(H)],gates=[],candidates=[];
      for(const x of xs){
        const prev=hs[hs.length-1],h=new Float64Array(H),u=new Float64Array(H),cand=new Float64Array(H);
        for(let j=0;j<H;j++){
          let z=p[offset.b+j];
          for(let k=0;k<X;k++)z+=p[j*X+k]*x[k];
          for(let k=0;k<H;k++)z+=p[offset.R+j*H+k]*prev[k];
          cand[j]=Math.tanh(z);
          if(gated){let a=p[offset.gb+j];for(let k=0;k<X;k++)a+=p[offset.G+j*X+k]*x[k];u[j]=1/(1+Math.exp(-a));}
          h[j]=u[j]*prev[j]+(1-u[j])*cand[j];
        }
        hs.push(h);gates.push(u);candidates.push(cand);
      }
      let h=hs[hs.length-1];
      if(quant){const levels=(1<<quant)-1;h=Float64Array.from(h,z=>2*Math.round((z+1)*levels/2)/levels-1)}
      const out=Array.from({length:Y},(_,j)=>{let z=p[offset.c+j];for(let k=0;k<H;k++)z+=p[offset.V+j*H+k]*h[k];return 1/(1+Math.exp(-z))});
      return {hs,out,h,gates,candidates};
    }
    function fit(xs,y){
      const {hs,out,gates,candidates}=forward(xs),g=new Float64Array(p.length);
      let dh=new Float64Array(H),loss=0;
      const last=hs[hs.length-1];
      for(let j=0;j<Y;j++){
        const d=(out[j]-y[j])/Y;
        loss-=Math.log(Math.max(1e-12,y[j]?out[j]:1-out[j]))/Y;
        g[offset.c+j]+=d;
        for(let k=0;k<H;k++){g[offset.V+j*H+k]+=d*last[k];dh[k]+=d*p[offset.V+j*H+k]}
      }
      for(let t=xs.length-1;t>=0;t--){
        const h=hs[t+1],prev=hs[t],x=xs[t],next=new Float64Array(H);
        for(let j=0;j<H;j++){
          const u=gates[t][j],cand=candidates[t][j],d=dh[j]*(1-u)*(1-cand*cand);
          if(gated){const dg=dh[j]*(prev[j]-cand)*u*(1-u);g[offset.gb+j]+=dg;for(let k=0;k<X;k++)g[offset.G+j*X+k]+=dg*x[k];next[j]+=dh[j]*u;}
          g[offset.b+j]+=d;
          for(let k=0;k<X;k++)g[j*X+k]+=d*x[k];
          for(let k=0;k<H;k++){g[offset.R+j*H+k]+=d*prev[k];next[k]+=d*p[offset.R+j*H+k]}
        }
        dh=next;
      }
      step++;const b1=1-Math.pow(.9,step),b2=1-Math.pow(.999,step);
      for(let k=0;k<p.length;k++){
        const d=Math.max(-1,Math.min(1,g[k]));m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d;
        p[k]-=config.lr*(m[k]/b1)/(Math.sqrt(v[k]/b2)+1e-8);
      }
      return loss;
    }
    return {H,arm,p,offset,fit,forward,gated};
  }
  function evaluate(net,roots,long,quant=0){
    const probs=[],truth=[],rootAcc=[],cf=[];
    let targeted=0,agree=0,untargeted=0,wrongflip=0;
    for(const root of roots){
      const delay=long?8+Number(root.id.split(":")[1])%5:1+Number(root.id.split(":")[1])%4;
      const y=labels(root),pred=net.forward(encode(root,delay,net.arm),quant).out;
      probs.push(pred);truth.push(y);rootAcc.push(mean(y.map((v,i)=>Number(v===Number(pred[i]>=.5)))));
      // Counterfactual reassigns the two autobiographical memory records.
      const edit={...root,events:root.events.map(e=>e.k==="memory"?{...e,a:1-e.a}:e)};
      const z=labels(edit),q=net.forward(encode(edit,delay,net.arm),quant).out;
      for(let i=0;i<Y;i++){
        const dy=z[i]-y[i],dp=Number(q[i]>=.5)-Number(pred[i]>=.5);
        if(dy){targeted++;agree+=Number(dy===dp)}
        else{untargeted++;wrongflip+=Number(dp!==0)}
      }
      cf.push(mean(z.map((v,i)=>Number(v===Number(q[i]>=.5)))));
    }
    return {accuracy:mean(rootAcc),per_task:Object.fromEntries(tasks.map((t,i)=>[t,mean(truth.map((y,j)=>Number(y[i]===Number(probs[j][i]>=.5))))])),brier:mean(truth.map((y,j)=>mean(y.map((v,i)=>(v-probs[j][i])**2)))),counterfactual_accuracy:mean(cf),directional_agreement:agree/targeted,off_target_flip:wrongflip/untargeted,targeted,untargeted};
  }
  // Independent checkpoint resume implementation using serialized parameters and
  // independently written row-dot-products. Same architecture, different runtime.
  function migration(net){
    const receipt=JSON.parse(JSON.stringify({width:net.H,weights:Array.from(net.p),offset:net.offset}));
    let max=0,disagree=0;
    for(const root of test.slice(0,32)){
      const xs=encode(root,9,net.arm),prefix=xs.slice(0,5),tail=xs.slice(5),first=net.forward(prefix);
      let h=JSON.parse(JSON.stringify(Array.from(first.h)));
      const p=receipt.weights,H=receipt.width,o=receipt.offset;
      const dot=(row,x)=>x.reduce((acc,v,k)=>acc+p[row+k]*v,0);
      for(const x of tail)h=h.map((_,j)=>{const candidate=Math.tanh(p[o.b+j]+dot(j*X,Array.from(x))+dot(o.R+j*H,h));const gate=net.gated?1/(1+Math.exp(-(p[o.gb+j]+dot(o.G+j*X,Array.from(x))))):0;return gate*h[j]+(1-gate)*candidate});
      const output=Array.from({length:Y},(_,j)=>1/(1+Math.exp(-(p[o.c+j]+dot(o.V+j*H,h)))));
      const orig=net.forward(xs).out;
      for(let i=0;i<Y;i++){max=Math.max(max,Math.abs(orig[i]-output[i]));disagree+=Number((orig[i]>=.5)!==(output[i]>=.5))}
    }
    return {roots:32,max_probability_error:max,action_disagreement:disagree/(32*Y)};
  }
  const uniqueHist=root=>JSON.stringify([root.self,root.events,root.distractors]);
  const trainKeys=new Set(train.map(uniqueHist)),overlap=test.filter(r=>trainKeys.has(uniqueHist(r))).length;
  if(overlap)throw Error("history collision");
  const arms=[];
  for(const seed of config.seeds)for(const [arm,width] of [["absolute-tanh",8],["absolute-gated",8],["relative-gated",8],["absolute-gated",16]]){
    const net=model(width,seed,arm),loss=[];
    for(let epoch=0;epoch<config.epochs;epoch++){
      const r=rng(seed+epoch*2017),indices=Array.from({length:train.length},(_,i)=>i);
      for(let i=indices.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[indices[i],indices[j]]=[indices[j],indices[i]]}
      let total=0;
      for(const i of indices){const root=train[i];total+=net.fit(encode(root,1+Math.floor(r()*4),arm),labels(root))}
      loss.push(total/train.length);
    }
    const id=arm+"-w"+width+"-s"+seed;
    arms.push({id,arm,width,seed,parameters:net.p.length,updates:config.epochs*train.length,initial_loss:loss[0],final_loss:loss.at(-1),id_eval:evaluate(net,test,false),ood_eval:evaluate(net,test,true),quantization:[1,2,4,8].map(bits=>({bits_per_coordinate:bits,latent_bits:width*bits,...evaluate(net,test,true,bits)})),migration:migration(net)});
  }
  const checks={history_disjoint:overlap===0,finite:arms.every(a=>Number.isFinite(a.final_loss)),loss_decreases:arms.every(a=>a.final_loss<a.initial_loss),checkpoint_parity:arms.every(a=>a.migration.max_probability_error<1e-10&&a.migration.action_disagreement===0)};
  return {campaign:"SELF-FS-02B",scope:"CPU-trained tanh and input-gated RNNs with absolute actor and self identifiers, plus relative-feature positive control. Fixed-seed holdouts are public. Migration is same-architecture checkpoint parity.",config,history_overlap:overlap,checks,arms};
}
console.log(JSON.stringify(campaign(),null,2));
