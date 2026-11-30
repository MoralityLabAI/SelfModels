// KC17: CPU training of recurrent models with held-out behavioral classes.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp17(){
 const cfg=[
 {name:"attainable-sparse",q:[10,17,24],a:[3,7],weights:[2,3,5,7,11,13],max_length:5},
 {name:"attainable-clustered",q:[20,21,22,23,24],a:[1,2,3],weights:[2,3,5,7,11,13],max_length:5}
 ];
 const widths=[4,8,16],arms=["decision","cone","behavior"],seeds=[20271,70001,130003],precisions=[0,4,8],H=4,steps=320,batch=8,auxDraws=3,auxWeight=.65,lr=.009;
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function shuffle(a,r){const b=a.slice();for(let i=b.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[b[i],b[j]]=[b[j],b[i]]}return b}
 const sigmoid=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
 const bit=(m,t)=>(m>>>t)&1;
 function prepare(p){
  const d=Math.max(...p.q)+1,mask=(2**d-1)>>>0,A=p.a.length,Q=p.q.length;
  const advance=(m,a)=>(m|(m<<a))&mask;
  const support=w=>w.reduce((m,a)=>advance(m,a),1);
  const roots=new Set();function rec(w,i){roots.add(support(w));if(w.length===p.max_length)return;for(let j=i;j<p.weights.length;j++)rec([...w,p.weights[j]],j)}rec([],0);
  const cones=[p.q.slice().sort((a,b)=>a-b)];
  for(let k=1;k<=H;k++){const s=new Set(cones[k-1]);for(const t of cones[k-1])for(const a of p.a)if(t>=a)s.add(t-a);cones.push(Array.from(s).sort((a,b)=>a-b))}
  const futures=[[]];
  function futureRec(seq,i){if(seq.length===H)return;for(let j=i;j<A;j++){const s=[...seq,j];futures.push(s);futureRec(s,j)}}futureRec([],0);
  futures.sort((x,y)=>x.length-y.length||x.join(",").localeCompare(y.join(","),"en"));
  const after=(m,seq)=>seq.reduce((z,a)=>advance(z,p.a[a]),m);
  const qs=m=>p.q.map(t=>bit(m,t));
  const signatureCache=Array.from({length:H+1},()=>new Map());
  function signature(m,k){const c=signatureCache[k];if(c.has(m))return c.get(m);let s="";for(const f of futures){if(f.length>k)break;s+=qs(after(m,f)).join("")}c.set(m,s);return s}
  const groups=new Map();
  for(const m of roots){const s=signature(m,H);if(!groups.has(s))groups.set(s,[]);groups.get(s).push(m)}
  const groupKeys=shuffle(Array.from(groups.keys()),rng(14329+A)),nTrain=Math.floor(.75*groupKeys.length),trainClass=new Set(groupKeys.slice(0,nTrain));
  const train=[],test=[];
  for(const [sig,ms] of groups)for(const m of ms)(trainClass.has(sig)?train:test).push(m);
  check(train.length+test.length===roots.size&&test.every(m=>!trainClass.has(signature(m,H))),"root class leakage");
  const histories=[];function historyRec(seq){if(seq.length===H){histories.push(seq);return}for(let a=0;a<A;a++)historyRec([...seq,a])}historyRec([]);
  const order=shuffle(histories,rng(49157+A)),histTrain=order.slice(0,Math.floor(order.length*.65)),histTest=order.slice(Math.floor(order.length*.65));
  const hs=new Set(histTrain.map(x=>x.join(",")));check(histTest.every(x=>!hs.has(x.join(","))),"history leakage");
  const trainEval=shuffle(train,rng(12347+A)).slice(0,Math.min(48,train.length));
  const testEval=test.slice();
  const rootBits=new Map(Array.from(roots,m=>[m,Float64Array.from({length:d},(_,i)=>bit(m,i)?1:-1)]));
  const dataCache=new Map();
  function data(m,k){
   const key=m+":"+k;let v=dataCache.get(key);if(v)return v;
   const y=qs(m),auxCone=cones[k].filter(t=>!p.q.includes(t)).map(t=>[t,bit(m,t)]),auxBehavior=[];
   for(let i=1;i<futures.length;i++){const f=futures[i];if(f.length>k)break;const z=after(m,f);for(let j=0;j<Q;j++)auxBehavior.push([(i-1)*Q+j,bit(z,p.q[j])])}
   v={y,auxCone,auxBehavior};dataCache.set(key,v);return v
  }
  return {d,A,Q,advance,after,qs,signature,train,test,trainEval,testEval,histTrain,histTest,rootBits,data,behaviorDim:(futures.length-1)*Q,coneDim:d,
    split:{distinct_root_masks:roots.size,behavior_classes:groups.size,train_classes:nTrain,test_classes:groups.size-nTrain,train_roots:train.length,test_roots:test.length,train_histories:histTrain.length,test_histories:histTest.length,train_eval_roots:trainEval.length,behavior_coordinates:(futures.length-1)*Q,cone_coordinates:cones[H].length,query_count:Q}}
 }
 function trainModel(p,data,w,arm,seed){
  const {d,A,Q}=data,auxDim=arm==="cone"?data.coneDim:arm==="behavior"?data.behaviorDim:0;
  let length=0;
  const alloc=n=>{const start=length;length+=n;return start};
  const E=alloc(w*d),eb=alloc(w),R=alloc(w*w),U=alloc(w*A),rb=alloc(w),O=alloc(Q*w),ob=alloc(Q),P=alloc(auxDim*w),pb=alloc(auxDim),inferenceParams=P;
  const v=new Float64Array(length),g=new Float64Array(length),m1=new Float64Array(length),m2=new Float64Array(length);
  const init=rng(seed+1009*w),sampler=rng(seed+400003),auxRng=rng(seed+900007);
  const initBlock=(start,n,scale)=>{for(let i=0;i<n;i++)v[start+i]=(init()*2-1)*scale};
  initBlock(E,w*d,Math.sqrt(6/(w+d)));initBlock(R,w*w,.7*Math.sqrt(6/(2*w)));initBlock(U,w*A,Math.sqrt(6/(w+A)));initBlock(O,Q*w,Math.sqrt(6/(w+Q)));if(auxDim)initBlock(P,auxDim*w,Math.sqrt(6/(w+auxDim)));
  const latent=()=>new Float64Array(w);
  function quant(h,p){if(p){const scale=(2**(p-1))-1;for(let i=0;i<w;i++)h[i]=Math.round(Math.max(-1,Math.min(1,h[i]))*scale)/scale}return h}
  function encode(root,precision=0){const x=data.rootBits.get(root),h=latent();for(let i=0;i<w;i++){let s=v[eb+i],o=E+i*d;for(let j=0;j<d;j++)s+=v[o+j]*x[j];h[i]=Math.tanh(s)}return quant(h,precision)}
  function transition(h,a,precision=0){const out=latent();for(let i=0;i<w;i++){let s=v[rb+i]+v[U+i*A+a],o=R+i*w;for(let j=0;j<w;j++)s+=v[o+j]*h[j];out[i]=Math.tanh(s)}return quant(out,precision)}
  function logits(h,start,bias,j){let s=v[bias+j],o=start+j*w;for(let i=0;i<w;i++)s+=v[o+i]*h[i];return s}
  function backwardHead(h,dh,start,bias,j,y,weight){const s=logits(h,start,bias,j),e=(sigmoid(s)-y)*weight,o=start+j*w;g[bias+j]+=e;for(let i=0;i<w;i++){g[o+i]+=e*h[i];dh[i]+=e*v[o+i]}return weight*(Math.max(s,0)-s*y+Math.log1p(Math.exp(-Math.abs(s))))}
  function example(root,seq){
   const hs=[encode(root)],masks=[root],dh=Array.from({length:H+1},latent);let loss=0;
   for(let d=1;d<=H;d++){hs.push(transition(hs[d-1],seq[d-1]));masks.push(data.advance(masks[d-1],p.a[seq[d-1]]))}
   for(let d=0;d<=H;d++){
    const item=data.data(masks[d],H-d);
    for(let j=0;j<Q;j++)loss+=backwardHead(hs[d],dh[d],O,ob,j,item.y[j],1/Q);
    if(auxDim&&d<H){
     const targets=arm==="cone"?item.auxCone:item.auxBehavior;
     for(let k=0;k<auxDraws;k++){const t=targets[Math.floor(auxRng()*targets.length)];check(!!t,"missing aux target");backwardHead(hs[d],dh[d],P,pb,t[0],t[1],auxWeight/auxDraws)}
    }
   }
   for(let d=H;d>=0;d--){
    const h=hs[d],dZ=dh[d];
    for(let i=0;i<w;i++)dZ[i]*=1-h[i]*h[i];
    if(d===0){const x=data.rootBits.get(root);for(let i=0;i<w;i++){const e=dZ[i],o=E+i*data.d;g[eb+i]+=e;for(let j=0;j<data.d;j++)g[o+j]+=e*x[j]}}
    else {const prev=hs[d-1],prevGrad=dh[d-1],a=seq[d-1];for(let i=0;i<w;i++){const e=dZ[i],o=R+i*w;g[rb+i]+=e;g[U+i*A+a]+=e;for(let j=0;j<w;j++){g[o+j]+=e*prev[j];prevGrad[j]+=e*v[o+j]}}}
   }
   return loss/(H+1)
  }
  let startLoss=0,endLoss=0;
  const losses=[];
  for(let t=1;t<=steps;t++){
   g.fill(0);let loss=0;
   for(let b=0;b<batch;b++){const root=data.train[Math.floor(sampler()*data.train.length)],seq=data.histTrain[Math.floor(sampler()*data.histTrain.length)];loss+=example(root,seq)}
   const rate=lr*(t>steps*.8?.45:1),b1=1-Math.pow(.9,t),b2=1-Math.pow(.999,t);
   for(let i=0;i<length;i++){const z=g[i]/(batch*(H+1));m1[i]=.9*m1[i]+.1*z;m2[i]=.999*m2[i]+.001*z*z;v[i]-=rate*(m1[i]/b1)/(Math.sqrt(m2[i]/b2)+1e-8)}
   if(t<=32)startLoss+=loss/batch/32;if(t>steps-32)endLoss+=loss/batch/32;
   if(t%80===0)losses.push(loss/batch)
  }
  check(v.every(Number.isFinite),"nonfinite training");
  function evaluate(roots,hist,precision,collision=false){
   let correct=0,n=0,vectors=0,nvectors=0,traj=0,ntraj=0,terminal=0,nterminal=0;
   const collisions=Array.from({length:H+1},()=>new Map()),byClass=Array.from({length:H+1},()=>new Map());
   for(const root of roots)for(const seq of hist){
    let h=encode(root,precision),m=root,all=true;
    for(let d=0;d<=H;d++){
     const y=data.data(m,H-d).y;let ok=true;
     for(let j=0;j<Q;j++){const z=+(logits(h,O,ob,j)>=0);correct+=+(z===y[j]);n++;ok&&=z===y[j]}
     vectors+=+ok;nvectors++;all&&=ok;
     if(d===H){terminal+=+ok;nterminal++}
     if(collision&&precision){
      const scale=(2**(precision-1))-1,key=Array.from(h,x=>Math.round(x*scale)).join(","),sig=data.signature(m,H-d);
      let codes=collisions[d].get(key);if(!codes)collisions[d].set(key,codes=new Set());codes.add(sig);
      let classes=byClass[d].get(sig);if(!classes)byClass[d].set(sig,classes=new Set());classes.add(key)
     }
     if(d<H){h=transition(h,seq[d],precision);m=data.advance(m,p.a[seq[d]])}
    }
    traj+=+all;ntraj++
   }
   return {bits_correct:correct,bits_total:n,bit_accuracy:correct/n,vectors_correct:vectors,vectors_total:nvectors,vector_accuracy:vectors/nvectors,trajectory_correct:traj,trajectory_total:ntraj,trajectory_accuracy:traj/ntraj,terminal_correct:terminal,terminal_total:nterminal,terminal_accuracy:terminal/nterminal,
    collision:collision&&precision?collisions.map((c,d)=>({depth:d,codes:c.size,conflicting_codes:Array.from(c.values()).filter(s=>s.size>1).length,classes:byClass[d].size,max_codes_per_class:Math.max(0,...Array.from(byClass[d].values(),s=>s.size))})):null}
  }
  const evals=precisions.map(precision=>({precision,
    train_roots_heldout_histories:evaluate(data.trainEval,data.histTest,precision),
    unseen_classes_train_histories:evaluate(data.testEval,data.histTrain,precision),
    unseen_classes_heldout_histories:evaluate(data.testEval,data.histTest,precision,true)}));
  const fingerprint=Array.from(v.slice(0,8),x=>Math.round(x*1e9));
  return {w,arm,seed,inference_params:inferenceParams,training_params:length,latent_payload_bits:{float64:w*64,int4:w*4,int8:w*8},startLoss,endLoss,losses,fingerprint,evals}
 }
 function campaign(p){
  const data=prepare(p),runs=[];
  for(const w of widths)for(const seed of seeds)for(const arm of arms)runs.push(trainModel(p,data,w,arm,seed));
  const means=[];
  for(const w of widths)for(const arm of arms)for(const precision of precisions){
   const selected=runs.filter(r=>r.w===w&&r.arm===arm),rows=selected.map(r=>r.evals.find(e=>e.precision===precision)),part=x=>rows.map(r=>r[x]);
   const avg=(x,k)=>mean(part(x).map(r=>r[k]));
   const split=x=>({bit:avg(x,"bit_accuracy"),vector:avg(x,"vector_accuracy"),trajectory:avg(x,"trajectory_accuracy"),terminal:avg(x,"terminal_accuracy")});
   const a=part("unseen_classes_heldout_histories");
   means.push({w,arm,precision,inference_params:selected[0].inference_params,training_params:selected[0].training_params,
      history_only:split("train_roots_heldout_histories"),class_only:split("unseen_classes_train_histories"),both:split("unseen_classes_heldout_histories"),
      both_vector_by_seed:a.map(r=>r.vector_accuracy),both_trajectory_by_seed:a.map(r=>r.trajectory_accuracy),
      conflicting_codes:precision?sum(a.flatMap(r=>r.collision.map(x=>x.conflicting_codes))):null,
      codes:precision?sum(a.flatMap(r=>r.collision.map(x=>x.codes))):null,
      startLoss:mean(selected.map(r=>r.startLoss)),endLoss:mean(selected.map(r=>r.endLoss))})
  }
  return {...p,split:data.split,means,runs}
 }
 return {schema:"kernel-comp-17/v1",scope:"offline learned recurrent subset-sum quotient",H,widths,arms,seeds,precisions,steps,batch,auxDraws,auxWeight,lr,families:cfg.map(campaign)}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp17();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.families.map(f=>({name:f.name,split:f.split,means:f.means})),null,2));}
