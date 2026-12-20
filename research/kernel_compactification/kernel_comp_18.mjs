// KC18: learned discrete codes, exact finite transition targets and factorized error diagnostics.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp18(){
 const domains=[
  {name:"attainable-sparse",q:[10,17,24],a:[3,7],weights:[2,3,5,7,11,13],maxLength:5},
  {name:"attainable-clustered",q:[20,21,22,23,24],a:[1,2,3],weights:[2,3,5,7,11,13],maxLength:5}
 ];
 const H=4,widths=[16,32],seeds=[20271,70001,130003],books=["lexicographic","shuffled"],steps=400,batch=8,lr=.012;
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length,nbits=n=>n<=1?0:Math.ceil(Math.log2(n));
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function shuffle(a,r){const b=a.slice();for(let i=b.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[b[i],b[j]]=[b[j],b[i]]}return b}
 const bit=(m,t)=>(m>>>t)&1, sigmoid=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));
 function prepare(p){
  const D=Math.max(...p.q)+1,A=p.a.length,mask=(2**D-1)>>>0,advance=(m,a)=>(m|(m<<p.a[a]))&mask;
  const support=w=>w.reduce((m,a)=>(m|(m<<a))&mask,1);
  const roots=new Set();function rec(w,i){roots.add(support(w));if(w.length===p.maxLength)return;for(let j=i;j<p.weights.length;j++)rec([...w,p.weights[j]],j)}rec([],0);
  const layers=[Array.from(roots)];
  for(let d=1;d<=H;d++){const a=new Set();for(const m of layers[d-1])for(let j=0;j<A;j++)a.add(advance(m,j));layers.push(Array.from(a))}
  const parts=Array(H+1);
  for(let d=H;d>=0;d--){
   const byMask=new Map(),temp=new Map();
   for(const m of layers[d]){
    const out=p.q.map(q=>bit(m,q)).join(""),children=d<H?p.a.map((_,j)=>parts[d+1].byMask.get(advance(m,j))):[];
    check(children.every(c=>c!==undefined),"layer closure");
    // Child class IDs are themselves assigned by sorted signatures.
    const sig=out+"|"+children.map(c=>String(c).padStart(5,"0")).join(",");
    if(!temp.has(sig))temp.set(sig,{sig,out,children,masks:[]});
    temp.get(sig).masks.push(m)
   }
   const classes=Array.from(temp.values()).sort((x,y)=>x.sig<y.sig?-1:x.sig>y.sig?1:0);
   classes.forEach((c,i)=>{c.id=i;for(const m of c.masks)byMask.set(m,i)});
   for(const c of classes)for(const m of c.masks){check(p.q.map(q=>bit(m,q)).join("")===c.out,"output invariant");if(d<H)for(let a=0;a<A;a++)check(parts[d+1].byMask.get(advance(m,a))===c.children[a],"transition invariant")}
   parts[d]={classes,byMask}
  }
  const rootClasses=parts[0].classes,order=shuffle(rootClasses.map(c=>c.id),rng(14329+A)),nTrain=Math.floor(order.length*.75),trainIds=new Set(order.slice(0,nTrain));
  const train=[],warm=[],cold=[];
  for(const c of rootClasses){
   const ms=shuffle(c.masks,rng(23029+A+1009*c.id));
   if(!trainIds.has(c.id))cold.push(...ms);
   else{const hold=ms.length>=2?Math.max(1,Math.floor(ms.length*.25)):0;warm.push(...ms.slice(0,hold));train.push(...ms.slice(hold))}
  }
  const trainSet=new Set(train);
  check(train.length+warm.length+cold.length===roots.size&&warm.every(m=>!trainSet.has(m)&&trainIds.has(parts[0].byMask.get(m)))&&cold.every(m=>!trainIds.has(parts[0].byMask.get(m))),"root split");
  const hist=[];function histRec(s){if(s.length===H){hist.push(s);return}for(let a=0;a<A;a++)histRec([...s,a])}histRec([]);
  const ordered=shuffle(hist,rng(49157+A)),hTrain=ordered.slice(0,Math.floor(ordered.length*.65)),hTest=ordered.slice(Math.floor(ordered.length*.65)),historySet=new Set(hTrain.map(s=>s.join(",")));
  check(hTest.every(s=>!historySet.has(s.join(","))),"history split");
  const edgeSets=Array.from({length:H},()=>new Set());
  const edgeKey=(c,a)=>c*A+a;
  for(const m of train)for(const seq of hTrain){
   let c=parts[0].byMask.get(m);
   for(let d=0;d<H;d++){edgeSets[d].add(edgeKey(c,seq[d]));c=parts[d].classes[c].children[seq[d]]}
  }
  const edges=edgeSets.map((set,d)=>Array.from(set).sort((a,b)=>a-b).map(k=>{const c=Math.floor(k/A),a=k%A;return {d,c,a,next:parts[d].classes[c].children[a]}}));
  check(edges.every(x=>x.length>0),"empty edge training stratum");
  const layerBits=parts.map(l=>nbits(l.classes.length)),B=Math.max(...layerBits);
  const table={state_counts:parts.map(l=>l.classes.length),layer_bits:layerBits,max_bits:B,output_bits:sum(parts.map(l=>l.classes.length*p.q.length)),transition_bits:sum(parts.slice(0,H).map((l,d)=>l.classes.length*A*layerBits[d+1]))};
  const split={roots:roots.size,classes:rootClasses.length,train_classes:trainIds.size,cold_classes:rootClasses.length-trainIds.size,train_roots:train.length,warm_roots:warm.length,cold_roots:cold.length,train_histories:hTrain.length,test_histories:hTest.length,seen_edges:edges.map(x=>x.length),all_edges:parts.slice(0,H).map(l=>l.classes.length*A)};
  return {p,D,A,B,parts,train,warm,cold,hTrain,hTest,edges,edgeSets,edgeKey,table,split};
 }
 function bookFor(data,kind){
  const encode=[],decode=[];
  for(let d=0;d<=H;d++){
   const ids=data.parts[d].classes.map(c=>c.id),codes=kind==="shuffled"?shuffle(ids,rng(93013+1009*d+data.A)):ids.slice();
   encode.push(codes);const inv=Array(ids.length);for(let i=0;i<ids.length;i++)inv[codes[i]]=i;decode.push(inv);
   check(codes.every((x,i)=>inv[x]===i),"codebook bijection");
  }
  return {encode,decode}
 }
 function trainNet(inputDim,outputDim,w,seed,example){
  const I=0,Ib=w*inputDim,O=Ib+w,Ob=O+outputDim*w,L=Ob+outputDim;
  const v=new Float64Array(L),g=new Float64Array(L),m=new Float64Array(L),s=new Float64Array(L),h=new Float64Array(w),err=new Float64Array(w);
  const r=rng(seed),samples=rng(seed+400003);
  for(let i=0;i<Ib;i++)v[i]=(2*r()-1)*Math.sqrt(6/(inputDim+w));
  for(let i=O;i<Ob;i++)v[i]=(2*r()-1)*Math.sqrt(6/(w+outputDim));
  function forward(x){
   for(let i=0;i<w;i++){let z=v[Ib+i],o=i*inputDim;for(let j=0;j<inputDim;j++)z+=v[o+j]*x[j];h[i]=Math.tanh(z)}
  }
  function logit(j){let z=v[Ob+j],o=O+j*w;for(let i=0;i<w;i++)z+=v[o+i]*h[i];return z}
  function learn(x,y){
   forward(x);err.fill(0);let loss=0;
   for(let j=0;j<outputDim;j++){
    const z=logit(j),target=bit(y,j),e=(sigmoid(z)-target)/outputDim,o=O+j*w;
    loss+=(Math.max(z,0)-z*target+Math.log1p(Math.exp(-Math.abs(z))))/outputDim;
    g[Ob+j]+=e;
    for(let i=0;i<w;i++){g[o+i]+=e*h[i];err[i]+=e*v[o+i]}
   }
   for(let i=0;i<w;i++){const e=err[i]*(1-h[i]*h[i]),o=i*inputDim;g[Ib+i]+=e;for(let j=0;j<inputDim;j++)g[o+j]+=e*x[j]}
   return loss
  }
  let first=0,last=0;
  for(let t=1;t<=steps;t++){
   g.fill(0);let loss=0;for(let b=0;b<batch;b++){const x=example(samples);loss+=learn(x.x,x.y)}
   const eta=lr*(t>steps*.8?.4:1),b1=1-.9**t,b2=1-.999**t;
   for(let i=0;i<L;i++){const z=g[i]/batch;m[i]=.9*m[i]+.1*z;s[i]=.999*s[i]+.001*z*z;v[i]-=eta*(m[i]/b1)/(Math.sqrt(s[i]/b2)+1e-8)}
   if(t<=32)first+=loss/batch/32;if(t>steps-32)last+=loss/batch/32;
  }
  check(v.every(Number.isFinite),"nonfinite fit");
  function predict(x){forward(x);let y=0;for(let j=0;j<outputDim;j++)if(logit(j)>=0)y|=1<<j;return y}
  return {predict,params:L,first,last,fingerprint:Array.from(v.slice(0,4),x=>Math.round(x*1e8))}
 }
 function fit(data,kind,w,seed){
  const {D,A,B,parts}=data,book=bookFor(data,kind);
  const rootInput=m=>Float64Array.from({length:D},(_,j)=>bit(m,j)?1:-1);
  const transInput=(d,c,a)=>{
   const x=new Float64Array(B+H+A),code=book.encode[d][c];
   for(let j=0;j<B;j++)x[j]=bit(code,j)?1:-1;
   x[B+d]=1;x[B+H+a]=1;return x
  };
  const encTrain=data.train.map(m=>({x:rootInput(m),y:book.encode[0][parts[0].byMask.get(m)]}));
  const transTrain=data.edges.map(es=>es.map(e=>({x:transInput(e.d,e.c,e.a),y:book.encode[e.d+1][e.next]})));
  // Sample transition depth uniformly, then one observed unique edge.
  const enc=trainNet(D,B,w,seed+1009*w,r=>encTrain[Math.floor(r()*encTrain.length)]);
  const trans=trainNet(B+H+A,B,w,seed+2003*w+70001,r=>{const a=transTrain[Math.floor(r()*H)];return a[Math.floor(r()*a.length)]});
  const decode=(d,z)=>z<book.decode[d].length?book.decode[d][z]:-1;
  const encoder=new Map();for(const [m] of parts[0].byMask)encoder.set(m,decode(0,enc.predict(rootInput(m))));
  // Cache the trained network's outputs solely to accelerate exhaustive
  // evaluation. This cache is not part of the claimed model footprint.
  const learned=parts.slice(0,H).map((p,d)=>p.classes.map(c=>Array.from({length:A},(_,a)=>decode(d+1,trans.predict(transInput(d,c.id,a))))));
  function rootMetrics(ms){let correct=0,invalid=0;for(const m of ms){const c=encoder.get(m);correct+=+(c===parts[0].byMask.get(m));invalid+=+(c<0)}return {n:ms.length,correct,invalid,accuracy:ms.length?correct/ms.length:null}}
  const edgeMetrics={seen:{n:0,correct:0,invalid:0},unseen:{n:0,correct:0,invalid:0},by_depth:[]};
  for(let d=0;d<H;d++){
   const row={d,seen:{n:0,correct:0,invalid:0},unseen:{n:0,correct:0,invalid:0}};
   for(const c of parts[d].classes)for(let a=0;a<A;a++){
    const tag=data.edgeSets[d].has(data.edgeKey(c.id,a))?"seen":"unseen",z=learned[d][c.id][a];
    for(const t of [row[tag],edgeMetrics[tag]]){t.n++;t.correct+=+(z===c.children[a]);t.invalid+=+(z<0)}
   }
   edgeMetrics.by_depth.push(row)
  }
  function evaluate(ms,hs,mode){
   let n=0,allCodes=0,allAnswers=0,states=0,codeCorrect=0,answerCorrect=0,invalidTraj=0;
   for(const m of ms)for(const seq of hs){
    let truth=parts[0].byMask.get(m),c=(mode==="both"||mode==="encoder-only")?encoder.get(m):truth,allC=true,allA=true,bad=false;
    for(let d=0;d<=H;d++){
     states++;const codeOK=c===truth,answerOK=c>=0&&parts[d].classes[c].out===parts[d].classes[truth].out;
     codeCorrect+=+codeOK;answerCorrect+=+answerOK;allC&&=codeOK;allA&&=answerOK;bad||=c<0;
     if(d<H){
      const a=seq[d];truth=parts[d].classes[truth].children[a];
      if(c>=0){
       if(mode==="encoder-only"||mode==="oracle")c=parts[d].classes[c].children[a];
       else if(mode==="memorized")c=data.edgeSets[d].has(data.edgeKey(c,a))?parts[d].classes[c].children[a]:-1;
       else c=learned[d][c][a]
      }
     }
    }
    n++;allCodes+=+allC;allAnswers+=+allA;invalidTraj+=+bad
   }
   return {n,states,exact_code_trajectories:allCodes,exact_answer_trajectories:allAnswers,invalid_trajectories:invalidTraj,code_correct_states:codeCorrect,answer_correct_states:answerCorrect,trajectory_accuracy:n?allAnswers/n:null,code_trajectory_accuracy:n?allCodes/n:null,state_answer_accuracy:states?answerCorrect/states:null}
  }
  const splits=[["warm_heldout",data.warm,data.hTest],["cold_train_history",data.cold,data.hTrain],["cold_heldout",data.cold,data.hTest]];
  const evaluation=Object.fromEntries(splits.map(([name,ms,hs])=>[name,Object.fromEntries(["both","transition-only","encoder-only","memorized","oracle"].map(mode=>[mode,evaluate(ms,hs,mode)]))]));
  for(const v of Object.values(evaluation))check(v.oracle.n===v.oracle.exact_answer_trajectories&&v.oracle.n===v.oracle.exact_code_trajectories,"oracle");
  return {kind,w,seed,encoder_params:enc.params,transition_params:trans.params,encoder_loss:[enc.first,enc.last],transition_loss:[trans.first,trans.last],fingerprints:[enc.fingerprint,trans.fingerprint],
    root:{train:rootMetrics(data.train),warm:rootMetrics(data.warm),cold:rootMetrics(data.cold)},edges:edgeMetrics,evaluation};
 }
 function campaign(p){
  const data=prepare(p),runs=[];
  for(const kind of books)for(const w of widths)for(const seed of seeds)runs.push(fit(data,kind,w,seed));
  const means=[];
  for(const kind of books)for(const w of widths){
   const rs=runs.filter(r=>r.kind===kind&&r.w===w),mean=f=>avg(rs.map(f));
   const evals={};
   for(const split of ["warm_heldout","cold_train_history","cold_heldout"]){
    evals[split]={};
    for(const mode of ["both","transition-only","encoder-only","memorized","oracle"]){
     const get=r=>r.evaluation[split][mode];
     evals[split][mode]={trajectory:mean(r=>get(r).trajectory_accuracy),code_trajectory:mean(r=>get(r).code_trajectory_accuracy),state_answer:mean(r=>get(r).state_answer_accuracy),invalid:mean(r=>get(r).invalid_trajectories/get(r).n),by_seed:rs.map(r=>get(r).trajectory_accuracy)}
    }
   }
   means.push({kind,w,encoder_params:rs[0].encoder_params,transition_params:rs[0].transition_params,
    root_train:mean(r=>r.root.train.accuracy),root_warm:mean(r=>r.root.warm.accuracy),root_cold:mean(r=>r.root.cold.accuracy),
    edge_seen:mean(r=>r.edges.seen.correct/r.edges.seen.n),edge_unseen:mean(r=>r.edges.unseen.correct/r.edges.unseen.n),
    unseen_invalid:mean(r=>r.edges.unseen.invalid/r.edges.unseen.n),evals})
  }
  return {...p,split:data.split,table:data.table,means,runs};
 }
 return {schema:"kernel-comp-18/v1",scope:"offline discrete finite mathematical quotient distillation",H,widths,seeds,books,steps,batch,lr,domains:domains.map(campaign)};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp18();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({name:d.name,split:d.split,table:d.table,means:d.means})),null,2));}
