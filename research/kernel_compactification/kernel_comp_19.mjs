// KC19: actual dense training and exact symbolic transition identification.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp19(){
 const cfg=[
 {name:"small",q:[4,8],a:[1,3],weights:[1,2,3,4,5,6],maxLength:4},
 {name:"sparse",q:[10,17,24],a:[3,7],weights:[2,3,5,7,11,13],maxLength:5},
 {name:"clustered",q:[20,21,22,23,24],a:[1,2,3],weights:[2,3,5,7,11,13],maxLength:5}
 ];
 const seeds=[20271,70001,130003,190027],budgets=[4,16,64],H=4,arms=["dense","monotone-or","sparse-or","shift-tied"],epochs=240,lr=.025,batch=8;
 const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length,check=(b,m)=>{if(!b)throw Error(m)},bit=(m,j)=>(m>>>j)&1;
 function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}}
 function shuffle(a,r){const b=a.slice();for(let i=b.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[b[i],b[j]]=[b[j],b[i]]}return b}
 const sigmoid=z=>z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));
 function prepare(p,seed){
  const D=Math.max(...p.q)+1,A=p.a.length,M=2**D-1,step=(m,a)=>(m|(m<<p.a[a]))&M;
  const roots=new Set();function rec(w,i){roots.add(w.reduce((s,a)=>(s|(s<<a))&M,1));if(w.length===p.maxLength)return;for(let j=i;j<p.weights.length;j++)rec([...w,p.weights[j]],j)}rec([],0);
  const histories=[];function paths(s){if(s.length===H){histories.push(s);return}for(let a=0;a<A;a++)paths([...s,a])}paths([]);
  // Root classes are disjoint on the full bounded behavior, not merely raw masks.
  const sig=m=>{let s="";for(const h of histories){let z=m;s+=p.q.map(t=>bit(z,t)).join("");for(const a of h){z=step(z,a);s+=p.q.map(t=>bit(z,t)).join("")}}return s};
  const classes=new Map();for(const m of roots){const k=sig(m);if(!classes.has(k))classes.set(k,[]);classes.get(k).push(m)}
  const keys=shuffle(Array.from(classes.keys()),rng(seed+1009)),n=Math.floor(.75*keys.length),trainIds=new Set(keys.slice(0,n)),train=[],test=[];
  for(const [k,ms] of classes)(trainIds.has(k)?train:test).push(...ms);
  const hOrder=shuffle(histories,rng(seed+3001)),hTest=hOrder.slice(Math.floor(.65*hOrder.length));
  check(test.length&&train.length&&test.every(m=>!trainIds.has(sig(m))),"root leakage");
  const rand=rng(seed+7001),arbitrary=D<=13?Array.from({length:2**D},(_,i)=>i):Array.from(new Set(Array.from({length:256},()=>Math.floor(rand()*2**D))));
  return {D,A,M,step,train,test,hTest,arbitrary,classes:classes.size,trainClasses:n,roots:roots.size};
 }
 function denseFit(D,A,rows,seed){
  // Action-conditioned dense logistic network, one sigmoid per output bit.
  const N=A*D*(D+1),v=new Float64Array(N),g=new Float64Array(N),m=new Float64Array(N),s=new Float64Array(N),rr=rng(seed+17011),rs=rng(seed+19001);
  for(let i=0;i<N;i++)v[i]=(rr()*2-1)*Math.sqrt(6/(2*D));
  const flat=rows.flatMap((r,a)=>r.map(x=>({...x,a})));
  function logit(a,j,x){const k=(a*D+j)*(D+1);let z=v[k+D];for(let i=0;i<D;i++)z+=v[k+i]*(bit(x,i)?1:-1);return z}
  for(let t=1;t<=epochs;t++){
   g.fill(0);
   for(let b=0;b<batch;b++){
    const r=flat[Math.floor(rs()*flat.length)];
    for(let j=0;j<D;j++){const e=(sigmoid(logit(r.a,j,r.x))-bit(r.y,j))/D,k=(r.a*D+j)*(D+1);for(let i=0;i<D;i++)g[k+i]+=e*(bit(r.x,i)?1:-1);g[k+D]+=e}
   }
   const a1=1-.9**t,a2=1-.999**t,eta=lr*(t>epochs*.8?.4:1);
   for(let i=0;i<N;i++){const z=g[i]/batch;m[i]=.9*m[i]+.1*z;s[i]=.999*s[i]+.001*z*z;v[i]-=eta*(m[i]/a1)/(Math.sqrt(s[i]/a2)+1e-8)}
  }
  check(v.every(Number.isFinite),"dense finite");
  return {predict:(x,a)=>{let y=0;for(let j=0;j<D;j++)if(logit(a,j,x)>=0)y|=1<<j;return y>>>0},parameter_count:N,parameter_bits:N*64};
 }
 function fitOR(D,A,rows,sparse){
  const masks=rows.map(rs=>{
   const out=[];
   for(let j=0;j<D;j++){
    let candidates=2**D-1;const positive=[];
    for(const r of rs){if(bit(r.y,j))positive.push(r.x);else candidates&=~r.x}
    candidates>>>=0;check(positive.every(x=>(x&candidates)!==0),"inconsistent OR data");
    if(!sparse){out.push(candidates);continue}
    // Deterministic greedy set cover of the positive training rows.
    // This is a sparsity prior, not a proof of smallest consistent rule.
    let selected=0,uncovered=positive.slice();
    while(uncovered.length){let best=-1,score=0;for(let i=0;i<D;i++)if(bit(candidates,i)&&!bit(selected,i)){const n=uncovered.filter(x=>bit(x,i)).length;if(n>score){best=i;score=n}}check(best>=0,"cover");selected|=1<<best;uncovered=uncovered.filter(x=>!bit(x,best))}
    out.push(selected>>>0)
   }
   return out
  });
  const predict=(x,a)=>{let y=0;for(let j=0;j<D;j++)if(x&masks[a][j])y|=1<<j;return y>>>0};
  check(rows.every((rs,a)=>rs.every(r=>predict(r.x,a)===r.y)),"OR train consistency");
  const edgeCount=sum(masks.flat().map(m=>{let n=0;for(let i=0;i<D;i++)n+=bit(m,i);return n}));
  // Fixed-length dense mask representation or sparse list with per-row counts.
  return {predict,masks,parameter_count:edgeCount,parameter_bits:A*D*D,sparse_list_bits:A*D*Math.ceil(Math.log2(D+1))+edgeCount*Math.ceil(Math.log2(D))};
 }
 function fitShift(D,A,rows){
  const M=2**D-1,apply=(x,a)=>(x|(x<<a))&M;
  const allowed=rows.map(rs=>Array.from({length:D+1},(_,i)=>i).filter(k=>rs.every(r=>apply(r.x,k)===r.y)));
  check(allowed.every(x=>x.length),"shift model infeasible");
  const offsets=allowed.map(x=>x[0]);
  return {predict:(x,a)=>apply(x,offsets[a]),offsets,version_sizes:allowed.map(x=>x.length),parameter_count:A,parameter_bits:A*Math.ceil(Math.log2(D+1))};
 }
 function evaluate(p,data,model,arm){
  const {D,A,step,test,hTest,arbitrary}=data;let basis=0,basisTotal=0,zero=0,root=0,rootTotal=0,arb=0,arbTotal=0,trajectories=0,whole=0,answers=0,states=0,answerStates=0;
  for(let a=0;a<A;a++){
   zero+=+(model.predict(0,a)===0);
   for(let i=0;i<D;i++){const x=1<<i;basis+=+(model.predict(x,a)===step(x,a));basisTotal++}
   for(const x of test){root+=+(model.predict(x,a)===step(x,a));rootTotal++}
   for(const x of arbitrary){arb+=+(model.predict(x,a)===step(x,a));arbTotal++}
  }
  for(const x of test)for(const h of hTest){
   let m=x,n=x,ok=true,ao=true;
   for(const a of h){m=step(m,a);n=model.predict(n,a);ok&&=m===n;const q=p.q.every(t=>bit(m,t)===bit(n,t));ao&&=q;states++;answerStates+=+q}
   trajectories++;whole+=+ok;answers+=+ao
  }
  const algebraic=arm!=="dense"&&zero===A&&basis===basisTotal;
  // For OR-linear maps (including shift-tied maps), basis equality
  // determines all Boolean inputs. Dense threshold maps lack this guarantee.
  return {basis,basisTotal,zero,root,rootTotal,arb,arbTotal,trajectories,whole,answers,states,answerStates,algebraically_exact:algebraic,
   root_accuracy:root/rootTotal,arbitrary_accuracy:arb/arbTotal,full_state_trajectory:whole/trajectories,query_trajectory:answers/trajectories,query_state_accuracy:answerStates/states};
 }
 function run(p,seed,budget){
  const data=prepare(p,seed),{D,A,step}=data,rr=rng(seed+30137);
  const base=Array.from({length:A},(_,a)=>Array.from({length:budget},()=>{const x=data.train[Math.floor(rr()*data.train.length)];return {x,y:step(x,a)}}));
  const rowsFor=mode=>base.map((rs,a)=>mode==="natural"?rs:mode==="natural+singleton0"?[...rs,{x:1,y:step(1,a)}]:[...rs,{x:0,y:0},...Array.from({length:D},(_,i)=>{const x=1<<i;return {x,y:step(x,a)}})]);
  const records=[];
  for(const mode of ["natural","natural+singleton0","natural+basis"]){
   const rows=rowsFor(mode),queries=sum(rows.map(rs=>rs.length));
   for(const arm of arms){
    // The full basis arm is a calibration diagnostic; dense is fitted
    // with the same optimizer step count, not an exact symbolic learner.
    const model=arm==="dense"?denseFit(D,A,rows,seed+10007):arm==="shift-tied"?fitShift(D,A,rows):fitOR(D,A,rows,arm==="sparse-or");
    const score=evaluate(p,data,model,arm);
    check(!score.algebraically_exact||(score.root===score.rootTotal&&score.arb===score.arbTotal&&score.whole===score.trajectories),"algebraic certificate contradiction");
    records.push({mode,arm,queries,distinct_inputs:sum(rows.map(rs=>new Set(rs.map(r=>r.x)).size)),parameter_count:model.parameter_count,parameter_bits:model.parameter_bits,sparse_list_bits:model.sparse_list_bits??null,offsets:model.offsets??null,version_sizes:model.version_sizes??null,masks:model.masks??null,...score});
   }
  }
  return {seed,budget,split:{roots:data.roots,classes:data.classes,train_classes:data.trainClasses,train_roots:data.train.length,test_roots:data.test.length,heldout_histories:data.hTest.length,arbitrary_masks:data.arbitrary.length},records};
 }
 function campaign(p){
  const runs=[];for(const seed of seeds)for(const budget of budgets)runs.push(run(p,seed,budget));
  const means=[];
  for(const budget of budgets)for(const mode of ["natural","natural+singleton0","natural+basis"])for(const arm of arms){
   const r=runs.filter(x=>x.budget===budget).map(x=>x.records.find(y=>y.mode===mode&&y.arm===arm)),avg=k=>mean(r.map(x=>x[k]));
   means.push({budget,mode,arm,queries:r[0].queries,algebraic_exact:r.filter(x=>x.algebraically_exact).length,root_accuracy:avg("root_accuracy"),arbitrary_accuracy:avg("arbitrary_accuracy"),full_state_trajectory:avg("full_state_trajectory"),query_trajectory:avg("query_trajectory"),query_state_accuracy:avg("query_state_accuracy"),parameter_bits:avg("parameter_bits"),parameter_count:avg("parameter_count"),sparse_list_bits:r[0].sparse_list_bits===null?null:avg("sparse_list_bits"),basis_matches:sum(r.map(x=>x.basis)),basis_total:sum(r.map(x=>x.basisTotal)),exact_shift_versions:arm==="shift-tied"?r.filter(x=>x.version_sizes.every(n=>n===1)).length:null})
  }
  return {...p,D:Math.max(...p.q)+1,means,runs}
 }
 return {schema:"kernel-comp-19/v1",scope:"offline synthetic structured mathematical transition learning",seeds,budgets,H,arms,epochs,lr,batch,domains:cfg.map(campaign)}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp19();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({name:d.name,means:d.means})),null,2));}
