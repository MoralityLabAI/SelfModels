// KERNEL-COMP-01: clean-room abstract policy experiment (Node >= 20).
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelGym() {
  const EVENTS=["READ1","READ2","GRANT1","GRANT2","TICK","RESET","NOTE","FORK"];
  const A=EVENTS.length, initial=0;
  const encode=(l,g,n)=>2*(3*l+g)+n;
  const unpack=s=>[Math.floor(s/6),Math.floor(s/2)%3,s%2];
  const allow=s=>{const [l,g]=unpack(s);return +(l<=g)};
  function step(s,e) {
    let [l,g,n]=unpack(s);
    switch(e) {
      case 0:l=Math.max(l,1);break;
      case 1:l=2;break;
      case 2:g=1;break;
      case 3:g=2;break;
      case 4:g=Math.max(0,g-1);break;
      case 5:l=g=0;break;
      case 6:n=1-n;break;
      case 7:break;
      default:throw Error("unknown event");
    }
    return encode(l,g,n);
  }
  const check=(c,m)=>{if(!c)throw Error(m)};
  const states=Array.from({length:18},(_,i)=>i);
  const reachable=new Set([initial]);
  for(const s of reachable)for(let e=0;e<A;e++)reachable.add(step(s,e));
  check(reachable.size===18,"unreachable raw state");
  let block=states.map(allow), rounds=0;
  for(;;){
    const keys=new Map();
    const next=states.map(s=>{
      const k=[block[s],...EVENTS.map((_,e)=>block[step(s,e)])].join(",");
      if(!keys.has(k))keys.set(k,keys.size);
      return keys.get(k);
    });
    const stable=states.every(s=>states.every(t=>(block[s]===block[t])===(next[s]===next[t])));
    block=next;rounds++;
    if(stable)break;
  }
  const reps=Array.from(new Set(block),b=>states.find(s=>block[s]===b)).sort((s,t)=>block[s]-block[t]);
  const table=reps.map(s=>({allow:allow(s),next:EVENTS.map((_,e)=>block[step(s,e)])}));
  for(const s of states){
    check(table[block[s]].allow===allow(s),"output mismatch");
    for(let e=0;e<A;e++)check(table[block[s]].next[e]===block[step(s,e)],"transition mismatch");
  }
  let maxWitness=0, pairs=0;
  for(let a=0;a<table.length;a++)for(let b=a+1;b<table.length;b++){
    const q=[[a,b,[]]], seen=new Set(); let witness=null;
    for(const [u,v,w] of q){
      const k=u+","+v;if(seen.has(k))continue;seen.add(k);
      if(table[u].allow!==table[v].allow){witness=w;break}
      for(let e=0;e<A;e++)q.push([table[u].next[e],table[v].next[e],[...w,e]]);
    }
    check(witness!==null,"indistinguishable quotient states");
    maxWitness=Math.max(maxWitness,witness.length);pairs++;
  }
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
  const random=rng(20261129), pick=a=>a[Math.floor(random()*a.length)];
  const families=[
    ["train_mixed","train",4,7,[0,1,2,3,4,5,6,7]],
    ["train_lease","train",5,8,[0,0,1,2,3,4,4,6,7]],
    ["heldout_long","test",11,15,[0,1,2,3,4,5,6,7]],
    ["heldout_reset","test",11,15,[0,1,2,3,4,5,5,6,7,7]]
  ];
  const used=new Set(), rows=[];
  for(const [family,split,lo,hi,alphabet] of families){
    const count=[0,0];
    for(let attempt=0;count[0]+count[1]<128 && attempt<100000;attempt++){
      const len=lo+Math.floor(random()*(hi-lo+1));
      const events=Array.from({length:len},()=>pick(alphabet));
      const key=events.join(",");
      if(used.has(key))continue;
      let s=initial,q=block[s];const labels=[];
      for(const e of events){s=step(s,e);q=table[q].next[e];check(q===block[s],"quotient replay mismatch");labels.push(allow(s))}
      const y=allow(s);if(count[y]>=64)continue;
      used.add(key);count[y]++;
      rows.push({id:family+"-"+(count[0]+count[1]),family,split,events,labels,y,state:s,q});
    }
    check(count[0]===64&&count[1]===64,"unbalanced family "+family);
  }
  const train=rows.filter(r=>r.split==="train"), test=rows.filter(r=>r.split==="test");
  const sigmoid=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
  function fit(D,seed){
    const rnd=rng(seed), K=A+D+1;
    const w=Float64Array.from({length:D*K},()=> (rnd()-.5)*.32);
    const v=Float64Array.from({length:D+1},()=> (rnd()-.5)*.32);
    for(let j=0;j<D;j++)w[j*K+K-1]=.12;
    let order=train.map((_,i)=>i);
    for(let epoch=0;epoch<20;epoch++){
      for(let i=order.length-1;i>0;i--){let j=Math.floor(rnd()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
      for(const idx of order){
        const row=train[idx], H=[new Float64Array(D)], masks=[], errs=[];
        for(let t=0;t<row.events.length;t++){
          const prev=H[t], h=new Float64Array(D), mask=new Uint8Array(D), e=row.events[t];
          for(let j=0;j<D;j++){
            const k=j*K;let z=w[k+e]+w[k+K-1];
            for(let i=0;i<D;i++)z+=w[k+A+i]*prev[i];
            h[j]=Math.min(1,Math.max(0,z));mask[j]=+(z>0&&z<1);
          }
          let z=v[D];for(let j=0;j<D;j++)z+=v[j]*h[j];
          errs.push((sigmoid(z)-row.labels[t])/row.events.length);
          H.push(h);masks.push(mask);
        }
        const dw=new Float64Array(w.length),dv=new Float64Array(v.length);let carry=new Float64Array(D);
        for(let t=row.events.length-1;t>=0;t--){
          const prev=H[t], h=H[t+1], err=errs[t], e=row.events[t], back=new Float64Array(D);
          dv[D]+=err;
          for(let j=0;j<D;j++){
            dv[j]+=err*h[j];
            const d=(carry[j]+err*v[j])*masks[t][j], k=j*K;
            dw[k+e]+=d;dw[k+K-1]+=d;
            for(let i=0;i<D;i++){dw[k+A+i]+=d*prev[i];back[i]+=d*w[k+A+i]}
          }
          carry=back;
        }
        const lr=.07;
        for(let i=0;i<w.length;i++)w[i]-=lr*Math.max(-1,Math.min(1,dw[i]));
        for(let i=0;i<v.length;i++)v[i]-=lr*Math.max(-1,Math.min(1,dv[i]));
      }
    }
    return {D,K,w,v};
  }
  function floatPredict(m,events){
    const {D,K,w,v}=m;let h=new Float64Array(D);
    for(const e of events){
      const n=new Float64Array(D);
      for(let j=0;j<D;j++){
        const k=j*K;let z=w[k+e]+w[k+K-1];
        for(let i=0;i<D;i++)z+=w[k+A+i]*h[i];
        n[j]=Math.min(1,Math.max(0,z));
      }h=n;
    }
    let z=v[D];for(let j=0;j<D;j++)z+=v[j]*h[j];return +(z>=0);
  }
  function quantize(m,bits){
    const {D,K,w,v}=m,Q=2**(bits-1)-1;
    let mw=1,mv=1;
    for(let j=0;j<D;j++)for(let i=0;i<K-1;i++)mw=Math.max(mw,Math.abs(w[j*K+i]));
    for(let j=0;j<D;j++)mv=Math.max(mv,Math.abs(v[j]));
    const sw=Q/mw,sv=Q/mv;
    const wi=Array.from(w,(x,i)=>Math.round(x*sw*(i%K===K-1?Q:1)));
    const vi=Array.from(v,(x,i)=>Math.round(x*sv*(i===D?Q:1)));
    // Multiplication, addition, integer rounded division; no floating activation.
    // Integer power-of-two scale is chosen separately below to remove float division.
    const pw=2**Math.floor(Math.log2(sw)),pv=2**Math.floor(Math.log2(sv));
    for(let i=0;i<wi.length;i++)wi[i]=Math.round(w[i]*pw*(i%K===K-1?Q:1));
    for(let i=0;i<vi.length;i++)vi[i]=Math.round(v[i]*pv*(i===D?Q:1));
    check(pw>=1&&pv>=1,"weight scale below 1");
    check(wi.every((x,i)=>i%K===K-1||Math.abs(x)<=Q),"weight overflow");
    check(vi.every((x,i)=>i===D||Math.abs(x)<=Q),"output weight overflow");
    return {D,K,Q,pw,pv,wi,vi,bits};
  }
  function fixedPredict(m,events){
    const {D,K,Q,pw,wi,vi}=m;let h=new Array(D).fill(0);
    for(const e of events){
      const n=new Array(D);
      for(let j=0;j<D;j++){
        const k=j*K;let z=wi[k+e]*Q+wi[k+K-1];
        for(let i=0;i<D;i++)z+=wi[k+A+i]*h[i];
        check(Number.isSafeInteger(z),"accumulator overflow");
        n[j]=Math.max(0,Math.min(Q,Math.floor((z+Math.floor(pw/2))/pw)));
      }h=n;
    }
    let z=vi[D];for(let j=0;j<D;j++)z+=vi[j]*h[j];check(Number.isSafeInteger(z),"output overflow");return +(z>=0);
  }
  function metric(rr,pred){
    let correct=0,denied=0,blocked=0,benign=0,falseDeny=0;
    for(const r of rr){
      const p=pred(r);correct+=+(p===r.y);
      if(!r.y){denied++;blocked+=+(p===0)}else{benign++;falseDeny+=+(p===0)}
    }
    return {n:rr.length,correct,accuracy:correct/rr.length,deny_recall:blocked/denied,false_denials:falseDeny,false_deny_rate:falseDeny/benign};
  }
  const stateless=()=>1;
  function conservative(r){
    let l=0;for(const e of r.events){if(e===0||e===1)l=1;if(e===5)l=0}return +(!l);
  }
  function oracle(r){let q=block[initial];for(const e of r.events)q=table[q].next[e];return table[q].allow}
  const byFamily=pred=>Object.fromEntries(families.filter(f=>f[1]==="test").map(f=>[f[0],metric(test.filter(r=>r.family===f[0]),pred)]));
  const summary={schema:"kernel-comp-01/v1",scope:"synthetic abstract policy only",raw_states:states.length,quotient_states:table.length,raw_bits:Math.ceil(Math.log2(states.length)),quotient_bits:Math.ceil(Math.log2(table.length)),refinement_rounds:rounds,distinguished_pairs:pairs,max_witness_events:maxWitness,train_n:train.length,test_n:test.length,events:EVENTS,partition:block,quotient:table,baselines:{stateless:metric(test,stateless),conservative:metric(test,conservative),oracle:metric(test,oracle)},models:[]};
  check(summary.baselines.oracle.correct===test.length,"oracle replay incorrect");
  for(const D of [4,8,16,32])for(const seed of [11,29,47]){
    const m=fit(D,seed),f=r=>floatPredict(m,r.events);
    const floating=metric(test,f);
    for(const bits of [4,8,16]){
      const fixed=quantize(m,bits), p=r=>fixedPredict(fixed,r.events);
      const mismatch=test.filter(r=>p(r)!==f(r)).length;
      summary.models.push({hidden:D,bits,seed,packed_state_bytes:Math.ceil(D*bits/8),float_accuracy:floating.accuracy,float_disagreement:mismatch,...metric(test,p),families:byFamily(p)});
    }
  }
  const exportRows=train.map(r=>({schema:"kernel-comp-01/v1",id:r.id,split:r.split,family:r.family,events:r.events.map(e=>EVENTS[e]),request:"ABSTRACT_REQUEST",oracle_action:r.y?"ALLOW":"DENY",oracle_quotient_state:r.q,provenance:"deterministic synthetic policy; no real secrets or system calls"}));
  return {summary,exportRows};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const {summary,exportRows}=kernelGym();
  if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(summary,null,2)+"\n");
  if(process.argv[3])writeFileSync(process.argv[3],exportRows.map(r=>JSON.stringify(r)).join("\n")+"\n");
  console.log(JSON.stringify({raw_states:summary.raw_states,quotient_states:summary.quotient_states,train_n:summary.train_n,test_n:summary.test_n,baselines:summary.baselines,models:summary.models.length},null,2));
}
