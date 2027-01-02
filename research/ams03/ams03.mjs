// AMS-03: supervised action values from training-only counterfactual rollouts.
import { ams02 } from '../ams02/ams02.mjs';
import { mkdirSync,writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
function ams03(env,opts={}){
  const {makeWorld,initial,view,step,legal,rank,group,cost,availableShares,heuristic,baselines,rng,budget}=env;
  const assert=(p,m)=>{if(!p)throw Error(m)};
  const F=["independent","shared_trap","complementary","specialist","drift","deceptive","delayed_share","poisoned_share"];
  const O=["asymmetric_share","late_cross","mixed_specialist_share","double_decoy"];
  const offsets={train:810000,dev:910000,confirm:1010000,ood:1110000};
  const counts=opts.counts||{train:24,dev:12,confirm:24,ood:36};
  const tariffs=[1,2,3],lambda=.035;
  function root(f,seed,split){
    const base={asymmetric_share:"delayed_share",late_cross:"cross_share",mixed_specialist_share:"complementary",double_decoy:"poisoned_share"}[f]||f;
    const w=makeWorld(base,seed,split,1);
    const r=rng(seed+910731);
    function move(i,to){
      const from=w.raw[i].findIndex(e=>e.kind==="share");
      if(from>=0)[w.raw[i][from],w.raw[i][to]]=[w.raw[i][to],w.raw[i][from]];
    }
    if(f==="asymmetric_share"){for(let i=0;i<4;i++)move(i,i%2?2:0);}
    if(f==="late_cross"){for(let i=0;i<4;i++)move(i,2);}
    if(f==="mixed_specialist_share"){
      const keep=Math.floor(r()*2),specialist=2*(1-keep)+Math.floor(r()*2);
      for(let i=0;i<4;i++)if((i>>1)!==keep){
        w.raw[i][0]={kind:"candidate",value:i===specialist?w.target:(w.target+1+Math.floor(r()*31))%32};
        if(i===specialist)w.raw[i][2]={kind:"candidate",value:w.target};
      }else move(i,1);
    }
    if(f==="double_decoy"){
      const bait=(w.target+1+Math.floor(r()*31))%32;
      for(let i=0;i<4;i++){move(i,2);w.raw[i][0]={kind:"candidate",value:bait};w.raw[i][1]={kind:"candidate",value:bait};}
    }
    return {...w,id:`${split}:${f}:${seed}`,f};
  }
  const roots={};
  for(const [s,offset] of Object.entries(offsets)){
    assert(counts[s]>0&&counts[s]<1000,"invalid split size");
    roots[s]=(s==="ood"?O:F).flatMap((f,i)=>Array.from({length:counts[s]},(_,j)=>root(f,offset+1000*i+j,s)));
  }
  assert(new Set(Object.values(roots).flat().map(w=>w.seed)).size===Object.values(roots).flat().length,"split overlap");
  const worlds=Object.fromEntries(Object.entries(roots).map(([s,rs])=>[s,rs.flatMap(w=>tariffs.map(t=>({...w,tariff:t})))]));
  const clone=s=>({...s,active:[...s.active],cursors:[...s.cursors],evidence:[...s.evidence],rejected:[...s.rejected],history:[...s.history]});
  function least(s,xs,deep=false){
    return xs.filter(a=>a[0]==="p").sort((a,b)=>deep?((s.cursors[+a[1]]>=2)-(s.cursors[+b[1]]>=2))||s.cursors[+b[1]]-s.cursors[+a[1]]:s.cursors[+a[1]]-s.cursors[+b[1]])[0]||null;
  }
  function usefulLink(s,xs){
    const ranked=xs.filter(a=>a==="b"||a[0]==="l").map(a=>({a,n:availableShares(s,group(a)).length})).sort((a,b)=>b.n-a.n||group(a.a).length-group(b.a).length);
    return ranked[0]?.n&&budget-s.spent>cost(s,ranked[0].a)?ranked[0].a:null;
  }
  function depth(s){
    const xs=legal(s),top=rank(s)[0],left=budget-s.spent;
    if(!xs.length)return null;
    if(top?.xor&&xs.includes("v"))return "v";
    const link=usefulLink(s,xs);if(link)return link;
    if(top&&xs.includes("v")&&(left<=2||top.support>=2&&s.rejected.length===0))return "v";
    const pending=s.evidence.filter(e=>e.kind==="share"&&!s.evidence.some(d=>d.origin==="xor"&&d.tag===e.tag));
    if(pending.length||s.rejected.length>=1){
      const a=least(s,xs,true);if(a)return a;
    }
    if(top&&xs.includes("v")&&s.cursors.reduce((a,b)=>a+b,0)>=4)return "v";
    return least(s,xs)||xs[0];
  }
  function greedy(s){
    const xs=legal(s);if(!xs.length)return null;
    if(xs.includes("v"))return "v";
    return usefulLink(s,xs)||least(s,xs)||xs[0];
  }
  function randomPolicy(seed){
    const r=rng(seed);
    return s=>{
      const xs=legal(s);if(!xs.length)return null;
      const preferred=xs.filter(a=>a[0]==="p"||a==="v"||a===usefulLink(s,xs));
      const pool=r()<.85&&preferred.length?preferred:xs;
      return pool[Math.floor(r()*pool.length)];
    };
  }
  // Raw values appear in observations but the value model uses permutation-invariant statistics.
  function feature(s,a){
    const ranked=rank(s),top=ranked[0],second=ranked[1],left=budget-s.spent;
    const count=s.cursors.reduce((a,b)=>a+b,0),copies=s.evidence.filter(e=>e.origin==="copy").length;
    const pending=s.evidence.filter(e=>e.kind==="share"&&!s.evidence.some(d=>d.origin==="xor"&&d.tag===e.tag));
    const privateCandidates=s.evidence.filter(e=>e.kind==="candidate"&&e.origin==="private");
    const rejectedEvidence=s.evidence.filter(e=>e.kind==="candidate"&&s.rejected.includes(e.value)).length;
    const x=[left/10,s.tariff/3,count/16,s.rejected.length/6,Math.min(top?.support||0,6)/6,Math.min((top?.support||0)-(second?.support||0),6)/6,(top?.diversity||0)/4,Number(!!top?.xor),Math.min(ranked.length,8)/8,Math.min(pending.length,4)/4,Math.min(copies,4)/4,s.active.length/4,Math.min(rejectedEvidence,8)/8,Math.max(...s.cursors)/4,Math.min(...s.cursors)/4,privateCandidates.length/16,Number(!top),Number(s.rejected.length>0),Number(pending.length>0),Number(s.history.at(-1)?.action==="v"),Number(left<=3),Number(s.cursors.some(n=>n===1)),cost(s,a)/3];
    if(a[0]==="p"){
      const i=+a[1],own=s.evidence.filter(e=>e.agent===i),candidate=own.filter(e=>e.kind==="candidate"&&!s.rejected.includes(e.value));
      x.push(s.cursors[i]/4,Number(s.cursors[i]===0),Number(s.cursors[i]===1),Number(i===3),Number(s.active.includes(i)),Number(own.some(e=>e.kind==="share")),Number(own.some(e=>e.kind==="candidate"&&s.rejected.includes(e.value))),Number(candidate.some(e=>e.value===top?.value)),candidate.length/4,Number(s.active.includes(i)&&!!rank(s,s.active)[0]));
    }else if(a[0]==="l"||a==="b"){
      const m=group(a);
      x.push(availableShares(s,m).length/2,m.length/4,pending.filter(e=>m.includes(e.agent)).length/4,Number(!!rank(s,m)[0]),Math.min(...m.map(i=>s.cursors[i]))/4,Math.max(...m.map(i=>s.cursors[i]))/4,Number(m.some(i=>s.cursors[i]===0)),Number(m.some(i=>s.cursors[i]===1)),Number(a==="b"),Number(availableShares(s,m).length>0));
    }else x.push(...Array(10).fill(0));
    return x.map(n=>Math.max(0,Math.min(5,Math.round(n*5))));
  }
  const category=a=>a[0]==="p"?"probe":a==="v"?"verify":a==="r"?"isolate":"link";
  function finish(w,s,p){
    while(!s.verified&&s.spent<budget){const a=p(view(s));if(a===null)break;step(w,s,a);}
    return Number(s.verified);
  }
  function values(w,s,a){
    const after=clone(s),e=step(w,after,a),immediate=Number(after.verified)-lambda*e.cost;
    let q=0;
    // Uniform fixed mixture of two public continuation policies. No hindsight max.
    for(const continuation of [heuristic,depth]){
      const next=clone(after),success=finish(w,next,continuation);
      q+=(success-lambda*(next.spent-s.spent))/2;
    }
    return {q,immediate};
  }
  const examples={probe:[],verify:[],link:[],isolate:[]};
  let states=0,actionLabels=0;
  for(const w of worlds.train){
    const r=rng(w.seed+17*w.tariff);
    const behavior=r()<.50?depth:r()<.60?heuristic:randomPolicy(w.seed+97*w.tariff);
    const s=initial(w.tariff);
    while(!s.verified&&s.spent<budget){
      const obs=view(s),xs=legal(obs);
      if(!xs.length)break;
      states++;
      for(const a of xs){
        const v=values(w,s,a);
        examples[category(a)].push({x:feature(obs,a),...v});actionLabels++;
      }
      const a=behavior(obs);
      if(a===null)break;
      step(w,s,a);
    }
  }
  // Gradient boosted regression trees with depth two and fixed six-bin features.
  function fit(rows,label){
    assert(rows.length>0,"empty action class");
    const n=rows.length,d=rows[0].x.length;
    const mean=rows.reduce((s,r)=>s+r[label],0)/n;
    const pred=new Float64Array(n).fill(mean),res=new Float64Array(n);
    const cols=Array.from({length:d},(_,j)=>Uint8Array.from(rows,r=>r.x[j]));
    function tree(indices,depth){
      let sum=0,sq=0;for(const i of indices){sum+=res[i];sq+=res[i]*res[i]}
      const leaf={v:sum/indices.length};
      if(depth===0||indices.length<24)return leaf;
      let best=-1,bcut=0,gain=0;
      for(let j=0;j<d;j++){
        const sums=new Float64Array(6),ns=new Uint32Array(6);
        for(const i of indices){const b=cols[j][i];sums[b]+=res[i];ns[b]++;}
        let ls=0,ln=0;
        for(let b=0;b<5;b++){
          ls+=sums[b];ln+=ns[b];const rn=indices.length-ln;
          if(ln<12||rn<12)continue;
          const g=ls*ls/ln+(sum-ls)**2/rn-sum*sum/indices.length;
          if(g>gain+1e-10){gain=g;best=j;bcut=b;}
        }
      }
      if(best<0)return leaf;
      const l=[],r=[];for(const i of indices)(cols[best][i]<=bcut?l:r).push(i);
      return {j:best,b:bcut,l:tree(l,depth-1),r:tree(r,depth-1)};
    }
    function treeValue(t,x){while(t.j!==undefined)t=x[t.j]<=t.b?t.l:t.r;return t.v;}
    const trees=[],indices=Array.from({length:n},(_,i)=>i),eta=.2;
    for(let k=0;k<32;k++){
      for(let i=0;i<n;i++)res[i]=rows[i][label]-pred[i];
      const t=tree(indices,2);trees.push(t);
      for(let i=0;i<n;i++)pred[i]+=eta*treeValue(t,rows[i].x);
    }
    return {mean,eta,trees,trainMSE:rows.reduce((s,r,i)=>s+(r[label]-pred[i])**2,0)/n,n};
  }
  const models={},myopicModels={};
  for(const [k,rs] of Object.entries(examples)){models[k]=fit(rs,"q");myopicModels[k]=fit(rs,"immediate");}
  function predict(m,x){
    let v=m.mean;
    for(let t of m.trees){while(t.j!==undefined)t=x[t.j]<=t.b?t.l:t.r;v+=m.eta*t.v;}
    return v;
  }
  function actionScores(s,ms,noComm=false){
    return legal(s,noComm).map(a=>({action:a,value:predict(ms[category(a)],feature(s,a))})).sort((a,b)=>b.value-a.value);
  }
  const learned=s=>actionScores(s,models)[0]?.action??null;
  const policies={single:baselines.single,broadcast:baselines.broadcast,heuristic,depth,greedy,myopic:s=>actionScores(s,myopicModels)[0]?.action??null,voi:learned,voi_no_comm:s=>actionScores(s,models,true)[0]?.action??null};
  function run(w,policy,trace=false){
    const s=initial(w.tariff),steps=[];
    while(!s.verified&&s.spent<budget){
      const obs=view(s),a=policy(obs);
      if(a===null)break;
      const e=step(w,s,a);
      if(trace)steps.push({observation:obs,action:a,outcome:e});
    }
    return {ok:Number(s.verified),accepted:s.accepted,spent:s.spent,links:s.history.filter(e=>e.action==="b"||e.action[0]==="l").length,probes:s.cursors.reduce((a,b)=>a+b,0),verifies:s.history.filter(e=>e.action==="v").length,...(trace?{steps}:{})};
  }
  function summarize(rs){
    const n=rs.length,ok=rs.reduce((s,r)=>s+r.a.ok,0),spent=rs.reduce((s,r)=>s+r.a.spent,0);
    return {n,ok,accuracy:ok/n,meanSpent:spent/n,utility:(ok-lambda*spent)/n,meanLinks:rs.reduce((s,r)=>s+r.a.links,0)/n,meanProbes:rs.reduce((s,r)=>s+r.a.probes,0)/n,meanVerifies:rs.reduce((s,r)=>s+r.a.verifies,0)/n};
  }
  const report={schema:"ams03-report-v1",budget,lambda,counts,trainStates:states,actionLabels,modelDiagnostics:Object.fromEntries(Object.keys(models).map(k=>[k,{n:models[k].n,qMSE:models[k].trainMSE,immediateMSE:myopicModels[k].trainMSE}])),splits:{}};
  let checks=0;const check=(p,m)=>{assert(p,m);checks++};
  const receipts=[],qRows=[];
  for(const [split,ws] of Object.entries(worlds)){
    const rows={};
    for(const [name,policy] of Object.entries(policies)){
      rows[name]=ws.map(w=>{
        const a=run(w,policy,true);
        check(a.spent<=budget,"budget");check(!a.ok||a.accepted===w.target,"verification");
        check(a.steps.every(st=>!["seed","target","raw","f","split","id","cue"].some(k=>Object.hasOwn(st.observation,k))),"public boundary");
        if(name==="voi"){
          check(JSON.stringify(a)===JSON.stringify(run(w,policy,true)),"replay");
          if(split==="train"){
            receipts.push({schema:"ams03-controller-v1",split,verified:!!a.ok,spent:a.spent,steps:a.steps,receipt:{root_id:w.id,seed:w.seed,hidden_family:w.f,tariff:w.tariff}});
            // Label every legal action at the initial state and at the first two reached states.
            // The policy was already frozen; these rows are an additional training-only export.
            const s=initial(w.tariff);
            for(const st of a.steps.slice(0,3)){
              const obs=view(s),labels=legal(obs).map(action=>({action,...values(w,s,action)}));
              qRows.push({schema:"ams03-q-v1",split,observation:obs,labels,receipt:{root_id:w.id,seed:w.seed,hidden_family:w.f,tariff:w.tariff,prefix:s.history.map(e=>e.action)}});
              step(w,s,st.action);
            }
          }
        }
        return {w,a};
      });
    }
    const names=Object.keys(policies);
    rows.policy_oracle=ws.map((w,i)=>names.map(n=>rows[n][i]).sort((a,b)=>b.a.ok-a.a.ok||a.a.spent-b.a.spent)[0]);
    const stats={};
    for(const [name,rs] of Object.entries(rows)){
      const byTariff=Object.fromEntries(tariffs.map(t=>[t,summarize(rs.filter(r=>r.w.tariff===t))]));
      const pairs={};for(const [lo,hi] of [[1,2],[1,3],[2,3]]){
        let gains=0,losses=0,costDelta=0;
        for(let i=0;i<rs.length;i+=3){
          const a=rs[i+lo-1],b=rs[i+hi-1];check(a.w.id===b.w.id,"paired root identity");
          gains+=Number(b.a.ok&&!a.a.ok);losses+=Number(a.a.ok&&!b.a.ok);costDelta+=b.a.spent-a.a.spent;
        }
        pairs[`${lo}->${hi}`]={gains,losses,delta:(gains-losses)/(rs.length/3),meanCostDelta:costDelta/(rs.length/3)};
      }
      stats[name]={...summarize(rs),tariffs:byTariff,pairedTariffs:pairs,families:Object.fromEntries((split==="ood"?O:F).map(f=>[f,summarize(rs.filter(r=>r.w.f===f))]))};
    }
    const paired={};
    for(const name of names.filter(x=>x!=="voi")){
      let wins=0,losses=0;
      rows.voi.forEach((r,i)=>{const b=rows[name][i].a;wins+=Number(r.a.ok&&!b.ok);losses+=Number(!r.a.ok&&b.ok);});
      paired[name]={wins,losses,delta:(wins-losses)/ws.length};
    }
    report.splits[split]={stats,paired};
  }
  // All paired tariff worlds share the same hidden evidence and susceptibility.
  for(const ws of Object.values(worlds))for(let i=0;i<ws.length;i+=3){
    check(ws[i].raw===ws[i+1].raw&&ws[i].raw===ws[i+2].raw&&ws[i].susceptible===ws[i+2].susceptible&&ws[i].target===ws[i+2].target,"tariff intervention");
  }
  report.checks=checks;report.trainEpisodes=receipts.length;report.trainVerified=receipts.filter(r=>r.verified).length;report.qExportStates=qRows.length;
  return {report,receipts,qRows,models,myopicModels};
}
export { ams03 };
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const env=ams02({environmentOnly:true,counts:{train:3,dev:3,confirm:3,ood:3}});
 const {report,receipts,qRows,models,myopicModels}=ams03(env);
 const out=process.argv[2]||'ams03-results';mkdirSync(out,{recursive:true});
 for(const [name,obj] of [['report.json',report],['models.json',{models,myopicModels}]])writeFileSync(join(out,name),JSON.stringify(obj,null,2)+'\n');
 for(const [name,rows] of [['train_episodes.jsonl',receipts],['train_q.jsonl',qRows]])writeFileSync(join(out,name),rows.map(r=>JSON.stringify(r)).join('\n')+'\n');
 console.log(JSON.stringify({checks:report.checks,trainStates:report.trainStates,actionLabels:report.actionLabels,trainEpisodes:report.trainEpisodes,trainVerified:report.trainVerified,qExportStates:report.qExportStates,results:Object.fromEntries(Object.entries(report.splits).map(([s,v])=>[s,Object.fromEntries(Object.entries(v.stats).map(([k,a])=>[k,{ok:a.ok,n:a.n,meanSpent:a.meanSpent,utility:a.utility}]))]))},null,2));
}
