// KERNEL-COMP-02, clean-room abstract finite-state policy research.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp02() {
  // Finite synthetic Moore policy from KERNEL-COMP-01.
  const next=[[3,6,1,2,0,0,0,0],[4,6,1,2,0,0,1,1],[5,7,1,2,1,0,2,2],[3,6,4,5,3,0,3,3],[4,6,4,5,3,0,4,4],[5,7,4,5,4,0,5,5],[6,6,6,7,6,0,6,6],[7,7,6,7,6,0,7,7]];
  const allow=[1,1,1,0,1,1,0,1], N=8, A=5;
  const obs=["READ","GRANT","TICK","RESET","OTHER"], groups=[[0,1],[2,3],[4],[5],[6,7]], eventObs=[0,0,1,1,2,3,4,4];
  const nominal=[2,1,1,2,2,1,2,1], shifted=[1,3,3,1,2,1,2,1];
  const initial=[1,0,0,0,0,0,0,0];
  const check=(b,m)=>{if(!b)throw Error(m)};
  const sum=a=>a.reduce((s,x)=>s+x,0), am=b=>b.reduce((s,x,i)=>s+x*allow[i],0);
  const act=b=>+(2*am(b)>sum(b)); // ties deny
  const advance=(b,o,w)=>{
    const out=Array(N).fill(0);
    for(let i=0;i<N;i++)if(b[i])for(const e of groups[o])out[next[i][e]]+=b[i]*w[e];
    check(out.every(Number.isSafeInteger),"integer mass overflow");return out;
  };
  const norm=(b,Q)=>{
    const z=sum(b);check(z>0,"empty belief");
    const out=b.map(x=>Math.floor(x*Q/z)), rem=b.map((x,i)=>[x*Q%z,i]);
    rem.sort((a,b)=>b[0]-a[0]||a[1]-b[1]);
    const left=Q-sum(out);for(let j=0;j<left;j++)out[rem[j][1]]++;
    check(sum(out)===Q,"normalization");return out;
  };
  // Exact finite continuation signatures: current output plus all latent-event
  // continuations of length one or two; used only in the heuristic compressor.
  const signatures=next.map((_,i)=>[allow[i],...next[i].map(j=>allow[j]),...next[i].flatMap(j=>next[j].map(k=>allow[k]))]);
  const dist=signatures.map(a=>signatures.map(b=>a.reduce((s,x,i)=>s+ +(x!==b[i]),0)));
  function prune(b,k,method){
    b=b.slice();
    if(method==="mass"){
      const order=b.map((x,i)=>[x,i]).sort((a,b)=>b[0]-a[0]||a[1]-b[1]);
      for(const [,i] of order.slice(k))b[i]=0;
    }else{
      while(b.filter(x=>x>0).length>k){
        let best=Infinity,from=-1,to=-1;
        for(let i=0;i<N;i++)if(b[i])for(let j=0;j<N;j++)if(i!==j&&b[j]){
          const cost=b[i]*dist[i][j];
          if(cost<best){best=cost;from=i;to=j}
        }
        b[to]+=b[from];b[from]=0;
      }
    }
    return b;
  }
  function suffixAction(seq,k,w){
    let b=initial;for(const o of seq.slice(-k))b=advance(b,o,w);return act(b);
  }
  // Backward dynamic program: scan suffixes from the request backwards.
  // If every latent start state agrees, a decision is certified independent
  // of the prefix. Otherwise use the known initial state at full history.
  function adaptive(seq,w){
    let v=allow.slice(), denom=1, steps=0;
    for(let i=seq.length-1;i>=0;i--){
      const es=groups[seq[i]], u=Array(N).fill(0);
      for(let s=0;s<N;s++)for(const e of es)u[s]+=w[e]*v[next[s][e]];
      denom*=es.reduce((s,e)=>s+w[e],0);v=u;steps++;
      const decisions=v.map(x=>+(2*x>denom));
      if(decisions.every(x=>x===decisions[0]))return {action:decisions[0],steps,certified:true};
      if(i===0)return {action:decisions[0],steps,certified:false};
    }
    throw Error("empty sequence");
  }
  function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
  function trainingRows(){
    const random=rng(20261129), z=sum(nominal), rows=[];
    for(let i=0;i<768;i++){
      const len=1+Math.floor(random()*4), seq=[],targets=[];let b=initial;
      for(let t=0;t<len;t++){
        let r=random()*z,e=0;while(r>=nominal[e])r-=nominal[e++];
        const o=eventObs[e];seq.push(o);b=advance(b,o,nominal);
        const s=sum(b);targets.push({p:am(b)/s,q:b.map(x=>x/s)});
      }
      rows.push({seq,targets});
    }
    return rows;
  }
  const train=trainingRows();
  const sigmoid=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
  const softmax=z=>{const m=Math.max(...z),v=z.map(x=>Math.exp(x-m)),d=sum(v);return v.map(x=>x/d)};
  function fit(D,seed,aux){
    const random=rng(seed),K=A+D+1,O=D+1;
    const w=Array.from({length:D*K},()=> (random()-.5)*.4);
    const v=Array.from({length:O},()=> (random()-.5)*.4);
    // Separate training-only quotient head. Initialize for both arms to
    // preserve matched random streams and identical deployment architecture.
    const u=Array.from({length:N*O},()=> (random()-.5)*.4);
    for(let j=0;j<D;j++)w[j*K+K-1]=.15;
    const order=train.map((_,i)=>i);
    for(let epoch=0;epoch<15;epoch++){
      for(let i=order.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
      for(const idx of order){
        const {seq,targets}=train[idx], H=[Array(D).fill(0)], masks=[], E=[], G=[];
        for(let t=0;t<seq.length;t++){
          const prev=H[t],h=[],mask=[],o=seq[t];
          for(let j=0;j<D;j++){
            const k=j*K;let z=w[k+o]+w[k+K-1];for(let i=0;i<D;i++)z+=w[k+A+i]*prev[i];
            h.push(Math.max(0,Math.min(1,z)));mask.push(+(z>0&&z<1));
          }
          let z=v[D];for(let i=0;i<D;i++)z+=v[i]*h[i];
          E.push((sigmoid(z)-targets[t].p)/seq.length);
          if(aux){
            const logits=Array.from({length:N},(_,q)=>{let z=u[q*O+D];for(let i=0;i<D;i++)z+=u[q*O+i]*h[i];return z});
            G.push(softmax(logits).map((p,q)=>aux*(p-targets[t].q[q])/seq.length));
          }
          H.push(h);masks.push(mask);
        }
        const dw=Array(w.length).fill(0),dv=Array(v.length).fill(0),du=Array(u.length).fill(0);let carry=Array(D).fill(0);
        for(let t=seq.length-1;t>=0;t--){
          const h=H[t+1],prev=H[t],err=E[t],back=Array(D).fill(0),o=seq[t];dv[D]+=err;
          if(aux)for(let q=0;q<N;q++)du[q*O+D]+=G[t][q];
          for(let j=0;j<D;j++){
            dv[j]+=err*h[j];let grad=carry[j]+err*v[j];
            if(aux)for(let q=0;q<N;q++){du[q*O+j]+=G[t][q]*h[j];grad+=G[t][q]*u[q*O+j]}
            const d=grad*masks[t][j],k=j*K;dw[k+o]+=d;dw[k+K-1]+=d;
            for(let i=0;i<D;i++){dw[k+A+i]+=d*prev[i];back[i]+=d*w[k+A+i]}
          }
          carry=back;
        }
        const update=(p,g)=>{for(let i=0;i<p.length;i++)p[i]-=.06*Math.max(-1,Math.min(1,g[i]))};
        update(w,dw);update(v,dv);if(aux)update(u,du);
      }
    }
    return {D,K,w,v,seed,aux};
  }
  const Q=127;
  function quantize(m){
    const {D,K,w,v}=m;
    let mw=1,mv=1;for(let i=0;i<w.length;i++)if(i%K!==K-1)mw=Math.max(mw,Math.abs(w[i]));for(let i=0;i<D;i++)mv=Math.max(mv,Math.abs(v[i]));
    const pw=2**Math.floor(Math.log2(Q/mw)),pv=2**Math.floor(Math.log2(Q/mv));
    const wi=w.map((x,i)=>Math.round(x*pw*(i%K===K-1?Q:1))),vi=v.map((x,i)=>Math.round(x*pv*(i===D?Q:1)));
    check(pw>=1&&pv>=1&&wi.every((x,i)=>i%K===K-1||Math.abs(x)<=Q)&&vi.every((x,i)=>i===D||Math.abs(x)<=Q),"INT8 weight range");
    return {...m,pw,pv,wi,vi};
  }
  function rnStep(m,h,o){
    const {D,K,pw,wi}=m;return Array.from({length:D},(_,j)=>{
      const k=j*K;let z=wi[k+o]*Q+wi[k+K-1];for(let i=0;i<D;i++)z+=wi[k+A+i]*h[i];
      check(Number.isSafeInteger(z),"RNN accumulator");return Math.min(Q,Math.max(0,Math.floor((z+Math.floor(pw/2))/pw)));
    });
  }
  function rnAction(m,h){let z=m.vi[m.D];for(let i=0;i<m.D;i++)z+=m.vi[i]*h[i];check(Number.isSafeInteger(z),"RNN output");return +(z>0)}
  const models=[];
  for(const D of [4,8])for(const seed of [11,29,47])for(const aux of [0,.35])models.push(quantize(fit(D,seed,aux)));
  const specs=[
    {name:"belief-int4",Q:15,k:8,method:"mass",bytes:4},
    {name:"belief-int8",Q:255,k:8,method:"mass",bytes:8},
    {name:"mass-k2-int8",Q:255,k:2,method:"mass",bytes:3},
    {name:"signature-k2-int8",Q:255,k:2,method:"signature",bytes:3},
    {name:"mass-k4-int8",Q:255,k:4,method:"mass",bytes:6},
    {name:"signature-k4-int8",Q:255,k:4,method:"signature",bytes:6}
  ];
  function evaluate(name,L,w){
    const metrics={};let oracleErr=0,total=0,deny=0,benign=0,leaves=0,adaptSteps=0,certMass=0,adaptWorst=0;
    const tally=(n,a,ap,dp,best)=>{
      const row=metrics[n]??(metrics[n]={error_mass:0,false_deny_mass:0,miss_mass:0,oracle_disagree_mass:0});
      row.error_mass+=a?dp:ap;row.false_deny_mass+=a?0:ap;row.miss_mass+=a?dp:0;
      row.oracle_disagree_mass+=a!==best?ap+dp:0;
    };
    function visit(seq,b,nom,compressed,hidden){
      if(seq.length===L){
        leaves++;const ap=am(b),mass=sum(b),dp=mass-ap,best=act(b);
        total+=mass;deny+=dp;benign+=ap;oracleErr+=Math.min(ap,dp);
        const t=(n,a)=>tally(n,a,ap,dp,best);
        t("bayes",best);t("nominal-filter",act(nom));t("always-deny",0);t("always-allow",1);
        for(const k of [1,2,4])t("suffix-"+k,suffixAction(seq,k,nominal));
        const ad=adaptive(seq,nominal);check(ad.action===act(nom),"adaptive certificate mismatch");
        t("adaptive-nominal",ad.action);adaptSteps+=mass*ad.steps;certMass+=ad.certified?mass:0;adaptWorst=Math.max(adaptWorst,ad.steps);
        for(let i=0;i<specs.length;i++)t(specs[i].name,act(compressed[i]));
        for(let i=0;i<models.length;i++){const m=models[i];t("rnn-"+m.D+"-seed"+m.seed+(m.aux?"-quotient":"-action"),rnAction(m,hidden[i]))}
        return;
      }
      for(let o=0;o<A;o++){
        const bc=compressed.map((x,i)=>{const s=specs[i];return norm(prune(advance(x,o,nominal),s.k,s.method),s.Q)});
        visit([...seq,o],advance(b,o,w),advance(nom,o,nominal),bc,hidden.map((h,i)=>rnStep(models[i],h,o)));
      }
    }
    visit([],initial,initial,specs.map(s=>norm(initial,s.Q)),models.map(m=>Array(m.D).fill(0)));
    check(leaves===A**L&&total===sum(w)**L&&deny+benign===total,"enumeration mass");
    check(metrics.bayes.error_mass===oracleErr&&metrics["adaptive-nominal"].error_mass===metrics["nominal-filter"].error_mass,"oracle/adaptive");
    for(const row of Object.values(metrics)){
      check(row.error_mass>=oracleErr&&row.error_mass===row.false_deny_mass+row.miss_mass,"Bayes risk lower bound");
      row.risk=row.error_mass/total;row.excess_risk=(row.error_mass-oracleErr)/total;
      row.deny_recall=1-row.miss_mass/deny;row.false_deny_rate=row.false_deny_mass/benign;
      row.oracle_disagreement=row.oracle_disagree_mass/total;
    }
    const averages={};
    for(const D of [4,8])for(const aux of [0,.35]){
      const label=aux?"quotient":"action",rs=models.filter(m=>m.D===D&&m.aux===aux).map(m=>metrics["rnn-"+D+"-seed"+m.seed+"-"+label]);
      averages["rnn-"+D+"-"+label]=Object.fromEntries(["risk","excess_risk","deny_recall","false_deny_rate","oracle_disagreement"].map(k=>[k,rs.reduce((s,r)=>s+r[k],0)/rs.length]));
    }
    return {name,horizon:L,observation_histories:leaves,total_mass:total,deny_mass:deny,allow_mass:benign,bayes_error_mass:oracleErr,bayes_risk:oracleErr/total,adaptive:{mean_suffix_steps:adaptSteps/total,certified_mass_fraction:certMass/total,worst_suffix_steps:adaptWorst,full_backward_steps:L},metrics,averages};
  }
  const families=[evaluate("nominal-length5",5,nominal),evaluate("nominal-length6",6,nominal),evaluate("shifted-length6",6,shifted)];
  const unique=new Set(train.map(r=>r.seq.join(","))).size;
  return {schema:"kernel-comp-02/v1",scope:"abstract policy, no kernel or network access",initial_state:0,quotient:next.map((n,i)=>({allow:allow[i],next:n})),observations:obs,latent_groups:groups,nominal_weights:nominal,shifted_weights:shifted,train:{sampled_histories:train.length,unique_histories:unique,max_length:4,epochs:15,seeds:[11,29,47],aux_weight:.35},compressed_specs:specs,learned_models:models.map(m=>({hidden_bytes:m.D,seed:m.seed,aux:m.aux,precision:"int8",w_scale:m.pw,v_scale:m.pv})),families};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const r=kernelComp02();
  const prior=JSON.parse(readFileSync(new URL("./summary.json",import.meta.url),"utf8"));
  if(JSON.stringify(prior.quotient)!==JSON.stringify(r.quotient))throw Error("KERNEL-COMP-01 quotient changed");
  if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");
  console.log(JSON.stringify(r.families.map(f=>({name:f.name,bayes_risk:f.bayes_risk,adaptive:f.adaptive})),null,2));
}
