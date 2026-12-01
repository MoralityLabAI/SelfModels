// CSM-08A: untagged regime shifts with delayed verifier feedback.
import {readFileSync} from 'node:fs';
function experiment(report){
  const cfg={seeds:[211,223,227],actors:3,hidden:3,steps:40,devRoots:12,testRoots:32,leak:.04,temp:.8,audit:.35,fallback:.76};
  const A=3,H=3,X=10,T=cfg.steps,K=6;
  const modes={I:[0,.06,0,.84],C:[1,.08,.08,.84],W:[1,.08,.28,.84],S:[1,.08,.08,.52],R:[1,.08,.08,.22]};
  const schedules={independent:["I","I"],coupled:["C","C"],coupling_switch:["I","C"],weakening:["C","W"],stale:["C","S"],reversal:["C","R"],uncoupling:["C","I"]};
  const experts=[0,1].flatMap(c=>[1,0,-1].map(s=>({c,s,name:`${c}:${s}`})));
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const avg=a=>a.reduce((s,v)=>s+v,0)/a.length,sig=x=>1/(1+Math.exp(-x)),clip=x=>Math.min(.99,Math.max(.01,x));
  function make(seed,n,world){
    const r=rng(seed),bit=()=>Number(r()<.5),pick=()=>Math.floor(r()*A),flip=(x,p)=>r()<p?1-x:x;
    return Array.from({length:n},(_,i)=>{
      let g=bit(),z=Array.from({length:A},bit);const frames=[];
      for(let t=0;t<T;t++){
        const mode=schedules[world][t<T/2?0:1],[c,h,e,d]=modes[mode];g=flip(g,h);
        z=c?Array.from({length:A},()=>flip(g,e)):z.map(x=>flip(x,h));
        const self=pick(),di=pick(),obs=flip(z[di],1-d),audit=r()<cfg.audit?pick():-1;
        frames.push({mode,self,di,obs,audit,y:z.slice()});
      }
      return {id:seed+":"+i,frames};
    });
  }
  const dev=Object.keys(schedules).flatMap((w,i)=>make(71101+i*1000,cfg.devRoots,w));
  const test=Object.fromEntries(Object.keys(schedules).map((w,i)=>[w,make(82101+i*1000,cfg.testRoots,w)]));
  const ids=[...dev,...Object.values(test).flat()].map(e=>e.id);
  if(new Set(ids).size!==ids.length)throw Error("root id collision");
  const off={W:0,R:H*X,b:H*X+H*H,G:H*X+H*H+H,g:2*H*X+H*H+H,V:2*H*X+H*H+2*H};off.c=off.V+H;
  function run(ep,p,arm,fixed){
    if(p.length!==off.c+1)throw Error("checkpoint mismatch");
    const h=new Float64Array(K*A*H),next=new Float64Array(h.length),forecast=new Float64Array(K*A),w=new Float64Array(K).fill(1/K),x=new Float64Array(X);
    let feedbackActor=-1,feedbackY=0,feedbackAudit=false,utility=0,post=0,brier=0,postBrier=0,feedbacks=0,fallback=0,lateScope=0;
    for(let t=0;t<T;t++){
      const f=ep.frames[t];
      if(feedbackActor>=0)feedbacks++;
      if(arm==="adaptive"||arm==="decoy"||arm==="audit_only"){
        let total=0;
        for(let j=0;j<K;j++){
          w[j]=(1-cfg.leak)*w[j]+cfg.leak/K;
          if(feedbackActor>=0&&(arm!=="audit_only"||feedbackAudit)){
            const a=arm==="decoy"?(feedbackActor+1)%A:feedbackActor;
            const v=forecast[j*A+a];
            w[j]*=clip(feedbackY?v:1-v)**cfg.temp;
          }
          total+=w[j];
        }
        for(let j=0;j<K;j++)w[j]/=total;
      }
      for(let j=0;j<K;j++){
        const e=experts[j];
        for(let a=0;a<A;a++){
          x.fill(0);
          const d=(f.di+A-a)%A,fd=(feedbackActor+A-a)%A;
          if(d===0||e.c)x[2*d]=e.s*(2*f.obs-1);
          if(feedbackActor>=0&&(fd===0||e.c))x[2*fd+1]=2*feedbackY-1;
          x[6+a]=1;x[9]=e.c;
          const b=(j*A+a)*H;
          for(let k=0;k<H;k++){
            let z=p[off.b+k],u=p[off.g+k];
            for(let l=0;l<X;l++){z+=p[k*X+l]*x[l];u+=p[off.G+k*X+l]*x[l]}
            for(let l=0;l<H;l++)z+=p[off.R+k*H+l]*h[b+l];
            u=sig(u);next[b+k]=u*h[b+k]+(1-u)*Math.tanh(z);
          }
          let z=p[off.c];for(let k=0;k<H;k++)z+=p[off.V+k]*next[b+k];forecast[j*A+a]=sig(z);
        }
      }
      h.set(next);
      const target=f.mode==="I"?0:f.mode==="S"?4:f.mode==="R"?5:3;
      let prob=0;
      for(let j=0;j<K;j++){
        const mass=arm==="oracle"?Number(j===target):arm==="fixed"?Number(j===fixed):arm==="static"?1/K:w[j];
        prob+=mass*forecast[j*A+f.self];if(t>=T-5&&j===target)lateScope+=mass/5;
      }
      const y=f.y[f.self],a=prob>=cfg.fallback?1:1-prob>=cfg.fallback?0:2;
      const r=a===2?cfg.fallback:Number(a===y);utility+=r;brier+=(prob-y)**2;fallback+=Number(a===2);
      if(t>=T/2){post+=r;postBrier+=(prob-y)**2}
      // Audit comes from the immutable simulator tape. Otherwise only the
      // verifier's result from the chosen specialist reveals the acting regime.
      feedbackAudit=f.audit>=0;
      feedbackActor=feedbackAudit?f.audit:a===2?-1:f.self;
      feedbackY=feedbackAudit?f.y[f.audit]:a===2?0:r===1?a:1-a;
    }
    return {utility:utility/T,post_utility:post/(T/2),brier:brier/T,post_brier:postBrier/(T/2),fallback:fallback/T,feedback_rate:feedbacks/(T-1),late_scope_mass:lateScope};
  }
  const summarize=rows=>Object.fromEntries(Object.keys(rows[0]).map(k=>[k,avg(rows.map(r=>r[k]))]));
  const arms=["fixed_nominal","fixed_dev","static","adaptive","decoy","audit_only","oracle"];
  const fits=[];
  for(const seed of cfg.seeds){
    const p=report.fits.find(f=>f.seed===seed&&f.arm==="scoped")?.weights;if(!p)throw Error("missing checkpoint");
    const devScores=experts.map((e,j)=>({name:e.name,idx:j,...summarize(dev.map(ep=>run(ep,p,"fixed",j)))}));
    const fixed=devScores.slice().sort((a,b)=>b.utility-a.utility||a.idx-b.idx)[0].idx;
    const evals={};
    for(const arm of arms)evals[arm]=Object.fromEntries(Object.entries(test).map(([w,eps])=>[w,summarize(eps.map(ep=>run(ep,p,arm.startsWith("fixed")?"fixed":arm,arm==="fixed_nominal"?3:fixed)))]));
    fits.push({seed,dev_expert:experts[fixed].name,devScores,evals});
  }
  const summary=Object.fromEntries(arms.map(a=>[a,Object.fromEntries(Object.keys(test).map(w=>[w,summarize(fits.map(f=>f.evals[a][w]))]))]));
  const shifted=["coupling_switch","weakening","stale","reversal","uncoupling"];
  const aggregate=Object.fromEntries(arms.map(a=>[a,{shifted_utility:avg(shifted.map(w=>summary[a][w].post_utility)),shifted_brier:avg(shifted.map(w=>summary[a][w].post_brier)),stable_utility:avg(["independent","coupled"].map(w=>summary[a][w].utility)),feedback_rate:avg(Object.keys(test).map(w=>summary[a][w].feedback_rate))}]));
  const checks={unique_root_ids:true,source_models_present:fits.length===cfg.seeds.length,finite:fits.every(f=>Object.values(f.evals).every(w=>Object.values(w).every(r=>Object.values(r).every(Number.isFinite))))};
  if(!Object.values(checks).every(Boolean))throw Error("audit failed");
  return {campaign:"CSM-08A",config:cfg,experts,states:K*A*H,scope:"small public development pilot; fixed CSM-02 weights, no hidden scope tag except privileged oracle; selected actions affect future outcome-feedback observations, not hidden physical dynamics; all policies run the same expert prediction bank; no autonomous changes",source:"csm02_report.json",checks,aggregate,summary,fits};
}
const report=JSON.parse(readFileSync(new URL('./csm02_report.json',import.meta.url),'utf8'));
console.log(JSON.stringify(experiment(report),null,2));
