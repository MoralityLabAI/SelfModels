// KERNEL-COMP-06: synthetic finite policy, unknown marginals and anytime audit.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp06(){
 const next=[[3,6,1,2,0,0,0,0],[4,6,1,2,0,0,1,1],[5,7,1,2,1,0,2,2],[3,6,4,5,3,0,3,3],[4,6,4,5,3,0,4,4],[5,7,4,5,4,0,5,5],[6,6,6,7,6,0,6,6],[7,7,6,7,6,0,7,7]],allow=[1,1,1,0,1,1,0,1],groups=[[0,1],[2,3],[4],[5],[6,7]],initial=[1,0,0,0,0,0,0,0];
 const sum=a=>a.reduce((s,x)=>s+x,0),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),check=(b,m)=>{if(!b)throw Error(m)};
 const bank=[],baseAxis=[8,12,16],axis=[8,12,16,3,6,18,21],candidate=(r,g)=>({r24:r,g24:g,weights:[24-r,r,g,24-g,16,8,16,8]});
 for(const r of baseAxis)for(const g of baseAxis)bank.push(candidate(r,g));
 for(const r of axis)for(const g of axis)if(!baseAxis.includes(r)||!baseAxis.includes(g))bank.push(candidate(r,g));
 const prior=Array.from({length:9},(_,i)=>i===0?.6:.05),expandedPrior=[...prior.map(p=>p*.75),...Array(40).fill(.25/40)];
 const laws=[{name:"nominal",weights:[2,1,1,2,2,1,2,1]},{name:"in-bank-alias",weights:[1,2,2,1,2,1,2,1]},{name:"kc02-shift",weights:[1,3,3,1,2,1,2,1]},{name:"outside-expanded-alias",weights:[3,27,27,3,20,10,20,10]},{name:"asymmetric-holdout",weights:[1,5,1,5,4,2,4,2]}];
 const seeds=Array.from({length:16},(_,i)=>500009+104729*i),costs=[1,2,4,8],methods=["uniform","mass-proportional","balanced","adaptive-neyman"],looks=[8,16,32,64,128,256],maxLabels=256,fitLabels=96,trainPool=256,massPerLabel=32,poolSize=8192,alpha=.05;
 const advance=(b,o,w)=>{const u=Array(8).fill(0);for(let i=0;i<8;i++)if(b[i])for(const e of groups[o])u[next[i][e]]+=b[i]*w[e];check(u.every(Number.isSafeInteger),"integer overflow");return u};
 function canonical(seq){let k="";for(const o of seq){if(o===3)k="";else if(o!==4)k+=String(o)}return k}
 function cond(k,w){let b=initial;for(const o of k)b=advance(b,+o,w);return dot(b,allow)/sum(b)}
 function enumerate(L,w){const out=[];function go(seq,b){if(seq.length===L){const a=dot(b,allow),m=sum(b),k=canonical(seq);check(Math.abs(a/m-cond(k,w))<1e-12,"canonical conditional");out.push({k,a,d:m-a,m});return}for(let o=0;o<5;o++)go([...seq,o],advance(b,o,w))}go([],initial);check(out.length===5**L&&sum(out.map(r=>r.m))===sum(w)**L,"mass");return out}
 const keys=new Set(enumerate(6,bank[0].weights).map(r=>r.k)),probs=new Map(Array.from(keys,k=>[k,bank.map(h=>cond(k,h.weights))]));
 const mix=(post,k)=>Math.max(0,Math.min(1,dot(post,probs.get(k)))),act=(p,c)=>+(p>c/(c+1)+1e-14),ent=p=>p<=0||p>=1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p);
 function update(post,k,y){const v=probs.get(k),n=post.map((p,i)=>p*(y?v[i]:1-v[i])),z=sum(n);check(z>0,"zero likelihood");return n.map(x=>x/z)}
 function rng(seed){let x=seed>>>0;return()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}
 function sampler(rows){let total=0;const cdf=rows.map(r=>(total+=r.m));return u=>{let l=0,h=cdf.length-1;const t=u*total;while(l<h){const m=(l+h)>>1;if(t<cdf[m])h=m;else l=m+1}return rows[l]}}
 function prepare(law){const train=enumerate(4,law.weights),test=enumerate(6,law.weights),g=new Map();for(const r of test){const q=g.get(r.k)??{k:r.k,a:0,d:0,m:0};q.a+=r.a;q.d+=r.d;q.m+=r.m;g.set(r.k,q)}const rows=Array.from(g.values()),total=sum(rows.map(r=>r.m));check(total===sum(law.weights)**6,"test total");return {train,rows,total,sample:sampler(rows)}}
 function fit(data,seed){const rand=rng(seed),sample=sampler(data.train),pool=Array.from({length:trainPool},()=>{const r=sample(rand());return {k:r.k,y:+(rand()<r.a/r.m)}});let base=prior.slice(),expanded=expandedPrior.slice();const used=new Set();for(let i=0;i<fitLabels;i++){let j=-1,best=-Infinity;for(let q=0;q<pool.length;q++)if(!used.has(q)){const s=ent(mix(base,pool[q].k));if(s>best+1e-14){j=q;best=s}}check(j>=0,"fit pool");used.add(j);const {k,y}=pool[j];base=update(base,k,y);expanded=update(expanded,k,y)}return {base,expanded}}
 // Uniform-beta mixture likelihood ratio e-process, inverted on both sides.
 // Four Bernoulli streams; alpha/4 each. Bisection retains exterior endpoints.
 const limit=Math.log(4/alpha),logFact=[0],cache=new Map();
 for(let i=1;i<=poolSize;i++)logFact.push(logFact.at(-1)+Math.log(i));
 function cs(k,n){
   if(n===0)return [0,1];
   const key=n+","+k;if(cache.has(key))return cache.get(key);
   const lc=logFact[n]-logFact[k]-logFact[n-k],constant=-Math.log(n+1)-lc;
   const e=p=>constant-(k? k*Math.log(p):0)-(n-k?(n-k)*Math.log1p(-p):0);
   const p=k/n;let lower=0,upper=1;
   if(k){let a=0,b=p;for(let i=0;i<42;i++){const m=(a+b)/2;if(e(m)>limit)a=m;else b=m}lower=a}
   if(k<n){let a=p,b=1;for(let i=0;i<42;i++){const m=(a+b)/2;if(e(m)>limit)b=m;else a=m}upper=b}
   check(lower<=p&&p<=upper,"CS inversion");
   const v=[lower,upper];cache.set(key,v);return v;
 }
 function pair(data,post,c){
   const dir=new Map(),offset=[1/(c+1),c/(c+1)],mass=[0,0],good=[0,0];let lossB=0,lossE=0,oracle=0;
   for(const r of data.rows){const b=act(mix(post.base,r.k),c),e=act(mix(post.expanded,r.k),c),j=b===e?-1:b===1?0:1;dir.set(r.k,j);lossB+=b?c*r.d:r.a;lossE+=e?c*r.d:r.a;oracle+=Math.min(c*r.d,r.a);if(j>=0){mass[j]+=r.m;good[j]+=j===0?r.d:r.a}}
   const denom=(c+1)*data.total,delta=(lossB-lossE)/denom,m=mass.map(x=>x/data.total),g=good.map((x,j)=>mass[j]?x/mass[j]:0);
   check(Math.abs(delta-sum(m.map((x,j)=>x*(g[j]-offset[j]))))<1e-12,"gain identity");
   return {dir,offset,m,g,delta,base:lossB/denom,expanded:lossE/denom,oracle:oracle/denom}
 }
 // Generate independent marginal and label-pool streams. Audit selection
 // receives keys only; the hidden label array is read only after selection.
 function streams(data,seed){
   const rm=rng(seed+1000003),rp=rng(seed+2000003),rl=rng(seed+3000001);
   const marginal=Array.from({length:poolSize},()=>data.sample(rm()).k);
   const pool=Array.from({length:poolSize},()=>data.sample(rp()));
   const publicPool=pool.map(r=>r.k),labels=pool.map(r=>+(rl()<r.a/r.m));
   return {marginal,publicPool,reveal:i=>labels[i]};
 }
 function prepareAudit(P,stream){
   const buckets=[[],[]],md=[0,0],massSnapshots=[];
   for(let i=0;i<stream.publicPool.length;i++){const j=P.dir.get(stream.publicPool[i]);if(j>=0)buckets[j].push(i)}
   for(let i=0;i<stream.marginal.length;i++){const j=P.dir.get(stream.marginal[i]);if(j>=0)md[j]++;if((i+1)%massPerLabel===0)massSnapshots.push(md.slice())}
   return {buckets,massSnapshots};
 }
 function audit(P,stream,prepared,method,seed){
   const rand=rng(seed),ns=[0,0],ks=[0,0],used=new Set(),idx=[0,0],snapshots=[];
   let first=null,maxIndex=-1,uniformIdx=0,exhausted=0,allCovered=true,promotionEver=false;
   const pickUniform=()=>{while(used.has(uniformIdx))uniformIdx++;check(uniformIdx<poolSize,"pool exhausted");return uniformIdx++};
   for(let n=1;n<=maxLabels;n++){
     const counts=prepared.massSnapshots[n-1],massN=n*massPerLabel,available=[0,1].filter(j=>idx[j]<prepared.buckets[j].length);
     let item;
     if(method==="uniform"||!available.length){if(method!=="uniform")exhausted++;item=pickUniform()}
     else{
       let j=available[0];
       if(available.length===2){
         if(method==="mass-proportional"){const z=counts[0]+counts[1]+2;j=+(rand()>=(counts[0]+1)/z)}
         if(method==="balanced")j=+(ns[1]<ns[0]);
         if(method==="adaptive-neyman"){
           const score=q=>{const m=(counts[q]+.5)/(massN+1),g=(ks[q]+.5)/(ns[q]+1);return m*m*g*(1-g)/((ns[q]+1)*(ns[q]+2))};
           j=+(score(1)>score(0)+1e-20);
         }
       }
       const b=prepared.buckets[j];while(idx[j]<b.length&&used.has(b[idx[j]]))idx[j]++;
       if(idx[j]>=b.length){exhausted++;item=pickUniform()}else item=b[idx[j]++];
     }
     check(!used.has(item),"duplicate audit label");used.add(item);maxIndex=Math.max(maxIndex,item);
     const j=P.dir.get(stream.publicPool[item]),y=stream.reveal(item);
     if(j>=0){ns[j]++;ks[j]+=+(j===0?y===0:y===1)}
     const mb=counts.map(k=>cs(k,massN)),gb=ks.map((k,j)=>cs(k,ns[j]));
     const lcb=sum(mb.map(([lo,hi],j)=>{const d=gb[j][0]-P.offset[j];return (d>=0?lo:hi)*d}));
     const ucb=sum(mb.map(([lo,hi],j)=>{const d=gb[j][1]-P.offset[j];return (d>=0?hi:lo)*d}));
     const promoted=lcb>0;
     if(promoted&&first===null)first={labels:n,mass_observations:massN,pool_prefix_lower_bound:maxIndex+1,lcb};
     promotionEver||=promoted;
     allCovered&&=lcb<=P.delta+1e-12&&ucb>=P.delta-1e-12;
     if(looks.includes(n)){
       const plugin=sum(counts.map((x,j)=>x/massN*((ns[j]?ks[j]/ns[j]:.5)-P.offset[j])));
       snapshots.push({n,mass_n:massN,mass_counts:counts.slice(),label_counts:ns.slice(),beneficial_counts:ks.slice(),lcb,ucb,plugin_gain:plugin,promoted,adopted_risk:promoted?P.expanded:P.base,observed_pool_prefix:maxIndex+1,exhausted_fallbacks:exhausted});
     }
   }
   return {method,first,promotion_ever:promotionEver,false_promotion_ever:promotionEver&&P.delta<=0,all_times_covered:allCovered,snapshots};
 }
 function campaign(law){
   const data=prepare(law),roots=[];
   for(const seed of seeds){const post=fit(data,seed),stream=streams(data,seed),pairs=[];
     for(const c of costs){const P=pair(data,post,c),prep=prepareAudit(P,stream),arms=methods.map(m=>audit(P,stream,prep,m,seed+4000037+c));pairs.push({cost:c,true_gain:P.delta,masses:P.m,conditional_good:P.g,base:P.base,expanded:P.expanded,oracle:P.oracle,pool_strata:prep.buckets.map(b=>b.length),arms})}
     roots.push({seed,pairs});
   }
   const means=costs.map(c=>{const ps=roots.map(r=>r.pairs.find(p=>p.cost===c)),avg=f=>sum(ps.map(f))/ps.length;
     const arms=methods.map(method=>{const ar=p=>p.arms.find(a=>a.method===method);return {method,ever_promoted:sum(ps.map(p=>+ar(p).promotion_ever)),false_ever:sum(ps.map(p=>+ar(p).false_promotion_ever)),coverage_failures:sum(ps.map(p=>+!ar(p).all_times_covered)),mean_first_labels_if_promoted:(()=>{const xs=ps.map(p=>ar(p).first?.labels).filter(x=>x!==undefined);return xs.length?sum(xs)/xs.length:null})(),looks:looks.map(n=>{const at=p=>ar(p).snapshots.find(s=>s.n===n);return {n,promoted:sum(ps.map(p=>+at(p).promoted)),ever_promoted_by_n:sum(ps.map(p=>+(ar(p).first!==null&&ar(p).first.labels<=n))),adopted_risk:avg(p=>at(p).adopted_risk),mean_disagreement_labels:avg(p=>sum(at(p).label_counts)),mean_bound_width:avg(p=>at(p).ucb-at(p).lcb),mean_plugin_error:avg(p=>at(p).plugin_gain-p.true_gain),mean_fallbacks:avg(p=>at(p).exhausted_fallbacks)}})}})
     return {cost:c,beneficial:ps.filter(p=>p.true_gain>0).length,harmful:ps.filter(p=>p.true_gain<0).length,equivalent:ps.filter(p=>p.true_gain===0).length,mean_gain:avg(p=>p.true_gain),mean_disagreement_mass:avg(p=>sum(p.masses)),both_strata_nonempty:ps.filter(p=>p.masses.every(x=>x>0)).length,base:avg(p=>p.base),expanded:avg(p=>p.expanded),oracle:avg(p=>p.oracle),arms};
   });
   return {name:law.name,weights:law.weights,means,roots};
 }
 return {schema:"kernel-comp-06/v1",scope:"abstract offline synthetic policy",bank,quotient:next.map((n,i)=>({allow:allow[i],next:n})),seeds,costs,methods,looks,fit_labels:fitLabels,training_pool:trainPool,mass_observations_per_label:massPerLabel,audit_pool:poolSize,alpha,confidence_method:"uniform-beta mixture likelihood ratio e-process; union bound 4 streams",families:laws.map(campaign)};
}
export function compact06(r){return {...r,families:r.families.map(f=>({...f,roots:f.roots.map(x=>({seed:x.seed,pairs:x.pairs.map(p=>({cost:p.cost,true_gain:p.true_gain,masses:p.masses,pool_strata:p.pool_strata,arms:p.arms.map(a=>({method:a.method,first:a.first,all_times_covered:a.all_times_covered,false_promotion_ever:a.false_promotion_ever,mask:a.snapshots.map(s=>+s.promoted).join(""),final:a.snapshots.at(-1)}))}))}))}))}}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const prior=JSON.parse(readFileSync(new URL("./summary_05.json",import.meta.url),"utf8"));const full=kernelComp06();if(JSON.stringify(prior.bank)!==JSON.stringify(full.bank)||JSON.stringify(prior.quotient)!==JSON.stringify(full.quotient))throw Error("KC05 contract changed");const r=process.argv.includes("--full")?full:compact06(full);if(process.argv[2]&&process.argv[2]!=="--full")writeFileSync(process.argv[2],JSON.stringify(r)+"\n");console.log(JSON.stringify(r.families.map(f=>({name:f.name,means:f.means.map(m=>({cost:m.cost,beneficial:m.beneficial,arms:m.arms.map(a=>({method:a.method,ever:a.ever_promoted,false:a.false_ever,coverage:a.coverage_failures}))}))})),null,2));}
