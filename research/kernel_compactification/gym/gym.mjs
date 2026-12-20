// KC-GYM-01, CPU-only, standard library. Exact synthetic mathematical tasks.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function gymCore(){
 const VERSION="kc-gym-v1",splits={train:40,dev:8,test:16,challenge:8},families=["cone","equivalence","synthesis","rank","orbit","invariant","entry","halt","gate"];
 const bankCache=new Map();
 const assert=(c,m)=>{if(!c)throw Error(m)};
 const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b),uniq=a=>[...new Set(a)].sort((x,y)=>x-y);
 const int=(x,lo,hi)=>Number.isSafeInteger(x)&&x>=lo&&x<=hi;
 const arr=(x,max=4096)=>Array.isArray(x)&&x.length<=max;
 const rnd=seed=>{let x=seed>>>0||1;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}};
 const shuffle=(a,r)=>{const b=a.slice();for(let i=b.length-1;i>0;i--){const j=r(i+1);[b[i],b[j]]=[b[j],b[i]]}return b};
 const clamp=(x,n)=>Math.min(n-1,Math.max(0,x));
 const pc=x=>{let n=0;for(;x;x&=x-1)n++;return n};
 const bit=(m,t)=>Number((m>>BigInt(t))&1n);
 const support=w=>w.reduce((s,a)=>s|(s<<BigInt(a)),1n);
 const finiteSupport=(w,max)=>{let s=new Set([0]);for(const a of w){const t=[...s];for(const x of t)if(x+a<=max)s.add(x+a)}return s};
 const operations=["orL1","orL2","orR1","xorL1","xorR2","andL1","andR1","rotL1","invert","evenMask"];
 function apply(w,o,x){const M=(1<<w)-1;switch(o){
  case "orL1":return(x|(x<<1))&M;case "orL2":return(x|(x<<2))&M;case "orR1":return(x|(x>>>1))&M;
  case "xorL1":return(x^(x<<1))&M;case "xorR2":return(x^(x>>>2))&M;case "andL1":return(x&(x<<1))&M;case "andR1":return(x&(x>>>1))&M;
  case "rotL1":return((x<<1)|(x>>>(w-1)))&M;case "invert":return x^M;case "evenMask":return x&85;default:throw Error("unknown op")
 }}
 const exec=(w,p,x)=>p.reduce((v,o)=>apply(w,o,v),x);
 function bank(w,d){const k=w+":"+d;if(bankCache.has(k))return bankCache.get(k);
  const N=1<<w,found=new Map();let front=[{p:[],v:Array.from({length:N},(_,i)=>i)}];
  for(let n=0;n<=d;n++){const next=[];for(const c of front){const s=c.v.join(",");if(!found.has(s))found.set(s,c);if(n<d)for(const o of operations)next.push({p:[...c.p,o],v:c.v.map(x=>apply(w,o,x))})}front=next}
  const b=[...found.values()];bankCache.set(k,b);return b;
 }
 const instructions={
  cone:"Return {coordinates:[...],bits:[...],answers:[...]}. Coordinates are the sorted backward cone D_h from Q: D0=Q; Dnext=D union {t-a>=0:t in D,a in A}. Bits are initial subset-sum membership on those coordinates. Answers are exact query bits in the supplied query order after adding every weight in sequence.",
  equivalence:"Return {equivalent:true} if both initial weight lists agree on all query answers after every allowed continuation of length <= horizon, including empty. Otherwise return {equivalent:false,path:[...],target:integer,left:0|1,right:0|1}; the path must be a shortest distinguishing continuation. Any shortest witness is accepted.",
  synthesis:"The grammar is an ordered sequence of 0..maxDepth named operations. All operations truncate to width bits after each step; identity is the empty sequence. Return {status:'unique',program:[...]} for exactly one consistent semantic function; {status:'ambiguous',program:[...],alternative:[...],witness:integer} for >=2 distinct consistent functions with differing output on witness; or {status:'inconsistent'} if none. Programs equivalent on every input count as one function. DSL: orL1=x OR (x<<1), orL2 uses 2, orR1=x OR (x>>1), xorL1=x XOR (x<<1), xorR2=x XOR (x>>2), andL1=x AND (x<<1), andR1=x AND (x>>1), rotL1=width-bit rotate left 1, invert=bitwise complement, evenMask=x AND 85. Right shifts are unsigned.",
  rank:"Each dictionary is a list of monomial masks m. Feature at input x is 1 iff (x AND m)=m. Return {probes:[...]} of distinct width-bit inputs whose GF(2) feature matrix has full column rank for every dictionary. All generated tasks admit the dimension lower bound (largest dictionary size); attain it. Probe order is irrelevant.",
  orbit:"The given next array defines an autonomous deterministic finite map, indexed from zero. Readout is observation[state]. Return {mu:integer,period:positive integer,reduced:integer,output:integer}, with minimal eventual preperiod mu and minimal positive eventual period of the observation sequence from root. reduced=depth if depth<mu, else mu+(depth-mu)%period. Output is observation at that depth. This is an observation certificate, not state equality.",
  invariant:"The next lists define all possible successors, including all actions/uncertainties. Return {safe:[sorted state IDs],path:null|[...]} where safe is exactly the set of states whose current label remains unchanged along every finite continuation. If root is safe return null path; otherwise give a shortest path of state IDs including root and ending at a different observation. Every edge must be allowed.",
  entry:"The next lists contain all possible successors. For root, return {status:'certified',depth:integer,label:integer} at the earliest depth such that every path of that length and every longer path has the same observation label. If no finite depth suffices, return {status:'abstain'}. All lists are nonempty. Do not infer stability from a sampled path.",
  halt:"Given integer contraction scale D, coefficient A, slack B, verified error epsilon, current tracking error E, residual res, center z, domain 0..N-1 and ordered thresholds, use the invariant-ball contract. If A>=D return {status:'abstain',radius:null}. Otherwise find minimum integer R>=E with A*R+B+D*(epsilon+res)<=D*R. If every domain state within R of z lies in the same observation bin (number of thresholds <= state), return {status:'certified',radius:R,label:bin}; otherwise {status:'abstain',radius:R}. This is a sufficient guard only.",
  gate:"Given common integer denominator D, two direction disagreement masses m_j in intervals [lo,hi], and correctness probabilities g_j in [lo,hi] (all numerators), offsets o_j (numerators), compute the exact interval box enclosure of sum m_j*(g_j-o_j) in units of 1/D^2. Return {lower:integer,upper:integer,status:'promote'|'reject'|'undecided'}; promote iff lower>0, reject iff upper<0, otherwise undecided. This is interval algebra; no statistical confidence level is implied."
 };
 function cone(p){let c=new Set(p.q);for(let h=0;h<p.horizon;h++){const n=new Set(c);for(const t of c)for(const a of p.actions)if(t>=a)n.add(t-a);c=n}return [...c].sort((a,b)=>a-b)}
 function behavior(p){
  const M=(1n<<BigInt(Math.max(...p.q)+1))-1n,q=[{l:support(p.left)&M,r:support(p.right)&M,path:[]}],seen=new Set();
  for(let k=0;k<q.length;k++){const x=q[k],key=x.l+":"+x.r;if(seen.has(key))continue;seen.add(key);
   for(const t of p.q){const l=bit(x.l,t),r=bit(x.r,t);if(l!==r)return{equivalent:false,path:x.path,target:t,left:l,right:r}}
   if(x.path.length<p.horizon)for(const a of p.actions)q.push({l:(x.l|(x.l<<BigInt(a)))&M,r:(x.r|(x.r<<BigInt(a)))&M,path:[...x.path,a]})
  }return{equivalent:true}
 }
 function bruteEquiv(p){const max=Math.max(...p.q),A=finiteSupport(p.left,max),B=finiteSupport(p.right,max);let level=[{a:A,b:B,path:[]}];
  for(let h=0;h<=p.horizon;h++){const next=[];for(const n of level){for(const t of p.q)if(n.a.has(t)!==n.b.has(t))return{depth:h};if(h<p.horizon)for(const w of p.actions){const extend=s=>new Set([...s,...[...s].map(x=>x+w).filter(x=>x<=max)]);next.push({a:extend(n.a),b:extend(n.b),path:[]})}}level=next}return{depth:null}
 }
 function consistent(p){return bank(p.width,p.maxDepth).filter(c=>p.observations.every(([x,y])=>c.v[x]===y))}
 // Fixed reference orbit uses immutable original state-cycle start.
 function orbitRef(p){
  const seen=new Map(),xs=[];let z=p.root;while(!seen.has(z)){seen.set(z,xs.length);xs.push(z);z=p.next[z]}const start=seen.get(z),cycle=xs.length-start;
  const o=t=>p.observation[xs[t<xs.length?t:start+(t-start)%cycle]];
  let period=1;for(;period<=cycle;period++)if(cycle%period===0&&xs.slice(start).every((_,i)=>o(start+i)===o(start+i+period)))break;
  let mu=start;while(mu>0&&o(mu-1)===o(mu-1+period))mu--;
  const reduced=p.depth<mu?p.depth:mu+(p.depth-mu)%period;
  return {mu,period,reduced,output:o(p.depth)}
 }
 function safeBFS(p){const n=p.next.length,back=Array.from({length:n},()=>[]),dist=Array(n).fill(-1),to=Array(n).fill(-1),q=[];
  for(let x=0;x<n;x++)for(const y of p.next[x]){back[y].push(x);if(p.observation[y]!==p.observation[x]&&dist[x]===-1){dist[x]=1;to[x]=y;q.push(x)}}
  for(let k=0;k<q.length;k++){const y=q[k];for(const x of back[y])if(dist[x]===-1&&p.observation[x]===p.observation[y]){dist[x]=dist[y]+1;to[x]=y;q.push(x)}}
  const path=dist[p.root]<0?null:[p.root];if(path){let x=p.root;for(let i=0;i<dist[p.root];i++){x=to[x];path.push(x)}}
  return {safe:dist.flatMap((d,x)=>d<0?[x]:[]),path,dist};
 }
 function safeIter(p){let S=p.next.map(()=>true),depth=p.next.map(()=>-1),k=0;while(true){k++;const T=S.map((s,x)=>s&&p.next[x].every(y=>S[y]&&p.observation[x]===p.observation[y]));for(let i=0;i<S.length;i++)if(S[i]&&!T[i])depth[i]=k;if(eq(S,T))return{safe:S.flatMap((v,x)=>v?[x]:[]),dist:depth};S=T;assert(k<=p.next.length+1,"safe termination")}}
 function entry(p){const s=new Set(safeBFS(p).safe);let labels=p.observation.map((o,x)=>s.has(x)?o:-1),depth=labels.map(x=>x<0?-1:0);
  for(let k=1;k<=p.next.length;k++){const next=labels.map((v,x)=>v>=0?v:p.next[x].every(y=>labels[y]>=0&&labels[y]===labels[p.next[x][0]])?labels[p.next[x][0]]:-1);
   for(let x=0;x<next.length;x++)if(labels[x]<0&&next[x]>=0)depth[x]=k;if(eq(next,labels))break;labels=next}
  return depth[p.root]<0?{status:"abstain"}:{status:"certified",depth:depth[p.root],label:labels[p.root]};
 }
 function entryCheck(p){const n=p.next.length,S=new Set(safeIter(p).safe);let reachable=new Set([p.root]);
  // Set propagation can cycle. If a stable-label target is attainable at
  // any finite depth, universal backward entry reaches it in <= n rounds.
  for(let k=0;k<=n;k++){const a=[...reachable],l=p.observation[a[0]];if(a.every(x=>S.has(x)&&p.observation[x]===l))return{status:"certified",depth:k,label:l};reachable=new Set(a.flatMap(x=>p.next[x]))}
  return{status:"abstain"}
 }
 function rank(d,probes){const rows=Array(d.length).fill(0n);let n=0;for(const x of probes){let v=0n;for(let j=0;j<d.length;j++)if((x&d[j])===d[j])v|=1n<<BigInt(j);for(let j=d.length-1;j>=0;j--)if((v>>BigInt(j))&1n){if(rows[j])v^=rows[j];else{rows[j]=v;n++;break}}}return n}
 const label=(p,x)=>p.thresholds.filter(t=>x>=t).length;
 function halt(p){if(p.A>=p.D)return{status:"abstain",radius:null};const R=Math.max(p.E,Math.ceil((p.B+p.D*(p.epsilon+p.res))/(p.D-p.A)));
  return label(p,clamp(p.z-R,p.N))===label(p,clamp(p.z+R,p.N))?{status:"certified",radius:R,label:label(p,p.z)}:{status:"abstain",radius:R}
 }
 function gate(p){let lower=0,upper=0;for(const d of p.directions){const vals=d.mass.flatMap(m=>d.good.map(g=>m*(g-d.offset)));lower+=Math.min(...vals);upper+=Math.max(...vals)}return{lower,upper,status:lower>0?"promote":upper<0?"reject":"undecided"}}
 function solve(t){const p=t.problem;switch(t.family){
  case "cone":{const c=cone(p),s=support(p.weights),f=support([...p.weights,...p.sequence]);return{coordinates:c,bits:c.map(x=>bit(s,x)),answers:p.q.map(x=>bit(f,x))}}
  case "equivalence":return behavior(p);
  case "synthesis":{const b=consistent(p);if(!b.length)return{status:"inconsistent"};if(b.length===1)return{status:"unique",program:b[0].p};return{status:"ambiguous",program:b[0].p,alternative:b[1].p,witness:b[0].v.findIndex((y,x)=>y!==b[1].v[x])}}
  case "rank":{const masks=Array.from({length:p.colors},(_,i)=>Array.from({length:p.width},(_,j)=>j).filter(j=>j%p.colors===i).reduce((a,j)=>a|(1<<j),0));return{probes:Array.from({length:1<<p.colors},(_,i)=>i).filter(i=>pc(i)<=p.degree).map(i=>masks.reduce((x,m,j)=>x|((i>>j)&1?m:0),0)).sort((a,b)=>a-b)}}
  case "orbit":return orbitRef(p);
  case "invariant":{const {safe,path}=safeBFS(p);return{safe,path}}
  case "entry":return entry(p);
  case "halt":return halt(p);
  case "gate":return gate(p);
 }}
 function verify(t,a){try{const p=t.problem;if(a===null||typeof a!=="object"||Array.isArray(a))return false;switch(t.family){
  case "cone":{const c=cone(p),max=Math.max(...p.q),s=finiteSupport(p.weights,max),f=finiteSupport([...p.weights,...p.sequence],max);return eq(a.coordinates,c)&&eq(a.bits,c.map(x=>+s.has(x)))&&eq(a.answers,p.q.map(x=>+f.has(x)))}
  case "equivalence":{const d=bruteEquiv(p).depth;if(d===null)return a.equivalent===true;if(a.equivalent!==false||!arr(a.path,10)||a.path.length!==d||!a.path.every(x=>p.actions.includes(x))||!p.q.includes(a.target))return false;const max=Math.max(...p.q),l=+finiteSupport([...p.left,...a.path],max).has(a.target),r=+finiteSupport([...p.right,...a.path],max).has(a.target);return l!==r&&a.left===l&&a.right===r}
  case "synthesis":{const b=consistent(p),status=b.length===0?"inconsistent":b.length===1?"unique":"ambiguous";if(a.status!==status)return false;if(!b.length)return true;
   const valid=v=>arr(v,p.maxDepth)&&v.every(o=>operations.includes(o))&&p.observations.every(([x,y])=>exec(p.width,v,x)===y);
   if(!valid(a.program))return false;if(status==="unique")return true;return valid(a.alternative)&&int(a.witness,0,(1<<p.width)-1)&&exec(p.width,a.program,a.witness)!==exec(p.width,a.alternative,a.witness)}
  case "rank":return arr(a.probes,1024)&&a.probes.length===Math.max(...p.dictionaries.map(d=>d.length))&&new Set(a.probes).size===a.probes.length&&a.probes.every(x=>int(x,0,(1<<p.width)-1))&&p.dictionaries.every(d=>rank(d,a.probes)===d.length);
  case "orbit":{const n=p.next.length,obs=[];let x=p.root;for(let i=0;i<=3*n;i++){obs.push(p.observation[x]);x=p.next[x]}
   if(!int(a.mu,0,n-1)||!int(a.period,1,n)||a.mu+a.period>n)return false;
   // Compare an entire state-space bound beyond a candidate period.
   const valid=(m,k)=>{for(let i=m;i<=2*n;i++)if(obs[i]!==obs[i+k])return false;return true};
   if(!valid(a.mu,a.period))return false;
   for(let k=1;k<a.period;k++)if(valid(n,k))return false;
   if(a.mu>0&&valid(a.mu-1,a.period))return false;
   const red=p.depth<a.mu?p.depth:a.mu+(p.depth-a.mu)%a.period;return a.reduced===red&&a.output===obs[red]}
  case "invariant":{const o=safeIter(p);if(!eq(a.safe,o.safe))return false;const d=o.dist[p.root];if(d<0)return a.path===null;if(!arr(a.path,p.next.length+1)||a.path.length!==d+1||a.path[0]!==p.root||!a.path.every(x=>int(x,0,p.next.length-1)))return false;return a.path.slice(1).every((x,i)=>p.next[a.path[i]].includes(x))&&p.observation[a.path.at(-1)]!==p.observation[p.root]}
  case "entry":{const v=entryCheck(p);return a.status===v.status&&(v.status==="abstain"||(a.depth===v.depth&&a.label===v.label))}
  case "halt":{if(p.A>=p.D)return a.status==="abstain"&&a.radius===null;
   const C=p.B+p.D*(p.epsilon+p.res);if(!int(a.radius,p.E,100000)||p.A*a.radius+C>p.D*a.radius||(a.radius>p.E&&p.A*(a.radius-1)+C<=p.D*(a.radius-1)))return false;
   const same=Array.from({length:p.N},(_,x)=>x).filter(x=>Math.abs(x-p.z)<=a.radius).every(x=>label(p,x)===label(p,p.z));return same?a.status==="certified"&&a.label===label(p,p.z):a.status==="abstain"}
  case "gate":{let lo=0,hi=0;for(const d of p.directions){const [ml,mh]=d.mass,[gl,gh]=d.good;const a0=gl-d.offset,b0=gh-d.offset;lo+=(a0<0?mh:ml)*a0;hi+=(b0>0?mh:ml)*b0}return a.lower===lo&&a.upper===hi&&a.status===(lo>0?"promote":hi<0?"reject":"undecided")}
 }}catch{return false}}
 function problem(f,d,split,r){
  const ch=split==="challenge",k=d+(ch?1:0),n=16+8*k;
  const pick=(a,b)=>a+r(b-a+1);
  const weights=()=>Array.from({length:4+k},()=>pick(1,8+5*k)).sort((a,b)=>a-b);
  const q=()=>uniq(Array.from({length:3+k},()=>pick(3,14+8*k)));
  const actions=()=>uniq(Array.from({length:2+Math.min(k,2)},()=>pick(1,5+k)));
  switch(f){
   case "cone":{const a=actions(),h=2+k;return{weights:weights(),q:q(),actions:a,horizon:h,sequence:Array.from({length:h},()=>a[r(a.length)])}}
   case "equivalence":{const l=weights(),qs=q(),a=actions(),h=1+k;let right=r(2)?weights():[...l,Math.max(...qs)+pick(1,9)];right.sort((x,y)=>x-y);return{left:l,right,q:qs,actions:a,horizon:h}}
   case "synthesis":{const w=4+Math.min(k,4),D=k>=2?3:2,N=1<<w,b=bank(w,D),mode=r(5),target=b[r(b.length)],order=shuffle(Array.from({length:N},(_,i)=>i),r);let v=b,observations=[];
    if(mode===0){const x=order.find(x=>{const y=target.v[x];return b.filter(c=>c.v[x]===y).length>1});if(x!==undefined)return{width:w,maxDepth:D,observations:[[x,target.v[x]]]}}
    const special=mode===1;for(const x of order){const y=special?(x+1)%N:target.v[x];observations.push([x,y]);v=v.filter(c=>c.v[x]===y);if(!v.length||(!special&&v.length===1))break}
    return{width:w,maxDepth:D,observations}
   }
   case "rank":{const colors=2+Math.min(k,3),degree=1+r(colors),width=colors*pick(2,ch?4:3),windows=shuffle(Array.from({length:width-colors+1},(_,i)=>i),r).slice(0,Math.min(width-colors+1,3+k)),dicts=windows.map(start=>{const dep=Array.from({length:colors},(_,j)=>start+j);return Array.from({length:1<<colors},(_,i)=>i).filter(i=>pc(i)<=degree).map(i=>dep.reduce((x,b,j)=>x|(((i>>j)&1)<<b),0)).sort((a,b)=>a-b)});return{width,colors,degree,dictionaries:dicts}}
   case "orbit":{const N=12+8*k,per=pick(1,Math.min(N-1,3+2*k)),tail=pick(0,N-per),next=Array.from({length:N},()=>r(N));for(let i=0;i<tail+per-1;i++)next[i]=i+1;next[tail+per-1]=tail;const obs=Array.from({length:N},()=>r(2+k));if(r(3)===0)for(let i=tail;i<tail+per;i++)obs[i]=obs[tail];return{next,observation:obs,root:r(2)?0:r(N),depth:pick(50,1000*(k+1))}}
   case "invariant":case "entry":{const N=n,obs=Array.from({length:N},(_,i)=>Math.floor(i/(N/4))),next=Array.from({length:N},(_,x)=>{const bin=obs[x],lo=bin*N/4,hi=lo+N/4-1;if(r(5)===0)return uniq([x,r(N)]);if(r(3)===0)return uniq([x,lo+r(hi-lo+1)]);return uniq([Math.min(N-1,x+1),r(2)?x:Math.min(N-1,x+2)])});return{next,observation:obs,root:r(N)}}
   case "halt":{const N=64+16*k,D=8,A=pick(1,9),B=r(8),epsilon=r(5+k),res=r(4+k),E=r(7+k),z=r(N),thresholds=uniq([Math.floor(N/4),Math.floor(N/2),Math.floor(3*N/4)]);return{N,D,A,B,epsilon,res,E,z,thresholds}}
   case "gate":{const D=1000,cost=[1,2,4,8][r(4)],o=Math.floor(D/(cost+1)),directions=[o,D-o].map(offset=>{const m=pick(0,300),g=pick(0,900);return{mass:[m,Math.min(D,m+pick(0,30+10*k))],good:[g,Math.min(D,g+pick(0,70+30*k))],offset}});return{D,directions}}
 }}
 function generate(){
  const out=[],seen=new Set();
  for(const [split,count] of Object.entries(splits))for(const [fi,f] of families.entries())for(let d=0;d<3;d++){
   const r=rnd(71037+Object.keys(splits).indexOf(split)*1000003+fi*1009+d*10007);let got=0,attempts=0;
   while(got<count){assert(++attempts<20000,"generation exhausted "+split+" "+f+" "+d);const p=problem(f,d,split,r),key=f+":"+JSON.stringify(p);if(seen.has(key))continue;seen.add(key);const t={id:`${VERSION}-${split}-${f}-${d}-${String(got).padStart(3,"0")}`,split,family:f,difficulty:d,problem:p,instruction:instructions[f]};out.push(t);got++}
  }
  return out
 }
 function corrupt(t,a){const b=JSON.parse(JSON.stringify(a));switch(t.family){
  case "cone":b.bits[0]=1-b.bits[0];break;case "equivalence":b.equivalent=!b.equivalent;break;case "synthesis":b.status=b.status==="unique"?"ambiguous":"unique";break;
  case "rank":b.probes.pop();break;case "orbit":b.output=-1;break;case "invariant":b.safe=b.safe.includes(0)?b.safe.filter(x=>x!==0):uniq([...b.safe,0]);break;
  case "entry":b.status=b.status==="certified"?"abstain":"certified";break;case "halt":b.radius=-1;break;case "gate":b.lower++;break;
 }return b}
 function smoke(){const all=generate(),counts={},categories={};let passed=0,rejected=0;
  for(const t of all){const a=solve(t);assert(verify(t,a),"reference failed "+t.id+" "+JSON.stringify(t.problem)+" "+JSON.stringify(a));assert(!verify(t,corrupt(t,a)),"corruption accepted "+t.id);assert(!verify(t,null),"null accepted");passed++;rejected++;counts[t.split]=(counts[t.split]??0)+1;
   const category=a.status??(t.family==="equivalence"?String(a.equivalent):t.family==="invariant"?(a.path===null?"safe":"unsafe"):"checked");const key=t.split+":"+t.family+":"+category;categories[key]=(categories[key]??0)+1
  }return{schema:VERSION,total:all.length,reference_passed:passed,corruptions_rejected:rejected,null_rejected:all.length,split_counts:counts,families,category_counts:categories,exact_public_problem_duplicates:0}
 }
 return {VERSION,families,splits,instructions,generate,solve,verify,smoke}
}
const gym=gymCore();
const jsonl=rows=>rows.map(x=>JSON.stringify(x)).join("\n")+"\n";
const read=p=>readFileSync(p,"utf8").split(/\r?\n/).filter(x=>x.trim()).map(x=>JSON.parse(x));
function write(p,x){if(p)writeFileSync(p,x);else process.stdout.write(x)}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const [cmd,...args]=process.argv.slice(2);
 if(cmd==="smoke"){write(args[0],JSON.stringify(gym.smoke(),null,2)+"\n")}
 else if(cmd==="generate"){const [split,path]=args;if(!Object.hasOwn(gym.splits,split))throw Error("split must be train/dev/test/challenge");write(path,jsonl(gym.generate().filter(t=>t.split===split)))}
 else if(cmd==="solve"){const [path,out]=args;write(out,jsonl(read(path).map(t=>({id:t.id,answer:gym.solve(t)}))))}
 else if(cmd==="score"){const [path,pred,out]=args,ts=read(path),ps=read(pred),by=new Map();for(const p of ps){if(by.has(p.id))throw Error("duplicate prediction "+p.id);by.set(p.id,p.answer)}const ids=new Set(ts.map(t=>t.id));if(ps.some(p=>!ids.has(p.id)))throw Error("unknown prediction ID");const cells={},failures=[];let correct=0;for(const t of ts){const ok=gym.verify(t,by.get(t.id));correct+=+ok;for(const key of [t.family,t.family+"/difficulty-"+t.difficulty]){const c=cells[key]??(cells[key]={correct:0,total:0});c.correct+=+ok;c.total++}if(!ok)failures.push(t.id)}write(out,JSON.stringify({schema:gym.VERSION,total:ts.length,correct,accuracy:correct/ts.length,missing:ts.filter(t=>!by.has(t.id)).length,cells,failures},null,2)+"\n")}
 else if(cmd==="export-train"){write(args[0],jsonl(gym.generate().filter(t=>t.split==="train").map(t=>{const a=gym.solve(t);if(!gym.verify(t,a))throw Error("unverified training example");return{id:t.id,source:"MoralityLabAI/SelfModels/KC-GYM-01",license:"review-repository-license-before-ingestion",split:"train",family:t.family,difficulty:t.difficulty,messages:[{role:"user",content:t.instruction+"\n\n"+JSON.stringify(t.problem)+"\nReturn exactly one JSON object."},{role:"assistant",content:JSON.stringify(a)}],verification:"finite-mathematical-oracle-v1"}})))}
 else throw Error("Commands: smoke [receipt.json] | generate SPLIT [tasks.jsonl] | solve TASKS [answers.jsonl] | score TASKS ANSWERS [scores.json] | export-train [train.jsonl]");
}
