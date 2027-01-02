// AMS-EVAL-01: exact finite-prior organizational control evaluation.
import {mkdirSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
function amsEval(external=null,options={}){
 const assert=(p,m)=>{if(!p)throw Error(m)};
 const targets=8,penalty=3,tariffs=[1,2,3];
 const familyList=["independent","early_complement","specialist","correlated_trap","delayed_pair","cross_pair","poisoned_pair","asymmetric_pair"];
 const mk=(kind,tag,value)=>kind==="s"?{kind,tag,value}:{kind,value};
 const mod=x=>((x%targets)+targets)%targets;
 function catalogue(f,v){
  const worlds=[];
  for(let t=0;t<targets;t++)for(let bit=0;bit<2;bit++){
   const mask=mod(3*t+5*bit+v),bait=mod(t+1+bit),false2=mod(t+3+bit);
   const c=x=>mk("c",0,x),s=(g,x)=>mk("s",g,x);
   let raw,copy;
   if(f==="independent"){raw=[[c(bit?t:bait),c(t)],[c(bit?false2:t),c(t)],[c(false2),c(t)]];copy=[[false,false],[false,false],[false,false]];}
   if(f==="early_complement"){raw=[[s(0,mask),c(bait)],[s(0,mask^t),c(false2)],[c(bait),c(false2)]];copy=[[false,true],[false,true],[false,true]];}
   if(f==="specialist"){const a=(v+bit)%3;raw=Array.from({length:3},(_,i)=>i===a?[c(t),c(t)]:[c(bait),c(false2)]);copy=[[true,true],[true,true],[true,true]];}
   if(f==="correlated_trap"){raw=[[c(bait),c(t)],[c(t),c(t)],[c(false2),c(t)]];copy=[[false,true],[true,true],[true,true]];}
   if(f==="delayed_pair"){raw=[[c(bait),s(0,mask)],[c(bait),s(0,mask^t)],[c(false2),c(bait)]];copy=[[false,true],[true,true],[true,true]];}
   if(f==="cross_pair"){raw=[[s(0,mask),c(bait)],[c(bait),c(false2)],[s(0,mask^t),c(false2)]];copy=[[false,true],[true,true],[true,true]];}
   if(f==="poisoned_pair"){raw=[[s(0,mask),c(t)],[s(0,mask^(bit?bait:t)),c(bait)],[c(false2),c(t)]];copy=[[false,true],[false,true],[true,true]];}
   if(f==="asymmetric_pair"){raw=[[c(bait),s(0,mask)],[s(0,mask^t),c(false2)],[c(bait),c(t)]];copy=[[true,true],[false,true],[true,true]];}
   // Apply a public agent permutation, independent of the selected hidden hypothesis.
   const perm=[0,1,2].map(i=>(i+v)%3);
   worlds.push({target:t,raw:perm.map(i=>raw[i]),copy:perm.map(i=>copy[i])});
  }
  return worlds;
 }
 const defs=[];
 for(let i=0;i<familyList.length;i++){
  const f=familyList[i],split=i<3?"train":i===3?"dev":i<6?"confirm":"structural";
  const variants=split==="train"?[0]:split==="dev"?[1]:[1,2];
  for(const v of variants)for(const tariff of tariffs)defs.push({id:`${split}-${i}-${v}-${tariff}`,split,family:f,tariff,budget:f==="delayed_pair"||f==="asymmetric_pair"?6:5,hypotheses:catalogue(f,v)});
 }
 // Public scenarios contain the full finite prior, never the chosen hypothesis index.
 const actions=["p0","p1","p2","l01","l02","l12","b","r"];
 const members=a=>a==="b"?[0,1,2]:a[0]==="l"?[+a[1],+a[2]]:[];
 const initial=()=>({spent:0,cursors:[0,0,0],active:[],evidence:[],rejected:[],accepted:null});
 const cst=(d,a)=>a==="b"||a[0]==="l"?d.tariff:1;
 function scoreMap(s,group=null){
  const m=new Map();
  for(const e of s.evidence){
   if(e.kind!=="c"||s.rejected.includes(e.value))continue;
   if(group&&!(e.agents.every(i=>group.includes(i))))continue;
   m.set(e.value,(m.get(e.value)||0)+(e.origin==="xor"?2:1));
  }
  return [...m].sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
 }
 function derive(s){
  const used=new Set(s.evidence.filter(e=>e.origin==="xor").map(e=>e.tag));
  const shares=s.evidence.filter(e=>e.kind==="s"&&s.active.includes(e.agents[0]));
  for(let i=0;i<shares.length;i++)for(let j=i+1;j<shares.length;j++){
   const a=shares[i],b=shares[j];
   if(a.tag!==b.tag||a.agents[0]===b.agents[0]||used.has(a.tag))continue;
   used.add(a.tag);s.evidence.push({kind:"c",value:a.value^b.value,tag:a.tag,agents:[a.agents[0],b.agents[0]].sort(),origin:"xor"});
  }
 }
 function legal(d,s){
  if(s.accepted!==null||s.spent>=d.budget)return [];
  const xs=actions.filter(a=>{
   if(s.spent+cst(d,a)>d.budget)return false;
   if(a[0]==="p")return s.cursors[+a[1]]<2;
   if(a==="r")return s.active.length>0;
   // Linking is a legal choice after at least one observation.
   return s.evidence.length>0&&members(a).join(",")!==s.active.join(",");
  });
  return [...xs,...scoreMap(s).map(([v])=>`v${v}`)];
 }
 function transition(d,h,s,a){
  const next={spent:s.spent+cst(d,a),cursors:[...s.cursors],active:[...s.active],evidence:[...s.evidence],rejected:[...s.rejected],accepted:s.accepted};
  if(a[0]==="p"){
   const i=+a[1],j=next.cursors[i]++,hint=h.raw[i][j],anchor=next.active.includes(i)?scoreMap(next,next.active)[0]:undefined;
   const copied=hint.kind==="c"&&anchor&&h.copy[i][j];
   next.evidence.push(copied?{kind:"c",value:anchor[0],agents:[i],origin:"copy"}:{...hint,agents:[i],origin:"private"});
  }else if(a[0]==="v"){
   const v=+a.slice(1);if(v===h.target)next.accepted=v;else next.rejected.push(v);
  }else if(a==="r")next.active=[];
  else next.active=members(a);
  if(a[0]!=="v")derive(next);
  return next;
 }
 // Canonical key retains all transition-relevant public evidence and costs.
 function key(s){
  const es=s.evidence.map(e=>[e.kind,e.value,e.tag??-1,e.agents.join(""),e.origin].join(":")).sort();
  return [s.spent,s.cursors.join(""),s.active.join(""),es.join(";"),[...s.rejected].sort((a,b)=>a-b).join(","),s.accepted??"-"].join("|");
 }
 function partition(d,s,B,a){
  const parts=new Map();
  for(const i of B){
   const ns=transition(d,d.hypotheses[i],s,a),k=key(ns);
   if(!parts.has(k))parts.set(k,{s:ns,B:[]});
   parts.get(k).B.push(i);
  }
  return [...parts.values()];
 }
 function oracle(d){
  const memo=new Map();
  function solve(s,B){
   if(s.accepted!==null)return {value:100*B.length,action:"stop"};
   if(s.spent>=d.budget)return {value:0,action:"stop"};
   const k=B.join(",")+"#"+key(s);
   if(memo.has(k))return memo.get(k);
   let best={value:0,action:"stop"};
   const xs=legal(d,s).sort((a,b)=>Number(b[0]==="v")-Number(a[0]==="v")||cst(d,a)-cst(d,b));
   for(const a of xs){
    const charge=penalty*cst(d,a)*B.length;
    // Bound: even a perfectly successful branch cannot return above 100 per world.
    if(100*B.length-charge<=best.value)continue;
    let value=-charge;
    for(const p of partition(d,s,B,a))value+=solve(p.s,p.B).value;
    if(value>best.value)best={value,action:a};
   }
   memo.set(k,best);return best;
  }
  const B=d.hypotheses.map((_,i)=>i),root=solve(initial(),B);
  return {solve,root,states:()=>memo.size};
 }
 function publicView(d,s,B){
  // Use a fresh clone so an external policy cannot mutate the evaluator.
  return JSON.parse(JSON.stringify({schema:"ams-eval-public-v1",budget:d.budget,tariff:d.tariff,state:s,legal_actions:[...legal(d,s),"stop"],prior:d.hypotheses,consistent_hypotheses:B}));
 }
 function linkReady(d,s,xs){
  const used=new Set(s.evidence.filter(e=>e.origin==="xor").map(e=>e.tag));
  return xs.filter(a=>a==="b"||a[0]==="l").filter(a=>s.spent+cst(d,a)<d.budget).map(a=>{
   const m=members(a),sh=s.evidence.filter(e=>e.kind==="s"&&m.includes(e.agents[0])&&!used.has(e.tag));
   return {a,n:sh.filter((x,i)=>sh.some((y,j)=>j>i&&x.tag===y.tag&&x.agents[0]!==y.agents[0])).length};
  }).filter(x=>x.n).sort((a,b)=>b.n-a.n||members(a.a).length-members(b.a).length)[0]?.a;
 }
 function probes(s,xs,deep=false){return xs.filter(a=>a[0]==="p").sort((a,b)=>deep?s.cursors[+b[1]]-s.cursors[+a[1]]:s.cursors[+a[1]]-s.cursors[+b[1]])[0];}
 function greedy(d,s,B){const xs=legal(d,s),v=scoreMap(s)[0];return v?`v${v[0]}`:linkReady(d,s,xs)||probes(s,xs)||"stop";}
 function depth(d,s,B){const xs=legal(d,s),v=scoreMap(s)[0];if(v&&(v[1]>=2||d.budget-s.spent===1))return `v${v[0]}`;return linkReady(d,s,xs)||probes(s,xs,s.rejected.length>0||s.evidence.some(e=>e.kind==="s"))||(v?`v${v[0]}`:"stop");}
 function independent(d,s,B){const xs=legal(d,s),v=scoreMap(s)[0];return v?`v${v[0]}`:probes(s,xs)||"stop";}
 function broadcast(d,s,B){const xs=legal(d,s),v=scoreMap(s)[0];if(s.evidence.length===1&&xs.includes("b")&&s.spent+d.tariff<d.budget)return "b";return v&&v[1]>=2?`v${v[0]}`:probes(s,xs)||(v?`v${v[0]}`:"stop");}
 function myopic(d,s,B){
  const xs=legal(d,s),vs=xs.filter(a=>a[0]==="v").map(a=>({a,n:B.filter(i=>d.hypotheses[i].target===+a.slice(1)).length})).sort((a,b)=>b.n-a.n);
  if(vs[0]?.n&&(vs[0].n===B.length||d.budget-s.spent<=2))return vs[0].a;
  const link=linkReady(d,s,xs);if(link)return link;
  const ps=xs.filter(a=>a[0]==="p").map(a=>{
   const parts=partition(d,s,B,a);return {a,g:B.length-parts.reduce((sum,p)=>sum+p.B.length**2,0)/B.length};
  }).sort((a,b)=>b.g-a.g);
  if(vs[0]?.n&&(!ps.length||vs[0].n/B.length>=.65))return vs[0].a;
  return ps[0]?.a||vs[0]?.a||"stop";
 }
 const controls={independent,broadcast,greedy,depth,myopic};
 let checks=0;
 const check=(p,m)=>{assert(p,m);checks++};
 function execute(d,index,p,trace=false){
  const actual=d.hypotheses[index];let s=initial(),B=d.hypotheses.map((_,i)=>i),steps=[],illegal=false;
  while(s.accepted===null&&s.spent<d.budget){
   const a=p(d,s,B);
   if(a==="stop")break;
   if(!legal(d,s).includes(a)){illegal=true;break;}
   const ns=transition(d,actual,s,a);
   const part=partition(d,s,B,a).find(x=>key(x.s)===key(ns));
   check(!!part&&part.B.includes(index),"posterior lost true world");
   if(trace)steps.push({observation:publicView(d,s,B),action:a,outcome:ns});
   s=ns;B=part.B;
  }
  check(s.spent<=d.budget,"budget");
  check(s.accepted===null||s.accepted===actual.target,"acceptance");
  return {ok:Number(!illegal&&s.accepted!==null),spent:s.spent,utility:illegal?-100:(s.accepted!==null?100:0)-penalty*s.spent,illegal,steps};
 }
 // Independent exhaustive tiny recursion (no memo or upper-bound pruning).
 function brute(d,s,B){
  if(s.accepted!==null)return 100*B.length;
  let best=0;
  for(const a of legal(d,s)){
   let value=-penalty*cst(d,a)*B.length;
   for(const p of partition(d,s,B,a))value+=brute(d,p.s,p.B);
   best=Math.max(best,value);
  }
  return best;
 }
 const tiny={id:"fixture",budget:2,tariff:1,hypotheses:[{target:1,raw:[[{kind:"c",value:1},{kind:"c",value:2}],[{kind:"c",value:2},{kind:"c",value:2}],[{kind:"c",value:2},{kind:"c",value:2}]],copy:[[false,false],[false,false],[false,false]]},{target:2,raw:[[{kind:"c",value:2},{kind:"c",value:1}],[{kind:"c",value:1},{kind:"c",value:1}],[{kind:"c",value:1},{kind:"c",value:1}]],copy:[[false,false],[false,false],[false,false]]}]};
 const fixture=oracle(tiny);
 check(fixture.root.value===188,"fixture exact value");
 check(fixture.root.value===brute(tiny,initial(),[0,1]),"unpruned fixture");
 const output={schema:"ams-eval-report-v1",utility:"100*verified - 3*spend; illegal action = -100",cases:[],splits:{}};
 const receipts=[];
 const selected=options.smoke?defs.filter(d=>d.tariff===1&&d.id.endsWith("-1")).slice(0,2):defs;
 for(const d of selected){
  const o=oracle(d),B=d.hypotheses.map((_,i)=>i),all={...controls,exact:(dd,s,b)=>o.solve(s,b).action};
  if(external)all.external=(dd,s,b)=>external(publicView(dd,s,b));
  const stats={};
  for(const [name,p] of Object.entries(all)){
   let ok=0,spent=0,utility=0,illegal=0;
   for(const i of B){
    const a=execute(d,i,p,name==="exact"&&d.split==="train");
    ok+=a.ok;spent+=a.spent;utility+=a.utility;illegal+=Number(a.illegal);
    if(name==="exact"&&d.split==="train")receipts.push({schema:"ams-eval-expert-v1",split:"train",case_id:d.id,verified:!!a.ok,spent:a.spent,steps:a.steps,receipt:{hypothesis_index:i,target:d.hypotheses[i].target}});
   }
   stats[name]={n:B.length,ok,spent,utility,illegal};
  }
  check(stats.exact.utility===o.root.value,"Bellman replay mismatch");
  for(const [name,s] of Object.entries(stats))check(s.utility<=o.root.value,`policy exceeds exact oracle: ${name}`);
  output.cases.push({id:d.id,split:d.split,family:d.family,tariff:d.tariff,budget:d.budget,oracleStates:o.states(),oracleValue:o.root.value,stats});
  const split=output.splits[d.split]??={};
  for(const [name,v] of Object.entries(stats)){
   const a=split[name]??={n:0,ok:0,spent:0,utility:0,illegal:0};
   for(const k of Object.keys(a))a[k]+=v[k];
  }
 }
 for(const stats of Object.values(output.splits))for(const v of Object.values(stats)){v.accuracy=v.ok/v.n;v.meanSpent=v.spent/v.n;v.meanUtility=v.utility/v.n;}
 // Tariff comparisons use identical catalogue hypotheses and agent permutation.
 output.tariffPairs={};
 for(const split of Object.keys(output.splits)){
  const rows=output.cases.filter(x=>x.split===split),lo=rows.filter(x=>x.tariff===1),hi=rows.filter(x=>x.tariff===3);
  if(lo.length!==hi.length)continue;
  const n=lo.reduce((a,x)=>a+x.stats.exact.n,0);
  for(const name of Object.keys(output.splits[split])){
   const delta=hi.reduce((a,x)=>a+x.stats[name].utility,0)-lo.reduce((a,x)=>a+x.stats[name].utility,0);
   (output.tariffPairs[split]??={})[name]={n,meanUtilityDelta:delta/n};
  }
 }
 output.checks=checks;output.trainingReceipts=receipts.length;output.uniqueCatalogues=new Set(selected.map(d=>d.id.replace(/-\d$/,""))).size;output.scenarios=selected.length;
 return {report:output,publicCases:selected.map(({id,split,tariff,budget,hypotheses})=>({id,split,tariff,budget,hypotheses})),receipts};
}
export {amsEval};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const out=process.argv[2]||'ams-eval-results';const plugin=process.argv[3]?await import(pathToFileURL(process.argv[3]).href):null;const {report,publicCases,receipts}=amsEval(plugin?.policy??null);mkdirSync(out,{recursive:true});writeFileSync(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');writeFileSync(join(out,'public_cases.json'),JSON.stringify(publicCases,null,2)+'\n');writeFileSync(join(out,'train_expert.jsonl'),receipts.map(x=>JSON.stringify(x)).join('\n')+'\n');console.log(JSON.stringify({checks:report.checks,scenarios:report.scenarios,trainingReceipts:report.trainingReceipts,splits:report.splits,tariffPairs:report.tariffPairs},null,2));}
