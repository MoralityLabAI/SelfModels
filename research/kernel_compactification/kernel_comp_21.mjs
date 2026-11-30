// KC21: exact GF(2) Boolean polynomial composition and degree/dependency probe checks.
import {writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function kernelComp21(){
 const widths=[6,8,12,16],library=["orL1","orL2","orR1","xorL1","xorR2","andL1","andR1","shL1","shR2","rotL1","rotL2","invert","evenMask"];
 const targets=[
  {name:"identity",p:[]},{name:"union-shift",p:["orL2"]},{name:"xor-shift",p:["xorR2"]},{name:"intersection-shift",p:["andL1"]},{name:"rotation",p:["rotL2"]},{name:"complement",p:["invert"]},
  {name:"union-intersection",p:["orL2","andR1"]},{name:"xor-union",p:["xorL1","orR1"]},{name:"rotation-intersection",p:["rotL2","andL1"]},{name:"complement-union",p:["invert","orL1"]},
  {name:"three-composition-a",p:["orL1","xorR2","andL1"]},{name:"three-composition-b",p:["rotL2","xorL1","orR1"]},
  {name:"increment",special:"increment"},{name:"conjunction-broadcast",special:"conjunction"},
  {name:"hidden-cubic",special:"cubic",claimed:2},{name:"hidden-quartic",special:"quartic",claimed:3}
 ];
 const pairs=[
  {name:"double-complement",l:[],r:["invert","invert"],expected:true},
  {name:"rotation-square",l:["rotL2"],r:["rotL1","rotL1"],expected:true},
  {name:"union-shift-commute",l:["orL1","orL2"],r:["orL2","orL1"],expected:true},
  {name:"rotation-commute",l:["rotL1","rotL2"],r:["rotL2","rotL1"],expected:true},
  {name:"complement-rotation",l:["invert","rotL1"],r:["rotL1","invert"],expected:true},
  {name:"even-mask-idempotent",l:["evenMask"],r:["evenMask","evenMask"],expected:true},
  {name:"union-vs-xor",l:["orL1"],r:["xorL1"],expected:false},
  {name:"intersection-direction",l:["andL1"],r:["andR1"],expected:false},
  {name:"intersection-square",l:["andL1"],r:["andL1","andL1"],expected:false}
 ];
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
 function domain(w){
  const N=2**w,M=N-1,pc=new Uint8Array(N);for(let i=1;i<N;i++)pc[i]=pc[i>>>1]+(i&1);
  const maskByWeight=Array.from({length:w+1},()=>[]);
  for(let x=0;x<N;x++)maskByWeight[pc[x]].push(x);
  const probes=d=>maskByWeight.slice(0,d+1).flat();
  const op=(name,x)=>{
   let y;
   switch(name){
    case "orL1":y=x|(x<<1);break;case "orL2":y=x|(x<<2);break;case "orR1":y=x|(x>>>1);break;
    case "xorL1":y=x^(x<<1);break;case "xorR2":y=x^(x>>>2);break;
    case "andL1":y=x&(x<<1);break;case "andR1":y=x&(x>>>1);break;
    case "shL1":y=x<<1;break;case "shR2":y=x>>>2;break;
    case "rotL1":y=(x<<1)|(x>>>(w-1));break;case "rotL2":y=(x<<2)|(x>>>(w-2));break;
    case "invert":y=x^M;break;case "evenMask":y=x&85;break;default:throw Error(name)
   }return y&M
  };
  const execute=(p,x)=>p.reduce((a,b)=>op(b,a),x);
  const toggle=(s,m)=>{if(s.has(m))s.delete(m);else s.add(m)};
  const xorSet=(a,b)=>{const c=new Set(a);for(const m of b)toggle(c,m);return c};
  const mulSet=(a,b)=>{const c=new Set();for(const x of a)for(const y of b)toggle(c,x|y);return c};
  const zero={terms:new Set(),deps:0,bound:0},one={terms:new Set([0]),deps:0,bound:0};
  const variable=i=>({terms:new Set([1<<i]),deps:1<<i,bound:1});
  function binary(a,b,kind){
   const deps=a.deps|b.deps;
   const terms=kind==="xor"?xorSet(a.terms,b.terms):kind==="and"?mulSet(a.terms,b.terms):xorSet(xorSet(a.terms,b.terms),mulSet(a.terms,b.terms));
   const bound=Math.min(pc[deps],kind==="xor"?Math.max(a.bound,b.bound):a.bound+b.bound);
   for(const m of terms)check((m&deps)===m&&pc[m]<=bound,"structural degree bound");
   return {terms,deps,bound}
  }
  function compile(p){
   let f=Array.from({length:w},(_,i)=>variable(i));
   for(const instr of p){
    const get=j=>j<0||j>=w?zero:f[j],next=[];
    for(let j=0;j<w;j++){
     let a;const x=get(j);
     switch(instr){
      case "orL1":a=binary(x,get(j-1),"or");break;case "orL2":a=binary(x,get(j-2),"or");break;case "orR1":a=binary(x,get(j+1),"or");break;
      case "xorL1":a=binary(x,get(j-1),"xor");break;case "xorR2":a=binary(x,get(j+2),"xor");break;
      case "andL1":a=binary(x,get(j-1),"and");break;case "andR1":a=binary(x,get(j+1),"and");break;
      case "shL1":a=get(j-1);break;case "shR2":a=get(j+2);break;
      case "rotL1":a=binary(get(j-1),get(j+w-1),"or");break;case "rotL2":a=binary(get(j-2),get(j+w-2),"or");break;
      case "invert":a=binary(one,x,"xor");break;case "evenMask":a=((85>>>j)&1)?x:zero;break;
     }next.push(a)
    }f=next
   }return f
  }
  function coefficients(f){const a=new Uint16Array(N);for(let j=0;j<w;j++)for(const m of f[j].terms)a[m]^=1<<j;return a}
  function mobius(a){for(let i=1;i<N;i*=2)for(let start=0;start<N;start+=2*i)for(let j=0;j<i;j++)a[start+i+j]^=a[start+j];return a}
  const same=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
  const degree=a=>{let d=0;for(let i=0;i<N;i++)if(a[i])d=Math.max(d,pc[i]);return d};
  function compare(pred,truth){
   let errors=0,first=null;for(let x=0;x<N;x++)if(pred[x]!==truth[x]){errors++;if(first===null)first={x,expected:truth[x],actual:pred[x],weight:pc[x]}}
   return {errors,first}
  }
  function globalProbe(d,truth,exact){
   const xs=probes(d),coef=new Uint16Array(N);
   for(const x of xs)coef[x]=truth[x];
   // Only values on the downward-closed probe set enter the retained coefficients.
   mobius(coef);for(let x=0;x<N;x++)if(pc[x]>d)coef[x]=0;
   check(coef.every((y,x)=>y===(pc[x]<=d?exact[x]:0)),"low-weight Mobius recovery");
   const prediction=mobius(coef.slice()),e=compare(prediction,truth);
   check(xs.every(x=>prediction[x]===truth[x]),"probe consistency");
   return {degree_cap:d,queries:xs.length,exact:e.errors===0,mismatches:e.errors,first_counterexample:e.first};
  }
  function localProbe(f,truth,exact){
   const supports=f.map(p=>{const a=[];let s=p.deps;while(true){if(pc[s]<=p.bound)a.push(s);if(!s)break;s=(s-1)&p.deps}return a.sort((x,y)=>x-y)});
   const xs=new Set(supports.flat()),observed=new Map(Array.from(xs,x=>[x,truth[x]])),co=new Uint16Array(N);
   for(let j=0;j<w;j++){
    const local=new Map();
    for(const x of supports[j]){
     let y=(observed.get(x)>>>j)&1;
     if(x){let s=(x-1)&x;while(true){check(local.has(s),"non-downward-closed local probes");y^=local.get(s);if(!s)break;s=(s-1)&x}}
     local.set(x,y);if(y)co[x]|=1<<j;
    }
   }
   check(same(co,exact),"local source-bound reconstruction");
   return {queries:xs.size,per_bit_probe_counts:supports.map(a=>a.length),max_dependency_bits:Math.max(...f.map(p=>pc[p.deps])),degree_bounds:f.map(p=>p.bound),dependency_masks:f.map(p=>p.deps),exact:true}
  }
  function truthFor(t){
   return Uint16Array.from({length:N},(_,x)=>{
    if(t.p)return execute(t.p,x);
    if(t.special==="increment")return(x+1)&M;
    if(t.special==="conjunction")return(x&3)===3?M:0;
    if(t.special==="cubic")return op("orL2",x)^+((x&7)===7);
    if(t.special==="quartic")return op("xorR2",x)^+((x&15)===15);
    throw Error(t.name)
   })
  }
  const cases=targets.map(t=>{
   const truth=truthFor(t),exact=mobius(truth.slice()),d=degree(exact),compiled=t.p?compile(t.p):null;
   const structural=compiled?Math.max(...compiled.map(p=>p.bound)):null;
   if(compiled)check(same(coefficients(compiled),exact)&&structural>=d,"symbolic vs independent truth table ANF");
   const caps=Array.from(new Set([0,1,2,3,4,d,...(structural===null?[]:[structural]),...(t.claimed===undefined?[]:[t.claimed])].filter(x=>x<=w))).sort((a,b)=>a-b);
   const rec=caps.map(cap=>globalProbe(cap,truth,exact));
   check(rec.find(x=>x.degree_cap===d).exact,"degree theorem discrepancy");
   for(const a of rec)check(a.exact===(a.degree_cap>=d),"incorrect degree predicate");
   const terms=sum(Array.from(exact,v=>pc[v])),local=compiled?localProbe(compiled,truth,exact):null;
   const trap=t.claimed===undefined?null:rec.find(x=>x.degree_cap===t.claimed);
   if(trap)check(!trap.exact&&trap.first_counterexample.weight>t.claimed,"trap must alias probes");
   return {name:t.name,program:t.p??null,special:t.special??null,actual_degree:d,structural_degree_bound:structural,nonzero_vector_coefficients:exact.filter(x=>x!==0).length,scalar_terms:terms,oracle_degree_queries:rec.find(x=>x.degree_cap===d).queries,structural_degree_queries:structural===null?null:rec.find(x=>x.degree_cap===structural).queries,local,misdeclared_degree:t.claimed??null,probe_results:rec}
  });
  const equivalences=pairs.map(p=>{
   const a=compile(p.l),b=compile(p.r),ca=coefficients(a),cb=coefficients(b),maxD=Math.max(degree(ca),degree(cb)),upper=Math.max(...a.map(x=>x.bound),...b.map(x=>x.bound));
   const norm=same(ca,cb),truthA=Uint16Array.from({length:N},(_,x)=>execute(p.l,x)),truthB=Uint16Array.from({length:N},(_,x)=>execute(p.r,x));
   const e=compare(truthA,truthB),basisEqual=probes(1).every(x=>truthA[x]===truthB[x]),boundedEqual=probes(upper).every(x=>truthA[x]===truthB[x]);
   check(norm===p.expected&&norm===(e.errors===0)&&norm===boundedEqual,"equivalence check");
   return {name:p.name,left:p.l,right:p.r,equivalent:norm,actual_max_degree:maxD,structural_degree_bound:upper,structural_probe_count:probes(upper).length,basis_equal:basisEqual,mismatches:e.errors,first_counterexample:e.first}
  });
  return {width:w,truth_table_queries:N,binomial_probe_counts:Array.from({length:w+1},(_,d)=>probes(d).length),cases,equivalences};
 }
 return {schema:"kernel-comp-21/v1",scope:"offline Boolean polynomial operator synthesis and conditional degree probes",widths,library,domains:widths.map(domain)}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=kernelComp21();if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({width:d.width,cases:d.cases.map(c=>({name:c.name,degree:c.actual_degree,bound:c.structural_degree_bound,global:c.structural_degree_queries,local:c.local?.queries})),equivalences:d.equivalences})),null,2));}
