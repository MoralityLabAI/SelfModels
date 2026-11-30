// KC22-S: periodic variable coloring; exact rank-isolation certificates.
import {readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
export function color22(original){
 const check=(b,m)=>{if(!b)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0);
 const rng=s=>{let x=s>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296}};
 const pc=x=>{let n=0;for(;x;x&=x-1)n++;return n};
 const zero={deps:0,degree:0},v=i=>({deps:1<<i,degree:1}),bin=(a,b,kind)=>{const deps=a.deps|b.deps;return {deps,degree:Math.min(pc(deps),kind==="xor"?Math.max(a.degree,b.degree):a.degree+b.degree)}};
 function meta(w,p){let f=Array.from({length:w},(_,j)=>v(j));for(const op of p){const get=j=>j<0||j>=w?zero:f[j];f=Array.from({length:w},(_,j)=>{const a=get(j);switch(op){case "orL1":return bin(a,get(j-1),"or");case "orL2":return bin(a,get(j-2),"or");case "orR1":return bin(a,get(j+1),"or");case "xorL1":return bin(a,get(j-1),"xor");case "xorR2":return bin(a,get(j+2),"xor");case "andL1":return bin(a,get(j-1),"and");case "andR1":return bin(a,get(j+1),"and");case "rotL1":return get((j-1+w)%w);case "rotL2":return get((j-2+w)%w);case "invert":return a;default:throw Error(op)}})}return f}
 function dict(m){const d=[];for(let s=m.deps;;s=(s-1)&m.deps){if(pc(s)<=m.degree)d.push(s);if(!s)break}return d.sort((a,b)=>a-b)}
 function row(d,x){let v=0n;for(let k=0;k<d.length;k++)if((d[k]&x)===d[k])v|=1n<<BigInt(k);return v}
 function witnesses(d,probes){
  const b=Array(d.length).fill(null);
  for(let i=0;i<probes.length;i++){let r=row(d,probes[i]),c=1n<<BigInt(i);for(let k=d.length-1;k>=0;k--)if((r>>BigInt(k))&1n){if(b[k]){r^=b[k].r;c^=b[k].c}else{b[k]={r,c};break}}}
  if(b.some(x=>x===null))return null;
  return d.map((m,k)=>{let r=1n<<BigInt(k),c=0n;for(let j=d.length-1;j>=0;j--)if((r>>BigInt(j))&1n){r^=b[j].r;c^=b[j].c}check(!r,"pivot");const rs=probes.filter((_,j)=>(c>>BigInt(j))&1n);check(rs.reduce((a,x)=>a^row(d,x),0n)===(1n<<BigInt(k)),"witness");return [m,rs]});
 }
 function evalp(w,p,x){const M=2**w-1;for(const op of p){switch(op){case "orL1":x=x|(x<<1);break;case "orL2":x=x|(x<<2);break;case "orR1":x=x|(x>>>1);break;case "xorL1":x=x^(x<<1);break;case "xorR2":x=x^(x>>>2);break;case "andL1":x=x&(x<<1);break;case "andR1":x=x&(x>>>1);break;case "rotL1":x=(x<<1)|(x>>>(w-1));break;case "rotL2":x=(x<<2)|(x>>>(w-2));break;case "invert":x=x^M;break;default:throw Error(op)}x&=M}return x}
 function design(w,c,i){
  const left=meta(w,c.l),right=meta(w,c.r),ds=left.map((a,j)=>Array.from(new Set([...dict(a),...dict(right[j])])).sort((a,b)=>a-b)),deps=left.map((a,j)=>a.deps|right[j].deps),lb=Math.max(...ds.map(d=>d.length));
  check(lb===c.dimension_lower_bound&&new Set(ds.flat()).size===c.local_probes,"metadata mismatch");
  const valid=probes=>ds.every(d=>witnesses(d,probes)!==null);
  let k=1;
  for(;k<=w;k++){if(deps.every(m=>{let seen=0;for(let j=0;j<w;j++)if((m>>>j)&1){const b=1<<(j%k);if(seen&b)return false;seen|=b}return true}))break}
  const cm=Array.from({length:k},(_,z)=>Array.from({length:w},(_,j)=>j).filter(j=>j%k===z).reduce((a,j)=>a|(1<<j),0));
  const colorRows=[];
  // This task family has at most five colors; cap the general construction.
  check(k<=8,"color width");
  for(let s=0;s<2**k;s++)if(pc(s)<=c.degree_bound)colorRows.push(cm.reduce((x,m,j)=>x|(((s>>>j)&1)?m:0),0));
  check(valid(colorRows),"color family insufficient");
  let best=colorRows.slice(),attempts=0;
  const random=rng(71107+w*1009+i*101);
  for(let a=0;a<16&&best.length>lb;a++){
   const order=colorRows.slice();for(let j=order.length-1;j>0;j--){const h=Math.floor(random()*(j+1));[order[j],order[h]]=[order[h],order[j]]}
   let p=colorRows.slice();for(const x of order){if(p.length===lb)break;const q=p.filter(y=>x!==y);attempts++;if(valid(q))p=q}
   if(p.length<best.length)best=p
  }
  const p=best.slice().sort((a,b)=>a-b),specs=ds.map((d,j)=>({dict:d,witnesses:witnesses(d,p),leftDeps:left[j].deps,leftDegree:left[j].degree,rightDeps:right[j].deps,rightDegree:right[j].degree}));
  check(specs.every(s=>s.witnesses!==null),"rank lost");
  const colored_counterexample=p.find(x=>evalp(w,c.l,x)!==evalp(w,c.r,x))??null;
  check((colored_counterexample===null)===c.equal,"colored probe decision");
  return {...c,colors:k,color_masks:cm,unpruned_color_probes:colorRows.length,color_probe_count:p.length,optimal_by_dimension:p.length===lb,greedy_rank_probes:c.rank_probes,probes:p,specs,prune_attempts:attempts,colored_counterexample}
 }
 return {schema:"kernel-comp-22-colored/v1",scope:"periodic coloring and rank witnesses on frozen KC22 families",domains:original.domains.map(d=>({width:d.width,universe:d.universe,cases:d.cases.map((c,i)=>design(d.width,c,i))}))}
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const original=JSON.parse(readFileSync(new URL("./summary_22.json",import.meta.url),"utf8"));const full=color22(original);const r=process.argv.includes("--full")?full:({...full,domains:full.domains.map(d=>({...d,cases:d.cases.map(({specs,...c})=>c)}))});if(process.argv[2])writeFileSync(process.argv[2],JSON.stringify(r,null,2)+"\n");console.log(JSON.stringify(r.domains.map(d=>({width:d.width,cases:d.cases.map(c=>({name:c.name,colors:c.colors,greedy:c.greedy_rank_probes,colored:c.color_probe_count,lower:c.dimension_lower_bound}))})),null,2));}
