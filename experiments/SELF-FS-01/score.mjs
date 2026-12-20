import {readFileSync} from "node:fs";
function scoreFunctionalSelf(inputs,gold,predictions) {
  function index(rows,kind){
    const m=new Map();
    for(const row of rows){
      if(typeof row.id!=="string"||m.has(row.id))throw Error("invalid or duplicate "+kind+" id");
      m.set(row.id,row);
    }
    return m;
  }
  const X=index(inputs,"input"),Y=index(gold,"gold"),P=index(predictions,"prediction");
  if(Y.size!==X.size||P.size!==X.size)throw Error("incomplete coverage");
  const task={},root={};let total=0;
  const sum=(obj,key,v)=>{const s=obj[key]??(obj[key]={correct:0,n:0});s.correct+=v;s.n++};
  for(const [id,x] of X){
    if(!Y.has(id)||!P.has(id)||("action" in x))throw Error("invalid test/gold alignment");
    const y=Y.get(id).action,p=P.get(id).action;
    if(![0,1].includes(y)||![0,1].includes(p))throw Error("non-binary action");
    const correct=Number(y===p);total+=correct;
    sum(task,x.input.query.task,correct);sum(root,x.root,correct);
  }
  const per_task=Object.fromEntries(Object.entries(task).map(([k,v])=>[k,{...v,accuracy:v.correct/v.n}]));
  // Bit 2 is the belief field; it was excluded from the split parity.
  let eligible=0,signed_correct=0,off_target=0,unchanged=0;
  for(const [id,x] of X){
    if((x.root&4)!==0)continue;
    const j=id.split("-").at(-1),other="FS01-"+(x.root^4)+"-"+j;
    if(!X.has(other))throw Error("belief intervention pair missing");
    const dy=Y.get(other).action-Y.get(id).action,dp=P.get(other).action-P.get(id).action;
    if(dy!==0){eligible++;signed_correct+=Number(dy===dp)}
    else {unchanged++;off_target+=Number(dp!==0)}
  }
  return {n:X.size,accuracy:total/X.size,root_macro_accuracy:Object.values(root).reduce((n,v)=>n+v.correct/v.n,0)/Object.keys(root).length,per_task,belief_intervention:{eligible,signed_agreement:signed_correct/eligible,unchanged,off_target_flip_rate:off_target/unchanged}};
}
const read=p=>readFileSync(p,"utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
if(process.argv.length!==5)throw Error("usage: node score.mjs test.jsonl gold.jsonl predictions.jsonl");
console.log(JSON.stringify(scoreFunctionalSelf(...process.argv.slice(2).map(read)),null,2));
