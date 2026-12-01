// Archived policy interpreter; external verifier and checkpoint identity required.
import {readFileSync} from 'node:fs';
export function controller(bundle,{seed,checkpoint,schedule,queryIndices}){
 const {contract,policies}=bundle;
 if(contract.budget_units!==19||contract.success_units!==25||contract.fallback_units!==17||contract.visit_price_units!==1)throw Error("fixture contract mismatch");
 const p=policies.find(p=>p.seed===seed);
 if(!p||p.core_checkpoint!==checkpoint)throw Error("checkpoint mismatch");
 const expected=contract.schedule_query_indices[schedule];
 if(!Array.isArray(expected)||JSON.stringify(expected)!==JSON.stringify(queryIndices))throw Error("schedule mismatch");
 const nodes=p.policy.nodes.map(n=>n.slice()),root=p.policy.roots[schedule];
 if(JSON.stringify(nodes[0])!=="[-1,0,0]"||!Number.isInteger(root)||root<=0||root>=nodes.length)throw Error("bad terminal/root");
 for(let i=1;i<nodes.length;i++){
   const n=nodes[i],a=n[0],l=n[1],r=n[2];
   if(n.length!==3||![a,l,r].every(Number.isInteger)||a<0||a>3||l<0||r<0||l>=i||r>=i||(a===3&&l!==r))throw Error("invalid automaton");
 }
 let state=root,t=0,debt=0,peak=0,pending=null;
 function propose(){
   if(pending)throw Error("feedback outstanding");
   if(t===expected.length){if(state!==0)throw Error("bad terminal");return null}
   if(state===0)throw Error("early terminal");
   const k=expected[t],a=nodes[state][0];
   if(!Number.isInteger(k)||k<0||k>2||(k===0&&a!==0)||(k!==0&&a!==3&&debt+17+a>19))throw Error("inadmissible action");
   pending={index:t,query:k,action:a,visits:a===3?1:a+1};
   return {...pending};
 }
 function observe({index,action,outcome}){
   if(!pending||index!==pending.index||action!==pending.action)throw Error("feedback mismatch");
   if((action===3&&outcome!==null)||(action!==3&&outcome!==0&&outcome!==1))throw Error("invalid outcome");
   const k=pending.query;
   const next=nodes[state][outcome===1?2:1],d=debt+(k===0||action===3?0:17+action-25*outcome);
   if(d>19||(t+1===expected.length)!==(next===0))throw Error("transition guard");
   state=next;debt=d;peak=Math.max(peak,debt);t++;pending=null;
   return snapshot();
 }
 function snapshot(){return {index:t,state,debt_units:debt,peak_debt_units:peak,pending:pending?{...pending}:null,done:t===expected.length}}
 return {propose,observe,snapshot};
}
function test(bundle){
 const results=[];let negatives=0;
 function rejects(f){let bad=false;try{f()}catch(e){bad=true}if(!bad)throw Error("negative fixture accepted");negatives++}
 for(const p of bundle.policies){
   for(const [name,ks] of Object.entries(bundle.contract.schedule_query_indices)){
     const args={seed:p.seed,checkpoint:p.core_checkpoint,schedule:name,queryIndices:ks};
     let leaves=0,transitions=0,maxDebt=0;
     // Replay prefixes with the same public schedule and only authorized
     // observations. No probability model participates in this audit.
     function replay(prefix){
       const c=controller(bundle,args);
       for(const o of prefix){const a=c.propose();c.observe({index:a.index,action:a.action,outcome:o})}
       return c;
     }
     function walk(prefix){
       const c=replay(prefix),s=c.snapshot();
       maxDebt=Math.max(maxDebt,s.peak_debt_units);
       const a=c.propose();
       if(a===null){if(!s.done||s.state!==0)throw Error("terminal");leaves++;return}
       for(const o of a.action===3?[null]:[0,1]){transitions++;walk([...prefix,o])}
     }
     walk([]);
     if(maxDebt>19)throw Error("debt");
     results.push({seed:p.seed,schedule:name,terminal_paths:leaves,checked_tree_edges:transitions,max_debt_units:maxDebt});
     rejects(()=>controller(bundle,{...args,checkpoint:"stale"}));
     rejects(()=>controller(bundle,{...args,queryIndices:ks.slice(1)}));
     const c=controller(bundle,args),a=c.propose(),before=JSON.stringify(c.snapshot());
     rejects(()=>c.propose());
     rejects(()=>c.observe({index:a.index+1,action:a.action,outcome:a.action===3?null:0}));
     rejects(()=>c.observe({index:a.index,action:a.action,outcome:2}));
     if(JSON.stringify(c.snapshot())!==before)throw Error("failed ack mutated state");
   }
 }
 const bad=JSON.parse(JSON.stringify(bundle));
 const p=bad.policies[0],root=p.policy.roots.two6;
 p.policy.nodes[root][1]=root;
 rejects(()=>controller(bad,{seed:p.seed,checkpoint:p.core_checkpoint,schedule:"two6",queryIndices:bad.contract.schedule_query_indices.two6}));
 return {campaign:"CSM-19B-archived-interpreter-audit",scope:"All verifier-outcome paths of archived policies; deterministic simulator contract, no native core execution. Checkpoint identity and correctness of verifier feedback must be provided by an external trusted boundary.",results,checked_tree_edges:results.reduce((s,r)=>s+r.checked_tree_edges,0),terminal_paths:results.reduce((s,r)=>s+r.terminal_paths,0),negative_checks:negatives,checks:{all_paths_terminate:true,budget_respected:true,invalid_receipt_does_not_advance:true,stale_checkpoint_rejected:true}};
}
if(process.argv.includes('--audit'))console.log(JSON.stringify(test(JSON.parse(readFileSync(new URL('./csm19b_archived_policy_bundle.json',import.meta.url),'utf8'))),null,2));
