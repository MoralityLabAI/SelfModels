// Exhaustively check the abstract integer regret envelope.
function checkEnvelope(){
 const B=[19,38,57],T=6,BASE=17,SCALE=25;
 const results=B.map(b=>{
  let histories=0,violations=0,maxDebt=0,terminals=0;
  let states=new Set([0]);const perStep=[];
  for(let t=0;t<T;t++){
    const next=new Set();let edges=0;
    for(const d of states){
      // Fallback is always admissible and preserves debt.
      next.add(d);edges++;
      for(let a=0;a<3;a++)if(d+BASE+a<=b){
        for(const reward of [0,SCALE]){
          const dd=d+BASE+a-reward;edges++;next.add(dd);
          if(dd>b)violations++;
          maxDebt=Math.max(maxDebt,dd);
        }
      }
    }
    histories+=edges;states=next;
    perStep.push({step:t+1,reachable_debts:states.size,transitions:edges,max_debt:Math.max(...states)});
  }
  terminals=states.size;
  return {budget_units:b,budget_utility:b/SCALE,checked_distinct_state_transitions:histories,terminal_debt_states:terminals,max_debt:maxDebt,violations,perStep};
 });
 if(results.some(v=>v.violations||v.max_debt!==v.budget_units))throw Error("envelope audit failed");
 return {campaign:"CSM-18-envelope-audit",scope:"Exhaustive six-hard-task reachable integer debt-state transitions, all legal specialist depths and both possible verifier outcomes; independent of fitted likelihood and native core. Complements induction proof; not a service safety guarantee.",results,checks:{all_budgets_respected:true,bounds_tight_on_abstract_hard_task_sequences:true}};
}
console.log(JSON.stringify(checkEnvelope(),null,2));
