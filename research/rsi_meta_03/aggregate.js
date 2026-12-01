function aggregate(groups){
 const ck=(x,m)=>{if(!x)throw Error(m);};
 const expected=["LSAD-B1-K4L8-01","LSAD-B1-K4L8-02","LSAD-C-K4L8"];
 ck(groups.length===3&&groups.map(g=>g.proposal).sort().join(",")===expected.sort().join(","),"proposal roster");
 ck(groups.every(g=>g.checks==="passed"&&g.mutation_rejected&&g.model_cells===3&&g.unique_examples===768&&g.prediction_rows===6912&&g.case_identity===groups[0].case_identity&&g.commit===groups[0].commit&&g.manifest.blob===groups[0].manifest.blob),"group consistency");
 const rows=groups.flatMap(g=>g.per_cell),keys=["n","both_wrong","lost","gained","both_correct","prediction_changed"];
 ck(new Set(rows.map(r=>r.cell_id)).size===9,"cell roster");
 function combine(rs){
  const s=Object.fromEntries(keys.map(k=>[k,0]));for(const r of rs){ck(r.n===r.both_wrong+r.lost+r.gained+r.both_correct,"partition");for(const k of keys){ck(Number.isInteger(r[k])&&r[k]>=0,"count");s[k]+=r[k];}}
  const a=s.both_correct+s.lost,b=s.both_correct+s.gained;
  return {...s,base_correct:a,new_correct:b,base_accuracy:a/s.n,new_accuracy:b/s.n,delta:(b-a)/s.n,retention:a?s.both_correct/a:null};
 }
 const summarize=rs=>Object.fromEntries(["8_to_12","8_to_16"].map(k=>[k,{all:combine(rs.map(r=>r.comparisons[k].all)),families:Object.fromEntries(["modular_recurrence","pointer_chase","rewrite_normalization"].map(f=>[f,combine(rs.map(r=>r.comparisons[k].families[f]))]))}]));
 const summary=summarize(rows);
 ck(summary["8_to_12"].all.base_correct===summary["8_to_16"].all.base_correct,"base mismatch");
 return {schema:"rsi-meta-03.aggregate.v1",source_commit:groups[0].commit,manifest:groups[0].manifest,model_cells:9,seed_blocks:[401,409,419],unique_examples:768,prediction_rows:20736,paired_model_case_units:6912,case_identity_checksum:groups[0].case_identity,overall:summary,by_proposal:Object.fromEntries(groups.map(g=>[g.proposal,summarize(g.per_cell)])),by_seed:Object.fromEntries([401,409,419].map(s=>[s,summarize(rows.filter(r=>r.seed===s))])),checks:"passed"};
}
const fs=require("node:fs"),path=require("node:path");
const names=["LSAD-B1-K4L8-01","LSAD-B1-K4L8-02","LSAD-C-K4L8"];
console.log(JSON.stringify(aggregate(names.map(n=>JSON.parse(fs.readFileSync(path.join(__dirname,n+".json"),"utf8")))),null,2));
