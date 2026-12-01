// Reproduce META-04 from a checkout pinned to the documented commit.
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const {provenance,audit,readGold,verifyPredictionFile}=require("./audit.js");
const assert=(x,m)=>{if(!x)throw Error(m);};
const names=["LSAD-B1-K4L8-01","LSAD-B1-K4L8-02","LSAD-C-K4L8"];
const root=process.argv[2];if(!root)throw Error("usage: node replay.js /path/to/LoopedTransformers");
function read(p,h,blob){const b=fs.readFileSync(path.join(root,p));assert(crypto.createHash("sha256").update(b).digest("hex")===h,"SHA256 mismatch "+p);assert(crypto.createHash("sha1").update(Buffer.from("blob "+b.length+"\0")).update(b).digest("hex")===blob,"Git blob mismatch "+p);return b.toString("utf8");}
const raw=read(provenance.path,provenance.sha256,provenance.blob);
const receipt=JSON.parse(fs.readFileSync(path.join(__dirname,"gold_receipt.json"),"utf8"));
assert(JSON.stringify(audit(raw))===JSON.stringify(receipt),"gold receipt mismatch");
const gold=readGold(raw).gold,by_depth={8:{rows:0,correct:0},12:{rows:0,correct:0},16:{rows:0,correct:0}};
let rows=0,correct=0;const seen=new Set();
for(const name of names){const group=JSON.parse(fs.readFileSync(path.join(__dirname,name+".json"),"utf8"));assert(group.files.length===9,"group roster");
for(const f of group.files){assert(!seen.has(f.path),"duplicate file");seen.add(f.path);const q=verifyPredictionFile(read(f.path,f.sha256,f.blob),gold);for(const k of ["rows","correct","incorrect","sha256"])assert(q[k]===f[k],"receipt mismatch "+k);rows+=q.rows;correct+=q.correct;by_depth[f.depth].rows+=q.rows;by_depth[f.depth].correct+=q.correct;}}
const summary=JSON.parse(fs.readFileSync(path.join(__dirname,"summary.json"),"utf8"));
assert(rows===summary.prediction_rows&&correct===summary.prediction_correct&&seen.size===summary.prediction_files&&JSON.stringify(by_depth)===JSON.stringify(summary.by_depth),"aggregate mismatch");
console.log(JSON.stringify({gold:receipt.verified_labels,files:seen.size,rows,correct,by_depth,checks:"passed"},null,2));
