// Scientific JSON comparison: exact structure and discrete values, narrow floating tolerance.
import {readFileSync} from "node:fs";
const [actual,expected]=process.argv.slice(2);
if(!actual||!expected)throw Error("usage: compare_json.mjs ACTUAL EXPECTED");
let compared=0,rounded=0,maxDiff=0;
function cmp(a,b,path){
 if(a===b){compared++;return}
 if(typeof a==="number"&&typeof b==="number"&&Number.isFinite(a)&&Number.isFinite(b)){
  const d=Math.abs(a-b);
  if(!(Number.isInteger(a)&&Number.isInteger(b))&&d<=1e-12+1e-12*Math.max(Math.abs(a),Math.abs(b))){compared++;rounded++;maxDiff=Math.max(maxDiff,d);return}
 }
 if(Array.isArray(a)&&Array.isArray(b)&&a.length===b.length){for(let i=0;i<a.length;i++)cmp(a[i],b[i],path+"["+i+"]");return}
 if(a&&b&&typeof a==="object"&&typeof b==="object"&&!Array.isArray(a)&&!Array.isArray(b)){
  const ak=Object.keys(a).sort(),bk=Object.keys(b).sort();
  if(JSON.stringify(ak)===JSON.stringify(bk)){for(const k of ak)cmp(a[k],b[k],path+"."+k);return}
 }
 throw Error("mismatch at "+path+": "+JSON.stringify(a).slice(0,300)+" != "+JSON.stringify(b).slice(0,300));
}
cmp(JSON.parse(readFileSync(actual,"utf8")),JSON.parse(readFileSync(expected,"utf8")),"$");
console.log(JSON.stringify({compared,rounded,max_absolute_difference:maxDiff}));
