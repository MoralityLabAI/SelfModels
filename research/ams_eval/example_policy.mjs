// A legal stateless control. Replace with an approved local model adapter.
export function policy(o){
 const xs=o.legal_actions;
 const verify=xs.find(a=>/^v[0-7]$/.test(a));
 if(verify)return verify;
 const probes=xs.filter(a=>/^p[0-2]$/.test(a));
 probes.sort((a,b)=>o.state.cursors[Number(a[1])]-o.state.cursors[Number(b[1])]);
 return probes[0]||'stop';
}
