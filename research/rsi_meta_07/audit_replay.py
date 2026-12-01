"""Read-only verification of original hosted Lean replay archives."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

EXPECTED = {
    'lean_ram02': {'artifact_id':15456680279,'archive_sha256':'91a31328f4c6c0e59e52f4800b3fdfdb8800ed715856828b38616fad31edbeb1','bytes':6023,'sources':12,'instances':65,'roster_sha256':'708473051888d69b51ddf881dc5d6b37e418fbc70a80c97617ab86e90530deef'},
    'lean_ram03': {'artifact_id':15456385943,'archive_sha256':'0aa6201ceb54153e73d8f9bac1183d207467133610ba473e47211e8bd37e0bd9','bytes':34732,'sources':66,'instances':157,'roster_sha256':'49829a85f30c5782ef118d0b206719ad30b21f28a846ef9a4a450af4f51d9937'},
}
ALLOWED = {'propext','Quot.sound','Classical.choice'}
def sha(b): return hashlib.sha256(b).hexdigest()
def check(ok, message):
    if not ok: raise ValueError(message)
def inspect(path, group):
    e=EXPECTED[group]; data=path.read_bytes()
    check(len(data)==e['bytes'] and sha(data)==e['archive_sha256'],'archive digest')
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,'zip CRC')
        check(len(z.namelist())==e['sources']+1 and len(set(z.namelist()))==len(z.namelist()),'zip members')
        j=json.loads(z.read('receipt.json')); rows=j['results']; seen=set(); names=set(); ax=collections.Counter(); warnings=0
        check(j['group']==group and j['mathcan_commit']=='c84e2025334e9a967c1297425a490f98d5b3d189' and j['looped_commit']=='68eb6f1c2cca99809e83142f6802c429decb6d3a','source identities')
        check(j['lean_version']=='Lean (version 4.35.0, x86_64-unknown-linux-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release)','toolchain')
        check(j['source_count']==j['compiled_and_axiom_matched']==len(rows)==e['sources'] and j['failed']==0,'summary')
        check(sum(r['instances'] for r in rows)==j['indexed_instances_covered']==e['instances'],'instance counts')
        check(sha(json.dumps(sorted([[r['sha256'],r['target'],sorted(r['axioms']),r['instances']] for r in rows]),ensure_ascii=True,separators=(',',':')).encode())==e['roster_sha256'],'original index projection')
        for r in rows:
            h=r['sha256']; check(re.fullmatch('[0-9a-f]{64}',h) and h not in seen,'source id'); seen.add(h)
            check(r['passed'] is True and r['returncode']==0 and r['reason']=='passed' and math.isfinite(r['seconds']) and r['seconds']>=0,'compiler verdict')
            check(r['marker']==group.replace('lean_','').upper(),'marker identity')
            raw=z.read('logs/'+h+'.log'); check(sha(raw)==r['log_sha256'],'log digest')
            log=raw.decode('utf8'); begin=r['marker']+'_AXIOMS_BEGIN'; end=r['marker']+'_AXIOMS_END'
            check(log.count(begin)==log.count(end)==1 and log.index(begin)<log.index(end),'marker framing')
            part=log.split(begin)[1].split(end)[0].strip()
            m=re.fullmatch(r"'([^']+)'\s+(does not depend on any axioms|depends on axioms:\s*\[[^\]]*\])",part,re.S)
            check(m is not None,'axiom record'); name, record=m.groups()
            axioms=[] if record=='does not depend on any axioms' else sorted(v.strip() for v in record.split('[',1)[1].split(']',1)[0].split(',') if v.strip())
            check(name.rsplit('.',1)[-1]==r['target'] and axioms==sorted(r['axioms'])==sorted(r['observed_axioms']) and set(axioms)<=ALLOWED,'axiom evidence')
            check(not re.search(r'\bsorryAx\b|declaration uses [\'\"]?sorry|\berror:',log),'compiler error/admission')
            names.add(name); ax[', '.join(axioms) or '(none)']+=1; warnings+=int('warning:' in log)
        check(set(z.namelist())=={'receipt.json'}|{'logs/'+h+'.log' for h in seen},'archive coverage')
    return {'group':group,'artifact_id':e['artifact_id'],'archive_sha256':e['archive_sha256'],'roster_sha256':e['roster_sha256'],'sources':len(seen),'instances':e['instances'],'log_hashes_verified':len(seen),'axiom_records_verified':len(seen),'qualified_theorems':sorted(names),'axiom_set_counts':dict(sorted(ax.items())),'logs_with_warnings':warnings,'checks':'passed'}

def main():
    p=argparse.ArgumentParser();p.add_argument('ram02',type=Path);p.add_argument('ram03',type=Path);a=p.parse_args()
    groups=[inspect(a.ram02,'lean_ram02'),inspect(a.ram03,'lean_ram03')]
    print(json.dumps({'schema':'rsi-meta-07.artifact-audit.v1','run_id':46583503667,'groups':groups,'archives_verified':2,'sources':sum(g['sources'] for g in groups),'instances':sum(g['instances'] for g in groups),'unique_qualified_theorems':len(set(n for g in groups for n in g['qualified_theorems'])),'checks':'passed'},indent=2))
if __name__=='__main__': main()
