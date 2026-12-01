"""End-to-end synthetic fixtures for the local evidence verifier."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ENVS = ('alphabet_sort', 'arc_challenge', 'arc_easy', 'gsm8k',
        'intellect_3_logic', 'intellect_3_math', 'mbpp', 'wiki_search')

def sha(b):
    return hashlib.sha256(b).hexdigest()

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()

def write(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)

def fixture(root):
    looped = root / 'looped'
    routing = root / 'routing'
    lock = {'schema': 'synthetic-fixture-only', 'commit': 'synthetic', 'routing': [], 'checkpoints': []}
    archive = []
    source_files = {}
    for i, env in enumerate(ENVS):
        prompts = [f'synthetic-{env}-{j}-λ' + ('x' * 80 if j % 2 else '') for j in range(5 if i == 0 else 80)]
        rows = b'\n'.join(canonical({'state_prompt': p}) for p in prompts) + b'\n'
        file = env + '.jsonl'
        write(routing / file, rows)
        original = 'fixture-original/' + file
        source_files[original] = sha(rows)
        lock['routing'].append(dict(env=env, index=i, file=file, original_path=original, sha256=sha(rows)))
        pairs = sorted((sha(p.encode()), p) for p in prompts)
        for h, p in pairs[int(len(pairs)*.6):int(len(pairs)*.8)]:
            sem = dict(env_id=env, prompt_sha256=h)
            fp = sha(canonical(dict(family='routing', semantic=sem)))
            b = p.encode(); payload = b if len(b) <= 61 else b[:30] + b[-31:]
            tokens = [1, 12] + [v+32 for v in payload] + [0]*(61-len(payload)) + [2]
            archive.append(dict(family='routing', split='calibration', example_id='routing-calibration-'+fp[:16],
                                fingerprint=fp, target_token=960+i, difficulty=len(b), tokens=tokens,
                                metadata=dict(env_id=env, source=original, source_sha256=h, source_text=p, semantic_hash=sha(canonical(sem)))))
    assert len(archive) == 113
    def pin(name, b):
        write(looped / name, b)
        return dict(path=name, blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(), sha256=sha(b))
    lock['calibration'] = pin('calibration.jsonl', b'\n'.join(map(canonical,archive))+b'\n')
    lock['manifest'] = pin('manifest.json', canonical(dict(source_files=source_files, counts={'routing':{'calibration':113}}, files={'calibration':{'sha256':lock['calibration']['sha256']}})))
    lock['checkpoint_manifests'] = []
    for campaign in ('ram02','ram03'):
        manifest = {}
        for arch in ('loop32','loop64','flat64'):
            for seed in (17,29,43):
                ident = f'{arch}_s{seed}'; manifest[ident] = {}
                for kind in ('best','last'):
                    file = f'{ident}/{kind}.pt'; original = f'fixture-original/{campaign}/{file}'
                    data = f'synthetic bytes only: {campaign}/{file}'.encode()+bytes([0,255])
                    write(root / campaign / file, data)
                    size = len(data) if campaign == 'ram02' else None
                    lock['checkpoints'].append(dict(campaign=campaign,id=ident,kind=kind,file=file,original_path=original,sha256=sha(data),bytes=size))
                    if campaign == 'ram02':
                        manifest[ident][kind+'.pt'] = dict(path=original,sha256=sha(data),bytes=size)
                    else:
                        manifest[ident].update({kind:original,kind+'_sha256':sha(data)})
        lock['checkpoint_manifests'].append(pin(campaign+'.json',canonical(manifest)))
    write(root / 'input_lock.json', canonical(lock))
    return lock

def main():
    with tempfile.TemporaryDirectory(prefix='meta08-e2e-') as temp:
        root = Path(temp)
        shutil.copyfile(Path(__file__).with_name('verify_local.js'),root/'verify_local.js')
        lock = fixture(root)
        args = ['node', str(root/'verify_local.js'), '--looped',str(root/'looped')]
        all_args = args + ['--routing-root',str(root/'routing'),'--ram02-root',str(root/'ram02'),'--ram03-root',str(root/'ram03')]
        cases = []
        def run(name, cmd, status, verdict=None, counts=None):
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            assert p.returncode == status, (name,p.returncode,p.stderr)
            if verdict:
                j = json.loads(p.stdout)
                assert j['verdict'] == verdict
                assert [j[k] for k in ('routing_sources_verified','routing_rows_verified','checkpoint_files_verified')] == counts
                assert str(root) not in p.stdout and 'synthetic-alphabet_sort-' not in p.stdout and 'fixture-original' not in p.stdout
            cases.append(name)
        run('complete',all_args,0,'complete',[8,113,36])
        run('omitted_roots',args+['--ram02-root',str(root/'ram02')],2,'incomplete',[0,0,18])
        cp = root/'ram02'/lock['checkpoints'][0]['file']; data=cp.read_bytes();cp.unlink()
        run('missing_checkpoint',all_args,2,'incomplete',[8,113,35]);write(cp,data)
        write(cp,data+b'!');run('changed_checkpoint',all_args,1,'mismatch_or_unreadable',[8,113,35]);write(cp,data)
        route=root/'routing'/'alphabet_sort.jsonl';data=route.read_bytes();route.unlink()
        run('missing_route',all_args,2,'incomplete',[7,112,36]);write(route,data)
        write(route,data+b'!');run('changed_route',all_args,1,'mismatch_or_unreadable',[7,112,36]);write(route,data)
        pin=root/'looped'/'calibration.jsonl';data=pin.read_bytes();write(pin,data+b'\n')
        run('changed_calibration',all_args,1);write(pin,data)
        output=root/'receipt.json';run('new_output',all_args+['--out',str(output)],0);first=output.read_bytes();assert json.loads(first)['verdict']=='complete'
        run('no_overwrite',all_args+['--out',str(output)],1);assert output.read_bytes()==first
        print(json.dumps(dict(schema='rsi-meta-08.synthetic-cli.v1',cases=cases,passed=len(cases),external_originals_verified=0,checks='passed'),indent=2))

if __name__ == '__main__':
    main()
