"""Run from any folder. Default checks use bundled statistics without network access."""
import argparse, json, os, sys, hashlib, time, shutil, subprocess, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def _norm(p): return p.read_bytes().replace(b'\r\n',b'\n')
def download(target,cache,allow_network):
    for name,rec in json.loads((ROOT/'sources.json').read_text()).items():
        src=cache/name
        if not src.exists():
            if not allow_network: raise SystemExit(f"Missing {src}. Add --download to fetch the pinned files.")
            src.parent.mkdir(parents=True,exist_ok=True)
            for trial in range(4):
                try:
                    url=rec['url']
                    if trial%2 and url.startswith('https://raw.githubusercontent.com/'):
                        a,b,v,path=url.split('githubusercontent.com/',1)[1].split('/',3)
                        url=f'https://cdn.jsdelivr.net/gh/{a}/{b}@{v}/{path}'
                    with urllib.request.urlopen(url, timeout=90) as r: data=r.read()
                    if hashlib.sha256(data).hexdigest()!=rec['sha256']:raise ValueError(name)
                    src.write_bytes(data)
                    break
                except Exception:
                    if trial==3:raise
                    time.sleep(3)
        if hashlib.sha256(src.read_bytes()).hexdigest()!=rec['sha256']: raise SystemExit(f"Input mismatch: {name}")
        dst=target/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
def check_outputs(dest):
    import numpy as np, pandas as pd
    for p in sorted((ROOT/'results').glob('*.npz')):
        old=np.load(p); new=np.load(dest/'results'/p.name)
        for k in ('C','V','rhs','X','feasible','good'):np.testing.assert_array_equal(old[k],new[k])
    for name in ('fixed_panel/aggregate.csv','fixed_panel/views.csv','results/depth_greedy.csv','results/one_correction.csv','bounded/aggregate.csv','bounded/views.csv','results/coverage.csv','results/endpoint.csv','results/sweep.csv','results/transfer.csv','results/revoke.csv','results/downstream.csv','results/shared.csv','results/joint.csv','results/limits.csv','coupled/totals.csv','coupled/pairs.csv'):
        pd.testing.assert_frame_equal(pd.read_csv(ROOT/name),pd.read_csv(dest/name),rtol=1e-10,atol=1e-10)
    for file in ['one_correction.json','depth_proofs.json','correction.json','joint.json','sparse_witnesses.json']:
        assert json.loads((ROOT/'results'/file).read_text())==json.loads((dest/'results'/file).read_text())
    for p in (ROOT/'results').glob('policy_*.json'):
        assert json.loads(p.read_text())==json.loads((dest/'results'/p.name).read_text())
    print('Exact certificates, masks, selected policies, scope and bounded coverage all match.')
def main():
    if not __debug__:raise SystemExit('Run without -O so all consistency checks execute.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full',action='store_true',help='Rebuild from 20 pinned public tables')
    ap.add_argument('--download',action='store_true',help='Fetch missing public inputs for --full')
    ap.add_argument('--cache',type=Path,default=ROOT,help='Parent of inputs/')
    ap.add_argument('--output',type=Path,default=ROOT/'replay',help='Must be a new directory')
    ap.add_argument('--stress',action='store_true',help='Also run full-protection MILP stress tests with time limits')
    args=ap.parse_args()
    dest=args.output.resolve()
    if dest.exists():raise SystemExit(f"Choose a new --output directory. {dest} exists.")
    dest.mkdir(parents=True)
    for d in ['src','checks','proofs','bounded','incidence','verify','explore','coupled','fixed_panel','margins']:
        shutil.copytree(ROOT/d,dest/d,ignore=shutil.ignore_patterns('*.csv','*_witnesses.json','__pycache__'))
    for d in ['tmp','cache','logs','paper']:(dest/d).mkdir()
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
         'TMPDIR':str(dest/'tmp'),'XDG_CACHE_HOME':str(dest/'cache'),'MPLCONFIGDIR':str(dest/'cache'/'mpl'),
         'PYTHONPATH':os.pathsep.join([str(dest/'src'),os.environ.get('PYTHONPATH','')])}
    def run(script,*options):
        path=dest/'logs'/(script.replace('/','_')+'.log')
        print('Running',script,flush=True)
        with path.open('w') as f:r=subprocess.run([sys.executable,'-u',script+'.py',*options],env=env,cwd=dest,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode: raise SystemExit(path.read_text(errors='replace')[-1800:])
    if args.full:
        download(dest,args.cache.resolve(),args.download)
        (dest/'results').mkdir()
        for mod in 'audit more practice independent frontier'.split():run('src/'+mod)
    else:
        shutil.copytree(ROOT/'results',dest/'results')
    (dest/'correlated').mkdir()
    shutil.copy2(ROOT/'correlated/check_dag.py',dest/'correlated/check_dag.py')
    run('correlated/check_dag')
    (dest/'readers').mkdir()
    shutil.copy2(ROOT/'readers/separation.py',dest/'readers/separation.py')
    run('readers/separation')
    for script in ('src/selective','src/sweep','src/endpoint','src/path','src/fixed','proofs/check','proofs/check8','checks/recompute','checks/secondary','src/revoke','explore/create'):
        run(script)
    if args.full:
        for script in ('src/mixed','src/large','bounded/run','incidence/replay','incidence/examples','incidence/summarize','checks/raw_check','src/plots','src/downstream','src/joint','src/shared','verify/check','verify/check_large','verify/summarize','verify/check_joint'):
            run(script)
    else:
        for name in ['views.csv','aggregate.csv']:shutil.copyfile(ROOT/'bounded'/name,dest/'bounded'/name)
        for script in ['src/shared','verify/check','verify/summarize']:run(script)
    for script in ('src/limits','coupled/run','src/sparse_joint'):run(script)
    run('src/cut_proofs')
    run('src/one_correction')
    run('src/applicable')
    (dest/'live').mkdir()
    shutil.copyfile(ROOT/'live/solutions.json',dest/'live/solutions.json')
    run('explore/release')
    for name in ('results/applicable.json','results/applicable.csv','explore/release.html'):
        assert _norm(dest/name)==_norm(ROOT/name),name
    shutil.copytree(ROOT/'public_board',dest/'public_board')
    run('public_board/verify_completion')
    run('public_board/verify_proxy')
    (dest/'public_board/visible_insertion.json').unlink()
    run('public_board/visible_insertion')
    assert _norm(dest/'public_board/visible_insertion.json')==_norm(ROOT/'public_board/visible_insertion.json')
    (dest/'public_board/strict.json').unlink()
    run('public_board/strict9')
    assert _norm(dest/'public_board/strict.json')==_norm(ROOT/'public_board/strict.json')
    (dest/'applicability').mkdir()
    shutil.copyfile(ROOT/'applicability/verify_utility.py',dest/'applicability/verify_utility.py')
    run('applicability/verify_utility')
    shutil.copytree(ROOT/'full_list',dest/'full_list')
    run('full_list/verify_full_eligible')
    assert (dest/'logs/full_list_verify_full_eligible.log').read_text()==(ROOT/'full_list/verification.txt').read_text(encoding='utf-8-sig')
    shutil.copytree(ROOT/'calendar',dest/'calendar')
    (dest/'calendar/audit.json').unlink()
    run('calendar/audit')
    assert json.loads((dest/'calendar/audit.json').read_text())==json.loads((ROOT/'calendar/audit.json').read_text())
    (dest/'entrant').mkdir()
    for name in ['sparse','tight_verify','center','projected','project_test','midranks','verify_perturbation_no_margin']:
        shutil.copyfile(ROOT/'entrant'/(name+'.py'),dest/'entrant'/(name+'.py'))
    run('entrant/sparse')
    run('entrant/tight_verify')
    run('entrant/center')
    run('entrant/project_test')
    run('entrant/midranks')
    run('entrant/verify_perturbation_no_margin')
    run('fixed_panel/run')
    if args.full:
        for f in (ROOT/'entrant').iterdir():
            if f.is_file() and f.suffix in ('.py','.gz'):shutil.copyfile(f,dest/'entrant'/f.name)
        run('entrant/nonedges','--inputs','inputs','--output','entrant/nonedges.csv')
        for mod in ['nonedge_controls','fraction']:run('entrant/'+mod)
        for f in ['nonedges.csv','fraction.csv']:
            assert _norm(dest/'entrant'/f)==_norm(ROOT/'entrant'/f)
        shutil.copytree(ROOT/'entrant_certificate',dest/'entrant_certificate')
        run('entrant_certificate/check','--inputs','inputs','--output','entrant_certificate/recheck.csv')
        assert _norm(dest/'entrant_certificate/recheck.csv')==_norm(ROOT/'entrant_certificate/summary.csv')
        (dest/'loss_rule').mkdir()
        shutil.copy2(ROOT/'loss_rule/check_placement_bound.py',dest/'loss_rule/check_placement_bound.py')
        run('loss_rule/check_placement_bound','--inputs','inputs')
        shutil.copytree(ROOT/'full_graph',dest/'full_graph')
        run('full_graph/complete','--inputs','inputs','--output','full_graph/rechecked.csv')
        assert _norm(dest/'full_graph/rechecked.csv')==_norm(ROOT/'full_graph/summary.csv')
        shutil.copytree(ROOT/'slices',dest/'slices')
        run('slices/verify','--inputs','inputs')
        for f in ['equal_live','verify_live','nonedges']:shutil.copyfile(ROOT/'entrant'/(f+'.py'),dest/'entrant'/(f+'.py'))
        shutil.copyfile(ROOT/'live/verify.py',dest/'live/verify.py')
        run('entrant/equal_live')
        def scores(path):
            return {(r['tag'],r['space'],r['policy'],r['mode']):r['minimum'] for r in json.loads(path.read_text())}
        assert scores(dest/'entrant/live.json')==scores(ROOT/'entrant/live.json')
        run('entrant/verify_live','--inputs','inputs')
        shutil.copyfile(ROOT/'entrant/relaxed_views.csv',dest/'entrant/relaxed_views.csv')
        run('entrant/longest_live')
        assert scores(dest/'entrant/live_longest.json')==scores(ROOT/'entrant/live_longest.json')
        run('entrant/verify_longest','--inputs','inputs')
        run('coupled/verify')
        run('margins/run')
        run('src/linked')
        run('src/block_policy')
        for name in ['margins/views.csv','margins/totals.csv','results/block_policy.csv','results/block.csv','results/linked.csv','results/complete_linkage.csv','results/link_witnesses.json','results/block_events.json']:
            assert _norm(dest/name)==_norm(ROOT/name),name
        for f in (ROOT/'margins').glob('*_witnesses.json'):
            assert _norm(dest/'margins'/f.name)==_norm(f),f
    check_outputs(dest)
    if args.stress:run('src/scale')
    print('PASS',dest)
if __name__=='__main__': main()
