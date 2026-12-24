"""Verify archived report inputs, full test-cell coverage and means; no model execution."""
import hashlib
import itertools
import json
from pathlib import Path
import h5py
import numpy as np


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

root=Path('/scratch/zituoc/phycoflow-scaleup.lG3n7e')
docs=Path(__file__).resolve().parents[1]
for case in ['ks','brusselator']:
    out=Path(__file__).parent/case/'source142-v2'
    result=json.loads((out/'analysis.json').read_text()); receipt=json.loads((out/'receipt.json').read_text())
    assert sha(out/'analysis.json')==receipt['analysis_sha256']
    assert sha(out/'manuscript.pdf')==receipt['pdf_sha256']
    for name,digest in receipt['unchanged_artifacts'].items(): assert sha(out/name)==digest
    config=json.loads((docs/f'canonical-extension-source-v1/{case}_seed142.json').read_text())
    with h5py.File(config['data']['path']) as f:
        ids={int(f['trajectory_id'][i]) for i in f['splits/test'][:]}
    assert len(ids)==32
    frames=[None] if case=='ks' else [1,120,239]
    expected={(142,i,f,d) for i,f,d in itertools.product(ids,frames,[0,1])}
    counts={}; checks={}; errors=[]
    for kind,section in [('primary',result),('supplement',result['supplement'])]:
        for path,digest in section['input_sha256'].items(): assert sha(Path(path))==digest,path
        status=json.loads((root/'canonical_extension_sources_v1'/case/'seed142'/('development_v1' if kind=='primary' else 'supplement_v1')/'status.json').read_text())
        assert status['complete'] is True
        counts[kind]={}
        for arm,entry in status['evaluations'].items():
            p=Path(entry['path']); assert sha(p)==entry['sha256']; a=json.loads(p.read_text())
            assert a['complete'] and a['identity']['split']=='test'
            cells={(r['source_seed'],int(r['trajectory_id']),r['frame'],r['draw']) for r in a['rows']}
            assert cells==expected and len(a['rows'])==len(expected),(case,kind,arm)
            for key,mean in section['means'][case][arm].items():
                actual=float(np.mean([r['metrics'][key] for r in a['rows']]))
                assert np.isclose(actual,mean,rtol=1e-12,atol=1e-14),(case,kind,arm,key)
                errors.append(abs(actual-mean))
            counts[kind][arm]=len(cells)
        checks[kind]={'input_hashes':len(section['input_sha256']),'arms':len(counts[kind])}
    audit={'complete':True,'case':case,'source_seeds':[142],'test_ICs':32,'frames':frames,'draws':[0,1],'coverage':counts,'checks':checks,'maximum_absolute_mean_discrepancy':max(errors),'bootstrap_recomputed':False,'model_or_gradient_executed':False,'verification_script_sha256':sha(Path(__file__))}
    (out/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(case,checks,'maximum mean difference',max(errors))
