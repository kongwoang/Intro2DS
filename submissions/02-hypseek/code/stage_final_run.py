"""Stage exact companion files from a verified selected A2 evidence archive.

Call from run.sh in a fresh Kaggle session. Original notebook cell launchers
and all observed child commands are preserved in the archives.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'A2_reproduce'
W=Path('/kaggle/working')
if not __debug__ or len(sys.argv)!=2:
    raise SystemExit('Expected one selected session')
session=sys.argv[1]
summary=json.loads((DATA/'final_run_summary.json').read_bytes())
rec=next(x for x in summary['sessions'] if x['session']==session)
source=DATA/'final_runs'/rec['archive']
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha(source.read_bytes())==rec['archive_sha256']
assert W.is_dir() and Path('/kaggle/input').is_dir()
common=['bootstrap.py','measure.py','frozen.sha256','counts.json','inputs.json']
if session in ('F83','F87'):
    prefix=''
    files=common
    guards=[session+'_DUDE',session+'_DUDE.zip','a241_dude_results','a234_runtime','HypSeek','F87_telemetry.jsonl']
elif session=='F85':
    prefix='F85/'
    files=[prefix+x for x in ('measure85.py','assets.py','imports.py','prepare.py','reference.csv','inputs.json','recovery.json','control/a242_d4d6c_cdk2_independent_audit.json','control/a242_d4d6b_r1_full_cdk2_screening.json','control/d4d6b_r1_full_cdk2/saved_preds.npy','control/d4d6b_r1_full_cdk2/saved_labels.npy')]
    guards=['F85','F85_DEKOIS.zip','a242_gpu_runtime','a242_native_loader']
else:
    assert session=='F861'
    prefix='F86/'
    files=[prefix+x for x in ('worker.py','measure86.py','assets.py','imports.py','ref.csv','inputs.json','baseline.json')]
    guards=['F86','F86_batch','F861_PCBA.zip','F861_local','a242_gpu_runtime','a242_native_loader','uniport_fasta']
assert not any((W/x).exists() for x in guards),'Use a fresh session'
with zipfile.ZipFile(source) as z:
    hashes=json.loads(z.read(prefix+'checksums.json'))
    assert all(sha(z.read(n))==hashes[n] for n in files)
    for n in files:
        dest=W/n
        if dest.exists():
            assert dest.read_bytes()==z.read(n),str(dest)
    for n in files:
        dest=W/n
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            with dest.open('xb') as f:f.write(z.read(n))
print('Exact companion files staged for',session)
