from pathlib import Path
from rdkit.ML.Scoring.Scoring import CalcBEDROC, CalcAUC, CalcEnrichment
from sklearn.metrics import roc_auc_score
import numpy as np,json,os,hashlib,zipfile
root=Path('/kaggle/working/a235_gpu_smoke_results')/os.environ['RUN_ID']
d=root/'DUDE/inha'; rpt=root/'a235_smoke_report.json';rep=json.loads(rpt.read_text())
assert rep['status']=='SMOKE_EXECUTED_NOT_PAPER_REPRODUCTION'
assert rep['results']['target']=='inha' and rep['results']['n_ligands']==2343
names=['saved_mols_embed.npy','saved_pocket_embed.npy','saved_prot_embed.npy','saved_labels.npy','saved_preds.npy']
assert all((d/n).is_file() for n in names)
y=np.load(d/'saved_labels.npy',allow_pickle=False)
s=np.load(d/'saved_preds.npy',allow_pickle=False)
assert y.shape==s.shape==(2343,) and int(y.sum())==43
assert np.isfinite(s).all()
ranked=np.column_stack([s,y]);ranked=ranked[np.argsort(s)[::-1]]
auc,bedroc=roc_auc_score(y,s),CalcBEDROC(ranked,1,80.5)
ef=CalcEnrichment(ranked,1,[0.005,0.01,0.02,0.05])
assert abs(auc-CalcAUC(ranked,1))<1e-6
assert all(np.isfinite(x) for x in [auc,bedroc,*ef])
print('VERIFIED INHA:',{'auc':auc,'bedroc':bedroc,'EF@1%':ef[1]})
files=[rpt,Path('/kaggle/working/a235_runner_logs')/(os.environ['RUN_ID']+'.log')]+[d/n for n in names]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest={'scope':'DUD-E/inha smoke only, not full paper reproduction',
          'run_id':os.environ['RUN_ID'],'files':{p.name:sha(p) for p in files}}
archive=Path('/kaggle/working')/('a235_'+os.environ['RUN_ID']+'_evidence.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    z.write(rpt,'report/a235_smoke_report.json')
    z.write(files[1],'logs/smoke.log')
    for n in names:z.write(d/n,'outputs/DUDE/inha/'+n)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('A2 INHA VERIFIED EVIDENCE:',archive,sha(archive))
