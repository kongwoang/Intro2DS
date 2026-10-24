from pathlib import Path
import json,zipfile
root=Path('/kaggle/working/a238_a1_export')
meta={'stage':'A1_EVIDENCE_EXPORT','python':'3.11.8','torch':'2.7.0+cu118',
      'HypSeek':'65520f347ac98a2cf2d6f80c64873763211248cc',
      'Uni-Core':'ace6fae1c8479a9751f2bb1e1d6e4047427bc134',
      'gpu_inference_executed_by_export':False}
(root/'export_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
archive=Path('/kaggle/working/a238_hypseek_a1_evidence.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(root))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('A1 EVIDENCE EXPORT: PASS',archive)
