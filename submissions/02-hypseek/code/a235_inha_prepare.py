import hashlib,json,os,urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download
r=Path(os.environ['RUNTIME']);data=Path(os.environ['DATA'])
stage=r/'one_target_stage/DUDE'; source=data/'DUD-E/inha'; target=stage/'DUD-E/inha'
assert (source/'mols.lmdb').stat().st_size==8302592
assert (source/'pocket.lmdb').stat().st_size==28672
rows=[x for x in json.loads((data/'dude.json').read_text()) if x[2].upper()=='INHA']
assert rows==[['P9WGR0','2h7l','INHA']]
target.parent.mkdir(parents=True,exist_ok=True)
if target.is_symlink(): assert target.resolve()==source.resolve()
else:
    assert not target.exists()
    target.symlink_to(source,target_is_directory=True)
index=stage/'dude.json'
if index.exists(): assert json.loads(index.read_text())==rows
else:index.write_text(json.dumps(rows,indent=2)+'\n')
assert sorted(x.name for x in target.parent.iterdir())==['inha']
f=r/'uniport_fasta/P9WGR0.fasta'; f.parent.mkdir(parents=True,exist_ok=True)
if not f.exists(): f.write_bytes(urllib.request.urlopen('https://rest.uniprot.org/uniprotkb/P9WGR0.fasta',timeout=30).read())
assert hashlib.sha256(f.read_bytes()).hexdigest()=='241b2421e2b265bc7dc418ed81a3ac9544394e3582a95a6fc5a0552a0ed40f0a'
s=snapshot_download(repo_id='facebook/esm2_t12_35M_UR50D',revision=os.environ['ESM_REV'],allow_patterns=['*.json','vocab.txt','model.safetensors','pytorch_model.bin'])
p=Path(s); assert p.name==os.environ['ESM_REV'] and (p/'config.json').is_file()
assert (p/'model.safetensors').stat().st_size==136008798
ref=p.parent.parent/'refs/main';ref.parent.mkdir(parents=True,exist_ok=True)
if ref.exists():assert ref.read_text().strip()==p.name
else:ref.write_text(p.name)
print('A2 INHA STAGE + FASTA + ESM OFFLINE CACHE: PASS')
