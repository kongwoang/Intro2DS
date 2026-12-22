#!/usr/bin/env python3
"""Side-effect-free* path and metadata checks for A2.35 candidate.
*Reading files, git status and SHA256 only; no imports from torch/unimol/transformers.
"""
from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path('/kaggle/working')
RUNTIME=ROOT/'a234_runtime'
REPO=ROOT/'HypSeek'
UNICORE=RUNTIME/'Uni-Core'
STAGE=RUNTIME/'one_target_stage/DUDE'
TARGET=STAGE/'DUD-E/inha'
FASTA=RUNTIME/'uniport_fasta/P9WGR0.fasta'
CKPT=Path('/kaggle/input/datasets/namchuc/hypseek-vs-checkpoint/checkpoint_avg_41-50_vs.pt')
REPO_SHA='65520f347ac98a2cf2d6f80c64873763211248cc'
UNICORE_SHA='ace6fae1c8479a9751f2bb1e1d6e4047427bc134'
CKPT_SHA='d66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4'
FASTA_SHA='241b2421e2b265bc7dc418ed81a3ac9544394e3582a95a6fc5a0552a0ed40f0a'
EXPECTED_INDEX=[['P9WGR0','2h7l','INHA']]


def hash_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as fd:
        for chunk in iter(lambda:fd.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def check_git(repo:Path, sha:str)->None:
    def call(*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    assert call('rev-parse','HEAD')==sha, f'HEAD mismatch: {repo}'
    assert not call('status','--porcelain'), f'dirty repository: {repo}'


def inspect(*, checkpoint_hash:bool=False)->dict:
    check_git(REPO,REPO_SHA)
    check_git(UNICORE,UNICORE_SHA)
    assert CKPT.is_file() and CKPT.stat().st_size==1555412457
    assert FASTA.is_file() and hash_file(FASTA)==FASTA_SHA
    fasta_seq=''.join(x.strip() for x in FASTA.read_text().splitlines() if x and not x.startswith('>'))
    assert len(fasta_seq)==269
    assert json.loads((STAGE/'dude.json').read_text())==EXPECTED_INDEX
    assert sorted(p.name for p in (STAGE/'DUD-E').iterdir())==['inha']
    assert TARGET.is_symlink(), 'stage must symlink mounted input'
    expected_source=Path('/kaggle/input/datasets/namchuc/hypseek-screening-full/test_datasets/DUD-E/inha')
    assert TARGET.resolve()==expected_source.resolve() and expected_source.is_dir()
    for name in ['mols.lmdb','pocket.lmdb']:
        assert (TARGET/name).is_file() and (TARGET/name).stat().st_size>0
    if checkpoint_hash:
        assert hash_file(CKPT)==CKPT_SHA,'Checkpoint hash mismatch'
    return dict(status='PASS_PATH_PREFLIGHT',git_clean=True,checkpoint_bytes=CKPT.stat().st_size,
                checkpoint_sha256_checked=checkpoint_hash,
                fasta_sha256=FASTA_SHA,target='DUD-E/inha',fasta_length=269,
                target_mols_lmdb_bytes=(TARGET/'mols.lmdb').stat().st_size,
                target_pocket_lmdb_bytes=(TARGET/'pocket.lmdb').stat().st_size,
                model_loaded=False,inference_executed=False)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rehash-checkpoint',action='store_true')
    args=p.parse_args()
    print(json.dumps(inspect(checkpoint_hash=args.rehash_checkpoint),indent=2))
