#!/usr/bin/env python3
"""Candidate external strict-loading HypSeek DUDE/inha smoke runner.

UNVERIFIED on Kaggle: code review required. Never calls frozen test.py main/test.sh.
Defaults to read-only path preflight. --execute DOES instantiate model, load checkpoint
and call frozen task.test_dude(model); user opts in explicitly after environment
and resource review. This tool cannot guarantee the model fits Tesla T4.

Only use with an author-shared trusted checkpoint; Uni-Core loads pickle with
weights_only=False. Assumed one visible GPU, 12+ GiB free, pinned Python/PyTorch.
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from a235_smoke_preflight import (CKPT,REPO,UNICORE,RUNTIME,STAGE,TARGET,
                                   inspect)

RESULTS_BASE=Path('/kaggle/working/a235_gpu_smoke_results')


def build_cli(result_dir:Path)->list[str]:
    return [str(STAGE),'--user-dir',str(REPO/'unimol'),
        '--valid-subset','test','--results-path',str(result_dir),
        '--num-workers','8','--ddp-backend','c10d','--distributed-world-size','1',
        '--batch-size','256','--task','test_task','--loss','three_hybrid_loss',
        '--arch','three_hybrid_model','--fp16','--fp16-init-scale','4',
        '--fp16-scale-window','256','--seed','1','--path',str(CKPT),
        '--log-interval','100','--log-format','simple',
        '--max-pocket-atoms','511','--test-task','DUDE']


def validate_args(args)->dict:
    mandatory={'task':'test_task','arch':'three_hybrid_model',
         'test_task':'DUDE','data':str(STAGE), 'path':str(CKPT),
         'finetune_mol_model':None,'finetune_pocket_model':None,
         'distributed_world_size':1,'device_id':0,'batch_size':256,
         'num_workers':8,'max_pocket_atoms':511,'fp16':True,'cpu':False}
    bad={k:(getattr(args,k,'MISSING'),v) for k,v in mandatory.items()
         if getattr(args,k,'MISSING')!=v}
    if bad: raise ValueError('Effective CLI argument mismatch: '+repr(bad))
    return {k:getattr(args,k) for k in mandatory}


def assert_results(output_dir:Path)->dict:
    import numpy as np
    names=['saved_mols_embed.npy','saved_pocket_embed.npy','saved_prot_embed.npy',
           'saved_labels.npy','saved_preds.npy']
    target=output_dir/'DUDE'/'inha'
    assert target.is_dir(),'Target was skipped or no output written'
    assert sorted(x.name for x in target.iterdir())==sorted(names),'Unexpected or missing NPY outputs'
    data={n:np.load(target/n,allow_pickle=False) for n in names}
    assert all(np.isfinite(a).all() for a in data.values()),'NaN/Inf results'
    labels=data['saved_labels.npy']; scores=data['saved_preds.npy']
    assert labels.ndim==scores.ndim==1
    assert len(labels)==len(scores)==2343, f'Unexpected target count {len(labels)}'
    assert set(np.unique(labels).tolist())=={0,1},'Missing class or invalid labels'
    embs=[data[n] for n in names[:3]]
    assert all(a.ndim==2 and a.shape[1]>0 for a in embs)
    assert embs[0].shape[0]==len(labels)
    assert len({a.shape[1] for a in embs})==1
    return {'target':'inha','n_ligands':len(labels),
            'positive_labels':int(labels.sum()),
            'npy_files':names,
            'embedding_shapes':[list(a.shape) for a in embs],
            'score_min':float(scores.min()),'score_max':float(scores.max())}


def execute(*, output_dir:Path, memory_limit_fraction:float=0.85)->dict:
    # All checkpoint/model calls are exclusively in --execute branch.
    # Pin CUDA_VISIBLE_DEVICES=0 outside process to avoid PyTorch initialization ambiguity.
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0', 'Require CUDA_VISIBLE_DEVICES=0 for single GPU'
    assert os.environ.get('HF_HUB_OFFLINE')=='1'
    assert os.environ.get('TRANSFORMERS_OFFLINE')=='1'
    assert os.environ.get('PYTHONDONTWRITEBYTECODE')=='1'
    assert Path.cwd()==RUNTIME, 'Must cwd to runtime for verified local FASTA'
    # Guard no filesystem overwrites, including stale output.
    assert not output_dir.exists(),f'Results directory already exists: {output_dir}'
    assert output_dir.parent==RESULTS_BASE
    RESULTs_dir_not_under_input = not output_dir.resolve().is_relative_to(Path("/kaggle/input"))
    assert RESULTs_dir_not_under_input
    assert 0.0<memory_limit_fraction<=0.85
    env_check=inspect(checkpoint_hash=True)
    import torch
    assert sys.version_info[:3]==(3,11,8)
    assert torch.__version__=='2.7.0+cu118',torch.__version__
    assert torch.version.cuda=='11.8'
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    total_bytes=torch.cuda.get_device_properties(0).total_memory
    # 2GiB plan reserve: only a coarse guard; CUDA OOM remains possible.
    free_bytes,_=torch.cuda.mem_get_info(0)
    assert free_bytes>=12*1024**3,'Insufficient starting free GPU memory'
    assert total_bytes>=14*1024**3,'Unexpected GPU VRAM total'
    torch.cuda.set_per_process_memory_fraction(memory_limit_fraction,0)
    torch.manual_seed(1)
    from unicore import options,tasks,checkpoint_utils
    from a235_strict_state_guard import strict_apply_to_constructed_model
    # Do not import unimol BEFORE parse: --user-dir handles module registration.
    parser=options.get_validation_parser()
    parser.add_argument('--test-task',type=str,default='DUDE',
                        choices=['DUDE','PCBA','CASF','PDB','FEP','BDB','DEKOIS','ALL','DEMO'])
    options.add_model_args(parser)
    args=options.parse_args_and_arch(parser,input_args=build_cli(output_dir))
    arg_report=validate_args(args)
    # Confirm checkpoint hashes BEFORE deserializing trusted pickle. Pin source commits.
    loaded_state=checkpoint_utils.load_checkpoint_to_cpu(str(CKPT))
    assert isinstance(loaded_state,dict) and 'model' in loaded_state
    # No warmstart paths, therefore task.build_model cannot load extra ckpts.
    task=tasks.setup_task(args)
    model=task.build_model(args)  # May allocate CUDA for logit_scale! 
    strict_report=strict_apply_to_constructed_model(model,loaded_state['model'],expected_key_count=619)
    del loaded_state
    model.half()
    model.cuda()
    model.eval()
    torch.cuda.synchronize()
    model_loaded_vram_mib=round(torch.cuda.memory_allocated(0)/1024**2,1)
    # Once model is available, create new output; no rescoring of stale run.
    RESULTS_BASE.mkdir(mode=0o700,exist_ok=True)
    output_dir.mkdir(mode=0o700)
    start=time.monotonic()
    with torch.inference_mode():
        task.test_dude(model)
    torch.cuda.synchronize()
    run_s=time.monotonic()-start
    result_report=assert_results(output_dir)
    return {'status':'SMOKE_EXECUTED_NOT_PAPER_REPRODUCTION',
            'path_preflight':env_check,'cli_effective':arg_report,
            'strict_state_report':strict_report,
            'model_loaded_vram_mib':model_loaded_vram_mib,
            'peak_torch_allocated_mib':round(torch.cuda.max_memory_allocated(0)/1024**2,1),
            'peak_torch_reserved_mib':round(torch.cuda.max_memory_reserved(0)/1024**2,1),
            'inference_seconds':round(run_s,2),
            'results':result_report}


def main(argv=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true',help='Explicitly launch real GPU smoke, including model/checkpoint loading')
    p.add_argument('--run-id',default='',help='Unique run id required for execute')
    args=p.parse_args(argv)
    if not args.execute:
        print(json.dumps({**inspect(checkpoint_hash=False),
            'status':'REVIEW_ONLY_NO_GPU',
            'strict_loading_executed':False,
            'message':'--execute is a separate controlled GPU smoke action, not done here'},indent=2))
        return 0
    if not args.run_id or not args.run_id.isascii() or not args.run_id.replace('_','').replace('-','').isalnum():
        p.error('A unique alphanumeric run-id is required for --execute')
    import datetime
    output_dir=RESULTS_BASE/args.run_id
    result=execute(output_dir=output_dir)
    report_path=output_dir/'a235_smoke_report.json'
    report_path.write_text(json.dumps(result,indent=2,default=str)+'\n')
    print(json.dumps(result,indent=2,default=str))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
