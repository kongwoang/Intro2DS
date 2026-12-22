# A3 K2.20-R standalone epoch-1 checkpoint training.
# Run this entire cell once, after R5_R2_STATUS: PASS.
# No code217_fixed/code218/old log required.
from pathlib import Path
import os,hashlib,json,subprocess,time,shutil

W=Path('/kaggle/working')
PY=W/'fnta-venv/bin/python'
S=W/'hypseek-a3-staging-restored'
O=W/'a3-native-overlay/HypSeek'
U=W/'sources/Uni-Core'
H=W/'sources/HypSeek'
E=W/'a3-esm-hf-cache'
WEIGHTS=Path('/kaggle/input/datasets/namchuc/hypseek-a3-pretrained-unimol-weights')
LOG=W/'a3-k2.20-standalone-epoch1.log'
CKPT=W/'a3-k2.20-hypseek-epoch1.safetensors'
META=W/'a3-k2.20-hypseek-epoch1.metadata.json'
TMP=W/'a3-k2.20-hypseek-epoch1.tmp.safetensors'

print('=== A3 K2.20-R STANDALONE ONE-EPOCH CHECKPOINT ===',flush=True)
for name,p in [('PY',PY),('STAGING',S),('OVERLAY',O),('UNICORE',U),('HYPSEEK',H),('ESM',E),('WEIGHTS',WEIGHTS)]:
    assert p.exists(), ('RECOVERY_COMPONENT_MISSING',name,str(p))
assert all(not (S/name).is_symlink() for name in ('train_lig_all_blend.lmdb','train_prot_all_blend.lmdb')), 'LOCAL_LMDB_REQUIRED'

for p in (LOG,CKPT,META,TMP):
    assert not p.exists(), ('REFUSE_OVERWRITE',str(p))

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):
            h.update(buf)
    return h.hexdigest()

PINNED={
 H:'65520f347ac98a2cf2d6f80c64873763211248cc',
 U:'ace6fae1c8479a9751f2bb1e1d6e4047427bc134',
}
def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
source_before={}
for repo,commit in PINNED.items():
    assert git(repo,'rev-parse','HEAD')==commit, ('FROZEN_COMMIT_CHANGED',str(repo))
    source_before[str(repo)]=git(repo,'status','--porcelain','--untracked-files=all')
print('FROZEN_COMMITS=PASS',flush=True)

# Verify files in recovered staging (source input immutable).
expected_lmdb={
 'train_lig_all_blend.lmdb':(4064583680,'b4e644a0861bee493c7332660d4dccaef905759c29179a1a76db81d10a80aab1'),
 'train_prot_all_blend.lmdb':(1775366144,'c06285b957cf453fa69f4d43125cb14eae5bba5b5eb4450b931a14f2b0002b48'),
}
for name,(size,digest) in expected_lmdb.items():
    p=S/name
    assert p.is_file() and p.stat().st_size==size and sha256(p)==digest, ('TRAIN_LMDB_SHA256_MISMATCH',name)
    print('TRAIN_LMDB_SHA256_PASS:',name,flush=True)
expected_weights={
 'mol_pre_no_h_220816.pt':'da27196af09a8c6d089e10b7764b6a716bcc33da227fc118f5b45b0e484585e9',
 'pocket_pre_220816.pt':'8d1bb06516d931d816f19e9c2f2bd5fcc2577d8875b714e15503f2ca9a0d2fce',
}
for name,digest in expected_weights.items():
    assert sha256(WEIGHTS/name)==digest,('PRETRAINED_SHA256_MISMATCH',name)
    print('PRETRAINED_SHA256_PASS:',name,flush=True)
ref=E/'hub/models--facebook--esm2_t12_35M_UR50D/refs/main'
revision='6fbf070e65b0b7291e7bbcd451118c216cff79d8'
assert ref.read_bytes()==revision.encode('ascii'),'ESM_REVISION_MISMATCH'
model_file=E/'hub/models--facebook--esm2_t12_35M_UR50D/snapshots'/revision/'model.safetensors'
assert sha256(model_file)=='e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0', 'ESM_MODEL_SHA256_MISMATCH'
print('ESM_SHA256_PASS',flush=True)

assert shutil.disk_usage(W).free>=int(2.5*2**30),'INSUFFICIENT_CHECKPOINT_SPACE'
print('WORKING_DISK_FREE_GIB:',round(shutil.disk_usage(W).free/2**30,3),flush=True)
preflight=subprocess.run([str(PY),'-s','-B','-c','from safetensors.torch import save_file,load_file; import torch; print("SAFETENSORS_IMPORT_PASS")'],capture_output=True,text=True,timeout=60)
assert preflight.returncode==0,('SAFETENSORS_IMPORT_BLOCKED',preflight.stderr[-2000:])
print('SAFETENSORS_IMPORT_PASS',flush=True)

CHILD_CODE = r'''
# A3 K2.20 standalone checkpoint training (Kaggle T4)
import os, io, json, time, pickle, hashlib, resource, random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem
from unicore.data import LMDBDataset
from unimol.tasks.train_task import pocketscreen
from unimol.models.three_hybrid_model import ThreeHybridModel
from unimol.losses.three_hybrid_loss import ThreeHybridLoss

print('=== A3 K2.20 STANDALONE CHILD START ===', flush=True)
ROOT = Path(os.environ['A3_STAGE'])
WEIGHTS = Path(os.environ['A3_WEIGHTS'])
resource.setrlimit(resource.RLIMIT_CPU, (7200,7200))
torch.set_num_threads(1)
os.environ['WORLD_SIZE'] = '1'

stats=Counter()
unique=set()
allowed={
 ('numpy.core.multiarray','_reconstruct'): np.core.multiarray._reconstruct,
 ('numpy','ndarray'): np.ndarray,
 ('numpy','dtype'): np.dtype,
 ('rdkit.Chem.rdchem','Mol'): Chem.rdchem.Mol,
}
class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        key=(module,name)
        if key not in allowed:
            raise pickle.UnpicklingError('DISALLOWED_PICKLE_GLOBAL: '+repr(key))
        return allowed[key]
    def persistent_load(self,pid):
        raise pickle.UnpicklingError('PERSISTENT_REFERENCE_BLOCKED')

@lru_cache(maxsize=16)
def restricted_cached_getitem(dataset,index):
    if not hasattr(dataset,'env'):
        dataset.connect_db(dataset.db_path,save_to_self=True)
    with dataset.env.begin(write=False) as txn:
        raw=txn.get(dataset._keys[index])
    if raw is None or not 0<len(raw)<=8*1024*1024:
        raise RuntimeError('LMDB_RECORD_SIZE_OR_PRESENCE_INVALID')
    item=RestrictedUnpickler(io.BytesIO(raw)).load()
    if type(item) is not dict:
        raise RuntimeError('LMDB_RECORD_EXPECTED_DICT')
    source=Path(dataset.db_path).name
    if source=='train_lig_all_blend.lmdb':
        required={'atoms','coordinates','smi'}
    elif source=='train_prot_all_blend.lmdb':
        required={'pocket_atoms','pocket_coordinates'}
    else:
        raise RuntimeError('UNEXPECTED_LMDB_SOURCE: '+source)
    if not required.issubset(item):
        raise RuntimeError('LMDB_RECORD_KEYS_INVALID: '+source)
    stats['restricted_decodes']+=1
    return item

def counted_getitem(self,index):
    stats['getitem_requests']+=1
    if not isinstance(index,(int,np.integer)):
        raise TypeError('LMDB_INDEX_NOT_INTEGER')
    index=int(index)
    if not 0<=index<len(self._keys):
        raise IndexError(index)
    id=(str(self.db_path),index)
    unique.add(id)
    if len(unique)>5000:
        raise RuntimeError('LMDB_UNIQUE_RECORD_LIMIT_5000')
    return restricted_cached_getitem(self,index)

LMDBDataset.__getitem__=counted_getitem

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):
            h.update(buf)
    return h.hexdigest()

cache_paths=[
 ROOT/'cache/mol_smi2idx_train_blend.json',
 ROOT/'cache/pocket_name2idx_train_blend.json',
]
cache_before={str(p):sha256(p) for p in cache_paths}

args=SimpleNamespace(
 data=str(ROOT),save_dir='/kaggle/working/a3-smoke-native',
 seed=1,few_shot=False,valid_set='CASF',protein_similarity_thres=1.0,
 max_lignum=16,test_max_lignum=512,batch_size=2,
 max_pocket_atoms=256,max_seq_len=512,
 learn_curv=True,aperture_eta=1.2,
 finetune_mol_model=None,finetune_pocket_model=None,restore_model=None,
)
random.seed(1)
np.random.seed(1)
torch.manual_seed(1)
torch.cuda.manual_seed_all(1)

task=pocketscreen.setup_task(args)
pair=task.load_dataset('train')
assert len(pair.labels)==408
assert len(pair.trainidxmap)==488
assert len(pair)==488
print('NATIVE_TASK_LOAD=PASS',flush=True)


# Native epoch-1 sample and batch membership.
from unicore.data import data_utils
import hashlib, json

native_dataset = task.datasets['train']
native_dataset.set_epoch(1)
mapping = np.asarray(native_dataset._cur_indices.array, dtype=np.int64)
assert mapping.shape == (488,)
assert np.array_equal(np.sort(mapping), np.arange(488))

native_batches = native_dataset.batch_by_size(
    native_dataset.ordered_indices(), batch_size=2,
    required_batch_size_multiple=1,
)
assert len(native_batches) == 244
assert all(len(b) == 2 for b in native_batches)

manifest = []
for batch_id, positions in enumerate(native_batches):
    indices = mapping[np.asarray(positions, dtype=np.int64)].tolist()
    ligands = []
    chars = []
    for idx in indices:
        assay = pair.labels[pair.trainidxmap[idx]]
        n = sum(l['smi'] in pair.mol_smi2idx for l in assay['ligands'])
        ligands.append(min(n, 16))
        chars.append(len(assay['sequence']))
    manifest.append({
        'batch_id': batch_id, 'indices': indices,
        'ligands': ligands, 'protein_chars': chars,
    })
manifest_hash = hashlib.sha256(json.dumps(
    manifest, sort_keys=True, separators=(',', ':')
).encode()).hexdigest()
assert manifest_hash == 'b91cc7d434a056f6a1b73b3e44150b71f12e6e609fb633264285056199220db1'

# Native Uni-Core EpochBatchIterator shuffles batches with seed+epoch.
with data_utils.numpy_seed(1 + 1):
    execution_order = np.random.permutation(len(native_batches)).tolist()
assert len(set(execution_order)) == 244
assert sorted(execution_order) == list(range(244))
order_hash = hashlib.sha256(json.dumps(execution_order, separators=(',', ':')).encode()).hexdigest()

print('NATIVE_EPOCH_MEMBERSHIP=PASS', flush=True)
print('EPOCH_MEMBERSHIP_SHA256:', manifest_hash, flush=True)
print('BATCH_EXECUTION_ORDER=UNICORE_SEED_PLUS_EPOCH', flush=True)
print('BATCH_EXECUTION_ORDER_SHA256:', order_hash, flush=True)
print('TOTAL_MICROBATCHES:', len(execution_order), flush=True)
print('EXPECTED_OPTIMIZER_UPDATES:', len(execution_order)//2, flush=True)

def samples_for_batch(batch_id):
    indices = manifest[batch_id]['indices']
    samples = [pair[int(i)] for i in indices]
    batch = pair.collater(samples)
    assert len(batch['protein']) == 2
    assert len(batch['batch_list']) == 2
    expected = sum(manifest[batch_id]['ligands'])
    count = len(batch['lig']['smi_name'])
    assert count == expected, ('LIGAND_COUNT_MISMATCH', batch_id, count, expected)
    assert 2 <= count <= 32
    return batch

# CUDA guard and pretraining (no unsafe PyTorch unpickle)
assert torch.cuda.is_available(), 'CUDA_REQUIRED'
torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(0.80,device=0)
device=torch.device('cuda:0')
free,total=torch.cuda.mem_get_info(0)
print('=== CUDA GUARD ===',flush=True)
print('GPU:',torch.cuda.get_device_name(0),flush=True)
print('FREE_VRAM_GIB:',round(free/2**30,4),flush=True)
assert free>8*2**30,'INSUFFICIENT_GPU_VRAM'
print('=== PRETRAINED MODEL ===',flush=True)
model=ThreeHybridModel.build_model(args,task)
for branch,file_name in (
    ('molecule','mol_pre_no_h_220816.pt'),
    ('pocket','pocket_pre_220816.pt'),
):
    weight=WEIGHTS/file_name
    blob=torch.load(str(weight),weights_only=True,mmap=True,map_location='cpu')
    assert isinstance(blob,dict) and isinstance(blob.get('model'),dict), 'SAFE_WEIGHT_STRUCTURE_INVALID'
    target=model.mol_model if branch=='molecule' else model.pocket_model
    state=target.state_dict()
    incoming=blob['model']
    matching={
        k:v for k,v in incoming.items()
        if k in state and torch.is_tensor(v) and v.shape==state[k].shape
    }
    assert len(state)==193 and len(matching)==193, (
        'PRETRAINED_COVERAGE_INVALID',branch,len(state),len(matching)
    )
    result=target.load_state_dict(matching,strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    print('PRETRAINED_LOAD_PASS:',branch.upper(),flush=True)
    del blob,incoming,matching,state

model.to(device).train()
criterion=ThreeHybridLoss(task).to(device).train()
print('FULL_PRETRAINED_MODEL=PASS',flush=True)


# Native loss/model/pretrained initialization inherited from K2.17.
from unicore import utils as unicore_utils

optimizer = torch.optim.Adam(
    model.parameters(), lr=1e-4, betas=(0.9, 0.999),
    eps=1e-8, weight_decay=0.0, foreach=False,
)
scaler = torch.amp.GradScaler('cuda', init_scale=4.0, growth_interval=256)

probe_names = {
    'other': 'curv',
    'molecule': 'mol_model.embed_tokens.weight',
    'pocket': 'pocket_model.embed_tokens.weight',
    'protein': 'protein_model.esm.embeddings.word_embeddings.weight',
}
parameters = dict(model.named_parameters())
assert all(name in parameters for name in probe_names.values())
initial_probes = {k: parameters[v].detach().cpu().clone() for k,v in probe_names.items()}

torch.cuda.synchronize(0)
torch.cuda.reset_peak_memory_stats(0)
baseline = torch.cuda.memory_allocated(0)
completed_updates = 0
completed_microbatches = 0
processed_ligands = 0
loss_sums = []

print('=== ONE-EPOCH TRAINING START ===', flush=True)
print('FP16_IMPL=PYTORCH_AUTOCAST_FP32_PARAMS', flush=True)
print('LR_POLICY=FIXED_1E-4_NOT_ORIGINAL_SCHEDULER', flush=True)
print('EFFECTIVE_MICROBATCH_ASSAYS=2', flush=True)
print('ACCUMULATION_STEPS=2', flush=True)
print('BASELINE_ALLOCATED_GIB:', round(baseline / 2**30, 4), flush=True)

for update_idx in range(122):
    optimizer.zero_grad(set_to_none=True)
    model.set_num_updates(update_idx)
    local_size = 0
    local_loss = 0.0
    used_ids = []
    scale_before = scaler.get_scale()
    for micro_idx in range(2):
        batch_id = execution_order[2*update_idx + micro_idx]
        used_ids.append(batch_id)
        batch = samples_for_batch(batch_id)
        count = len(batch['lig']['smi_name'])
        gpu_batch = dict(batch)
        for branch in ('pocket','lig'):
            gpu_batch[branch] = dict(batch[branch])
            gpu_batch[branch]['net_input'] = {
                name: tensor.to(device)
                for name,tensor in batch[branch]['net_input'].items()
            }
        with unicore_utils.torch_seed(1, update_idx, micro_idx, 0):
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                loss, sample_size, log_output = criterion(model, gpu_batch)
            assert loss.numel() == 1 and loss.requires_grad
            assert bool(torch.isfinite(loss).all().item()), ('NONFINITE_LOSS', update_idx, batch_id)
            assert int(sample_size) == count
            local_loss += float(loss.detach().cpu())
            local_size += int(sample_size)
            scaler.scale(loss).backward()
        completed_microbatches += 1
        del loss, log_output, gpu_batch, batch
    assert local_size > 0

    # Uni-Core single-GPU effective sample-size normalization.
    scaler.unscale_(optimizer)
    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(local_size)

    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True,
    )
    assert bool(torch.isfinite(norm).item()), ('NONFINITE_GRAD_NORM', update_idx)

    scaler.step(optimizer)
    scaler.update()
    assert scaler.get_scale() >= scale_before, ('SKIPPED_UPDATE', update_idx)
    assert optimizer.state, 'ADAM_STATE_MISSING'
    first = next(iter(optimizer.state.values()))
    step = first['step']
    step = float(step.item() if torch.is_tensor(step) else step)
    assert step == update_idx+1, ('ADAM_STEP_COUNT', step, update_idx)

    torch.cuda.synchronize(0)
    peak = torch.cuda.max_memory_allocated(0)
    assert peak < 9 * 2**30, ('VRAM_REVIEW_LIMIT', update_idx, peak / 2**30)

    completed_updates += 1
    processed_ligands += local_size
    loss_sums.append(local_loss)
    print('UPDATE_PASS:', completed_updates,
          'BATCH_IDS:', used_ids,
          'LIGANDS:', local_size,
          'LOSS_PER_LIGAND:', round(local_loss/local_size, 6),
          'GRAD_NORM:', round(float(norm.detach().cpu()), 5),
          'PEAK_GIB:', round(peak / 2**30, 4), flush=True)

assert completed_updates == 122
assert completed_microbatches == 244
assert processed_ligands == 4070

changed = {}
for group, name in probe_names.items():
    after = parameters[name].detach().cpu()
    assert bool(torch.isfinite(after).all().item())
    changed[group] = not torch.equal(initial_probes[group], after)
assert all(changed.values()), ('FINAL_PARAMETER_UPDATE_MISSING', changed)

# Full model check after final update.
for name, param in model.named_parameters():
    assert bool(torch.isfinite(param.detach()).all().item()), ('NONFINITE_FINAL_PARAMETER', name)

print('=== FULL-EPOCH COMPUTE RESULTS ===', flush=True)
print('COMPLETED_MICROBATCHES:', completed_microbatches, flush=True)
print('COMPLETED_OPTIMIZER_UPDATES:', completed_updates, flush=True)
print('TOTAL_PROCESSED_LIGANDS:', processed_ligands, flush=True)
print('ALL_FINAL_PARAMETERS_FINITE=PASS', flush=True)
print('EPOCH_AGGREGATE_TRAIN_LOSS_PER_LIGAND:', round(sum(loss_sums)/processed_ligands, 6), flush=True)
print('FINAL_PROBE_UPDATES:', changed, flush=True)
print('MAX_PEAK_ALLOCATED_GIB:', round(torch.cuda.max_memory_allocated(0)/2**30, 4), flush=True)
print('K2_18_FULL_EPOCH_COMPUTE=PASS', flush=True)


# ---------- Memory results / final integrity ----------
torch.cuda.synchronize(0)
print('=== FULL-EPOCH INTEGRITY ===', flush=True)
print('PEAK_ALLOCATED_GIB:', round(torch.cuda.max_memory_allocated(0)/2**30,4), flush=True)
print('PEAK_RESERVED_GIB:', round(torch.cuda.max_memory_reserved(0)/2**30,4), flush=True)
print('GPU_ALLOCATED_FINAL_GIB:', round(torch.cuda.memory_allocated(0)/2**30,4), flush=True)
cache_after = {str(p): sha256(p) for p in cache_paths}
assert cache_before == cache_after, 'CACHE_MUTATION_DETECTED'
print('CACHE_FILES_UNCHANGED=true', flush=True)
print('FROZEN_SOURCE_PATCHED=false', flush=True)
print('SEQUENCE_QUALITY_GATE=REVIEW_REQUIRED', flush=True)
print('NATIVE_FP16_OPTIMIZER_PARITY=NOT_ESTABLISHED', flush=True)
print('NATIVE_LR_SCHEDULE_PARITY=NOT_ESTABLISHED', flush=True)
print('OPTIMIZER_STEPS_EXECUTED=122', flush=True)


# === K2.20 POST-EPOCH SAFE CHECKPOINT ===
import os as _ck_os
import json as _ck_json
import hashlib as _ck_hashlib
from pathlib import Path as _ck_Path
from safetensors.torch import save_file as _ck_save_file, load_file as _ck_load_file

_ck_path = _ck_Path('/kaggle/working/a3-k2.20-hypseek-epoch1.safetensors')
_ck_tmp = _ck_Path('/kaggle/working/a3-k2.20-hypseek-epoch1.tmp.safetensors')
_ck_meta = _ck_Path('/kaggle/working/a3-k2.20-hypseek-epoch1.metadata.json')
assert not _ck_path.exists() and not _ck_tmp.exists() and not _ck_meta.exists(), 'CHECKPOINT_OUTPUT_EXISTS'
assert completed_updates == 122 and completed_microbatches == 244 and processed_ligands == 4070
assert all(changed.values())
assert sum(loss_sums) > 0

# Independent CPU clones break any tied storage references while preserving ALL
# model.state_dict keys, including ESM tied embedding/LM-head tensors and buffers.
_ck_state = {}
for _ck_name, _ck_tensor in model.state_dict().items():
    assert isinstance(_ck_tensor, torch.Tensor), ('NON_TENSOR_STATE', _ck_name)
    if _ck_tensor.is_floating_point() or _ck_tensor.is_complex():
        assert bool(torch.isfinite(_ck_tensor).all().item()), ('NONFINITE_STATE', _ck_name)
    _ck_copy = _ck_tensor.detach().to(device='cpu', copy=True).contiguous()
    _ck_state[_ck_name] = _ck_copy

_ck_keys = set(_ck_state)
assert _ck_keys and len(_ck_keys) == len(model.state_dict()), 'STATE_DICT_KEY_COUNT_INVALID'
_ck_total_bytes = sum(t.numel() * t.element_size() for t in _ck_state.values())
_ck_free = _ck_os.statvfs(str(_ck_path.parent)).f_bavail * _ck_os.statvfs(str(_ck_path.parent)).f_frsize
assert _ck_free >= 2 * _ck_total_bytes + 256 * 2**20, ('CHECKPOINT_DISK_GUARD', _ck_free, _ck_total_bytes)

print('=== POST-EPOCH CHECKPOINT CAPTURE ===', flush=True)
print('MODEL_STATE_TENSOR_COUNT:', len(_ck_state), flush=True)
print('EXPECTED_STATE_BYTES:', _ck_total_bytes, flush=True)
print('CHECKPOINT_DISK_FREE_GIB:', round(_ck_free/2**30,3), flush=True)

_ck_save_file(_ck_state, str(_ck_tmp), metadata={
    'format': 'pt',
    'gate': 'A3 K2.20',
    'training': 'resource-adapted 1xT4 epoch1',
    'optimizer': 'torch.Adam FP32 parameters + autocast fp16',
    'checkpoint_type': 'model_state_only_no_optimizer',
})
assert _ck_tmp.stat().st_size > 100 * 2**20, 'CHECKPOINT_FILE_TOO_SMALL'

# Strict file-level tensor equality check; not a substitute for load_model
# into a freshly constructed HypSeek instance (planned next gate).
_ck_loaded = _ck_load_file(str(_ck_tmp), device='cpu')
assert set(_ck_loaded) == _ck_keys, 'CHECKPOINT_KEY_MISMATCH'
for _ck_name, _ck_expected in _ck_state.items():
    _ck_actual = _ck_loaded[_ck_name]
    assert _ck_actual.shape == _ck_expected.shape, ('SHAPE_MISMATCH', _ck_name)
    assert _ck_actual.dtype == _ck_expected.dtype, ('DTYPE_MISMATCH', _ck_name)
    assert torch.equal(_ck_actual, _ck_expected), ('CHECKPOINT_READBACK_MISMATCH', _ck_name)

print('ALL_STATE_TENSORS_READBACK_BITWISE_EQUAL=PASS', flush=True)
del _ck_loaded, _ck_state

_ck_os.replace(_ck_tmp, _ck_path)
assert _ck_path.is_file() and not _ck_tmp.exists(), 'ATOMIC_CHECKPOINT_RENAME_FAILED'
_ck_h = _ck_hashlib.sha256()
with _ck_path.open('rb') as _ck_file:
    for _ck_chunk in iter(lambda: _ck_file.read(4 * 1024 * 1024), b''):
        _ck_h.update(_ck_chunk)
_ck_sha = _ck_h.hexdigest()

_ck_manifest = {
    'gate': 'A3 K2.20',
    'status': 'PASS_WITH_LIMITS',
    'checkpoint_type': 'model_state_only',
    'checkpoint_path': str(_ck_path),
    'checkpoint_bytes': _ck_path.stat().st_size,
    'checkpoint_sha256': _ck_sha,
    'tensor_count': len(_ck_keys),
    'epoch': 1,
    'optimizer_updates': completed_updates,
    'microbatches': completed_microbatches,
    'ligand_instances': processed_ligands,
    'training_loss_per_ligand': sum(loss_sums)/processed_ligands,
    'hypseek_commit': '65520f347ac98a2cf2d6f80c64873763211248cc',
    'unicore_commit': 'ace6fae1c8479a9751f2bb1e1d6e4047427bc134',
    'epoch_membership_sha256': 'b91cc7d434a056f6a1b73b3e44150b71f12e6e609fb633264285056199220db1',
    'batch_order_sha256': 'd9b30afc31151f6a0fa2a1aced4b526321a7bde0a9709eb39c3c88cfd84f8a35',
    'parent_k2_18_log_sha256': '9fcdf6212d33e1007e75c124081714206ec90fa75a5bbb39cb191a2480589682',
    'precision': 'FP32 parameters and FP16 autocast',
    'optimizer': 'torch.optim.Adam',
    'learning_rate': 1e-4,
    'accumulation_steps': 2,
    'microbatch_assays': 2,
    'native_fp16_optimizer_parity_established': False,
    'native_lr_schedule_parity_established': False,
    'sequence_quality_review_required': True,
    'evaluation_executed': False,
    'optimizer_state_saved': False,
    'rng_state_saved': False,
    'exact_resume_supported': False,
    'scientific_replication_claimed': False,
}
with _ck_meta.open('x', encoding='utf-8') as _ck_f:
    _ck_json.dump(_ck_manifest, _ck_f, indent=2, sort_keys=True, ensure_ascii=False)
    _ck_f.write('\n')
assert _ck_json.loads(_ck_meta.read_text(encoding='utf-8')) == _ck_manifest

print('CHECKPOINT_READBACK=PASS', flush=True)
print('CHECKPOINT_PATH:', str(_ck_path), flush=True)
print('CHECKPOINT_BYTES:', _ck_path.stat().st_size, flush=True)
print('CHECKPOINT_SHA256:', _ck_sha, flush=True)
print('CHECKPOINT_METADATA_PATH:', str(_ck_meta), flush=True)
print('CHECKPOINT_SAVED=true', flush=True)
print('K2_20_CHECKPOINT=PASS', flush=True)
print('K2_20_STATUS=PASS_WITH_LIMITS', flush=True)

'''

compile(CHILD_CODE,'<a3-k2.20-standalone-child>','exec')
assert 'RestrictedUnpickler' in CHILD_CODE
assert 'K2_20_CHECKPOINT=PASS' in CHILD_CODE
assert 'K2_18_FULL_EPOCH_COMPUTE=PASS' in CHILD_CODE
print('K2_20_R_CHILD_VALIDATION=PASS',flush=True)

# Do not allow a normal HuggingFace network fallback or unsafe torch.load.
env=os.environ.copy()
env.update({
 'PYTHONPATH':f'{O}:{U}',
 'A3_STAGE':str(S), 'A3_WEIGHTS':str(WEIGHTS),
 'HF_HOME':str(E), 'HF_HUB_CACHE':str(E/'hub'),
 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
 'TORCH_FORCE_WEIGHTS_ONLY_LOAD':'1',
 'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1',
 'CUDA_VISIBLE_DEVICES':'0','WORLD_SIZE':'1',
 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
 'WANDB_MODE':'disabled','PYTHONUNBUFFERED':'1',
})
print('=== K2.20-R TRAINING SUBPROCESS ===',flush=True)
print('LOG_FILE:',LOG,flush=True)
rc=124
recent=[]
start=time.monotonic()
with LOG.open('x',encoding='utf-8') as logfile:
    proc=subprocess.Popen([str(PY),'-s','-u','-B','-c',CHILD_CODE],
        cwd=str(W),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        text=True,bufsize=1)
    try:
        for line in proc.stdout:
            logfile.write(line)
            logfile.flush()
            msg=line.rstrip('\n')
            recent.append(msg)
            if len(recent)>45:recent.pop(0)
            if msg.startswith("['P9WGR0'"):
                print('CASF_TEST_PROTEIN_LIST=[omitted]',flush=True)
            elif msg.startswith(('===','UPDATE_PASS:','NATIVE_EPOCH_','EPOCH_','BATCH_EXECUTION_ORDER',
                 'COMPLETED_','TOTAL_PROCESSED_','ALL_FINAL_','CACHE_FILES_',
                 'CHECKPOINT_','K2_18_','K2_20_','MODEL_STATE_','EXPECTED_STATE_',
                 'ALL_STATE_','PEAK_','MAX_PEAK_','FINAL_PROBE_','TRAIN_LMDB_')) or 'Traceback' in msg:
                print(msg,flush=True)
            if time.monotonic()-start>7200:
                proc.kill()
                print('K2_20_R_WALL_TIMEOUT',flush=True)
                break
    finally:
        if proc.poll() is None:proc.kill()
        rc=proc.wait()

source_after={str(repo):git(repo,'status','--porcelain','--untracked-files=all') for repo in PINNED}
source_unchanged=source_before==source_after
log=LOG.read_text(encoding='utf-8')
required=[
 'NATIVE_EPOCH_MEMBERSHIP=PASS',
 'EPOCH_MEMBERSHIP_SHA256: b91cc7d434a056f6a1b73b3e44150b71f12e6e609fb633264285056199220db1',
 'BATCH_EXECUTION_ORDER_SHA256: d9b30afc31151f6a0fa2a1aced4b526321a7bde0a9709eb39c3c88cfd84f8a35',
 'COMPLETED_MICROBATCHES: 244',
 'COMPLETED_OPTIMIZER_UPDATES: 122',
 'TOTAL_PROCESSED_LIGANDS: 4070',
 'ALL_FINAL_PARAMETERS_FINITE=PASS',
 'CACHE_FILES_UNCHANGED=true',
 'ALL_STATE_TENSORS_READBACK_BITWISE_EQUAL=PASS',
 'CHECKPOINT_READBACK=PASS',
 'CHECKPOINT_SAVED=true',
 'K2_20_CHECKPOINT=PASS',
]
gates=all(x in log for x in required)
checkpoint_ok=False
if CKPT.is_file() and META.is_file():
    try:
        m=json.loads(META.read_text(encoding='utf-8'))
        checkpoint_ok=(m.get('checkpoint_sha256')==sha256(CKPT) and
            m.get('checkpoint_bytes')==CKPT.stat().st_size and
            m.get('optimizer_updates')==122 and
            m.get('microbatches')==244 and m.get('ligand_instances')==4070)
    except (OSError,ValueError):pass
status='PASS_WITH_LIMITS' if (rc==0 and gates and checkpoint_ok and source_unchanged) else 'BLOCKED'
print('\n=== A3 K2.20-R SUMMARY ===',flush=True)
print('EXIT_CODE:',rc,flush=True)
print('FROZEN_SOURCE_UNCHANGED:',source_unchanged,flush=True)
print('FULL_EPOCH_AND_CHECKPOINT_GATES_PASS:',gates,flush=True)
print('CHECKPOINT_SHA256_VERIFIED:',checkpoint_ok,flush=True)
print('K2_20_R_STATUS:',status,flush=True)
print('CHECKPOINT_PATH:',CKPT if CKPT.is_file() else 'NONE',flush=True)
print('METADATA_PATH:',META if META.is_file() else 'NONE',flush=True)
print('LOG_FILE:',LOG,flush=True)
print('HELD_OUT_EVALUATION_EXECUTED=false',flush=True)
if status!='PASS_WITH_LIMITS':
    print('LOG_TAIL:\n'+'\n'.join(recent),flush=True)
