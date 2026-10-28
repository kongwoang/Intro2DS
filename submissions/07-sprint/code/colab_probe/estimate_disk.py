import glob, os, shutil
import numpy as np

d = 'data/MERGED/huge_data'
GB = 1e9
smi = np.load(f'{d}/id_to_smiles.npy', allow_pickle=True).item()
sap = np.load(f'{d}/id_to_saprot_sequence.npy', allow_pickle=True).item()
kept = [v for v in sap.values() if not any(c.isdigit() for c in v)]

def n_tokens(seq, max_len=1024):
    # mirrors SaProtFeaturizer.prepare_string, then one embedding per residue
    if seq.isupper() and '#' not in seq:
        seq = '#'.join(seq) + '#'
    if len(seq) > max_len - 2:
        seq = seq[: max_len * 2 - 2]
    return len(seq) // 2

tok = [n_tokens(v) for v in kept]
n_pcba = 0
for t in glob.glob('data/lit_pcba/*'):
    if os.path.isdir(t):
        for f in ('actives.smi', 'inactives.smi'):
            n_pcba += sum(1 for _ in open(f'{t}/{f}'))

drug_gb = len(smi) * 2048 * 4 / GB
prot_gb = sum(tok) * 1280 * 4 / GB
pcba_gb = n_pcba * 2048 * 4 / GB
saprot_w = 2.6
free_gb = shutil.disk_usage('/content').free / GB
print(f'MERGED SMILES               : {len(smi):,}')
print(f'MERGED proteins kept         : {len(kept):,} of {len(sap):,}  (residues {sum(tok):,}, max {max(tok)}, mean {np.mean(tok):.0f})')
print(f'LIT-PCBA molecules (lines)   : {n_pcba:,}')
print(f'Morgan LMDB, MERGED          : {drug_gb:6.1f} GB')
print(f'SaProt LMDB, MERGED          : {prot_gb:6.1f} GB')
print(f'Morgan LMDBs, LIT-PCBA       : {pcba_gb:6.1f} GB')
print(f'SaProt weights               : {saprot_w:6.1f} GB')
need = drug_gb + prot_gb + pcba_gb + saprot_w
print(f'TOTAL needed (raw payload)   : {need:6.1f} GB')
print(f'free on /content now         : {free_gb:6.1f} GB')
print('FITS' if need < free_gb * 0.9 else 'DOES NOT FIT')
