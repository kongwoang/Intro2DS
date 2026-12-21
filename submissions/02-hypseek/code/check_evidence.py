"""Read-only audit of the exported evidence. Optional original F4 ZIP as argument."""
import csv
import hashlib
import io
import json
import statistics
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
a = root / 'A2_reproduce'
b = root / 'A3_smoke'


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def rows(name):
    with (a / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def sha(data):
    return hashlib.sha256(data).hexdigest()


frozen = sha((root / 'code/frozen.sha256').read_bytes())
for stage in (root / 'A1_env', a, b):
    check(read(stage / 'summary.json')['code']['frozen_sha256_file'] == frozen, stage)
summary = read(a / 'summary.json')
metrics = 'auroc bedroc ef_0.005 ef_0.01 ef_0.02 ef_0.05'.split()
data = {}
expected = [('DUDE', 102, 1433536), ('DEKOIS', 81, 100342), ('PCBA', 15, 2807612)]
check(len(summary['results']) == 3, 'benchmark count')
for result, (key, count, total) in zip(summary['results'], expected):
    table = rows('per_target_' + key + '.csv')
    data[key] = {r['target_id']: r for r in table}
    check(len(table) == len(data[key]) == result['n_targets'] == count, key)
    check(sum(int(r['n_total']) for r in table) == total, key)
    for m in metrics:
        mean = statistics.fmean(float(r[m]) for r in table)
        check(abs(mean - result['metrics'][m]) < 1e-12, (key, m))
    ref = result['published_reference']
    check(bool(ref.get('gate')) == (key == 'DUDE'), 'gate')
    if key != 'DEKOIS':
        m, value = ('ef_0.01', 51.44) if key == 'DUDE' else ('bedroc', 0.1196)
        check(ref['metric'] == m and ref['value'] == value, 'Table 1')
        gap = abs(result['metrics'][m] - value) * 100 / value
        check(abs(gap - ref['relative_gap_pct']) < 1e-9, 'gap')
        if key == 'DUDE':
            check(gap <= 10, 'gate failed')
        print(key, m, 'relative gap %', gap)
    print(key, count, 'targets', total, 'records')

intervals = rows('recorded_intervals.csv')
covered = [(r['dataset'], t) for r in intervals for t in r['targets'].split()]
all_ids = {(k, t) for k in data for t in data[k]}
check(len(covered) == len(set(covered)) == 190 and set(covered) <= all_ids, 'coverage')
hours = sum(float(r['seconds']) for r in intervals) / 3600
check(abs(hours - summary['run']['historical_partial_cost']['wall_clock_hours']) < 1e-9, 'partial hours')
print('PARTIAL hours', hours, 'missing', sorted(all_ids - set(covered)))
events = rows('historical_dude_70_targets.csv')
session = read(a / 'historical_dude_70_summary.json')
done = {r['stage'] for r in events[6:]}
dude = data['DUDE']
check(len(events) == 76 and len(done) == 70 and done <= dude.keys(), 'F4 IDs')
check(all(r['exit_code'] == '0' for r in events), 'F4 exits')
check(all(0 <= float(r['max_abs_metric_delta']) < 1.5e-14 for r in events[6:]), 'F4 deltas')
if len(sys.argv) > 1:
    archive = Path(sys.argv[1])
    check(sha(archive.read_bytes()) == session['archive_sha256'], 'F4 SHA256')
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('checksums.json'))
        check(len(z.namelist()) == len(set(z.namelist())) == len(manifest)+1, 'ZIP entries')
        for name, digest in manifest.items():
            check(sha(z.read(name)) == digest, name)
        repeat = list(csv.DictReader(io.StringIO(z.read('per_target_DUDE.csv').decode())))
        check(len(repeat) == 70 and {r['target_id'] for r in repeat} == done, 'ZIP IDs')
        for r in repeat:
            old = dude[r['target_id']]
            for field in metrics + ['n_total', 'n_actives']:
                check(abs(float(old[field])-float(r[field])) < 1.5e-14, field)
        print('F4 ZIP verified', len(manifest), 'hashes and 420 metric comparisons')
meta = read(b / 'epoch1_metadata.json')
check(meta['epoch'] == 1 and meta['checkpoint_sha256'] == read(b / 'summary.json')['run']['checkpoint_sha256']
      == (b / 'checkpoint_sha256.txt').read_text().split()[0], 'A3 metadata')
check('K2_21_A_STATUS=PASS_STRICT_RELOAD_AND_FORWARD' in
      (b / 'strict_reload_notebook_output.txt').read_text(encoding='utf-8'), 'reload record')
from check_final_runs import audit as audit_final
final,_ = audit_final()
check(final == read(a / 'final_run_summary.json'), 'final run summary')
for field in ('wall_clock_hours','gpu_hours'):
    check(abs(final[field]-summary['run'][field]) < 1e-10, field)
print('OFFLINE_CHECK=PASS. Final repeat 198/198; A3 metadata and reload log only.')
