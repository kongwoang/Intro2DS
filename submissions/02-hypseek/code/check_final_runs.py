"""Offline audit of the four selected successful A2 sessions."""
import csv
import hashlib
import io
import json
import math
import shlex
import statistics
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'A2_reproduce'
D = A / 'final_runs'
CK = 'd66859cd964e370df01d77697d517b7a5e52dbf821236a25622f326417c419d4'
METRICS = 'auroc bedroc ef_0.005 ef_0.01 ef_0.02 ef_0.05'.split()
SPECS = [
    ('F87', 'dude_remeasurement_70_targets.zip', 'DUDE', 70, ''),
    ('F83', 'dude_remaining_32_targets.zip', 'DUDE', 32, ''),
    ('F85', 'dekois_81_targets.zip', 'DEKOIS', 81, 'F85/'),
    ('F861', 'lit_pcba_15_targets.zip', 'PCBA', 15, 'F86/'),
]

def check(ok, label):
    if not ok:
        raise ValueError(label)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))

def audit():
    cpu_raw = (D/'input_fingerprints.json').read_bytes()
    cpu = json.loads(cpu_raw)
    check(cpu['preflight_pass'] and cpu['checkpoint']=='MATCH', 'CPU preflight')
    ref = {key: {r['target_id']: r for r in rows((A/f'per_target_{key}.csv').read_bytes())}
           for key in ('DUDE','DEKOIS','PCBA')}
    check([len(ref[k]) for k in ref]==[102,81,15], 'reference size')
    seen = set()
    sessions = []
    comparisons = []
    for label, filename, key, n, prefix in SPECS:
        raw = (D/filename).read_bytes()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            def j(name):
                return json.loads(z.read(name))
            sums = j(prefix+'checksums.json')
            check(len(z.namelist())==len(sums)+1 and set(z.namelist())==set(sums)|{prefix+'checksums.json'}, label+' archive members')
            check(z.testzip() is None and all(sha(z.read(k))==v for k,v in sums.items()), label+' integrity')
            info = j(prefix+'scope.json')
            commands = [json.loads(l) for l in z.read(prefix+'commands.jsonl').splitlines()]
            check(all(c['exit']==0 for c in commands), label+' commands')
            prev=info['start']
            for c in commands:
                check(prev<=c['start']<=c['end']<=info['end'] and c['seconds']>=0, (label,c['argv']))
                prev=c['end']
            if key=='DUDE':
                check(info['status'] in ('REMEASUREMENT_70_VERIFIED','FOLLOWUP_32_VERIFIED'),label+' status')
                check(info['f8_input_sha256']==sha(cpu_raw),label+' CPU hash')
                check(j('staged_lmdb_sha256.json')==cpu['benchmarks'][key]['input_hashes'],label+' LMDB')
                check(z.read('frozen.sha256')==(ROOT/'code/frozen.sha256').read_bytes(),label+' frozen')
                check(len(j('source_check.json'))==52,label+' source')
                ts=j('order.json')
                order=sorted(ref[key],key=lambda t:(int(ref[key][t]['n_total']),t))
                check(ts==(order[:70] if label=='F87' else order[70:]),label+' plan')
                check([c['stage'] for c in commands[6:]]==ts and len(commands)==n+6,label+' launch order')
                shell=z.read('run.sh').decode().splitlines()[3:]
                for i,c in enumerate(commands):
                    check(sha(z.read(c['stage']+'.log'))==c['log_sha256'],label+' log')
                    check(shlex.split(shell[2*i])==['cd',c['cwd']] and shlex.split(shell[2*i+1])==['env','-u','PYTHONOPTIMIZE']+[k+'='+v for k,v in c['env'].items()]+c['argv'],label+' exact command')
                def records():
                    for t in ts:
                        a=j(t+'.json');m=a['results']
                        check(a['target']==t and a['status']=='PASS_SINGLE_TARGET' and a['checkpoint_sha256']==CK and a['dude_index_sha256']==cpu['benchmarks'][key]['index_sha256'],t)
                        check(a['cli']['num_workers']==8,t+' worker count')
                        yield t,m['n_ligands'],m['positive_labels'],[m['auc'],m['bedroc_alpha80_5']]+[m['ef'][k[3:]] for k in METRICS[2:]]
                wall=info['measured_wall_hours']
                gpu=info['attached']
                worker=sum(c['seconds'] for c in commands[6:])
                check(abs(worker-info['worker_command_seconds'])<1e-6,label+' worker')
            elif key=='DEKOIS':
                check(info['status']=='VERIFIED_81' and info['reports']==81,label+' status')
                check(j('F85/inputs.json')['input_hashes']==cpu['benchmarks'][key]['input_hashes'],label+' LMDB')
                runtime='a242_gpu_runtime/'
                summary=j(runtime+'a242_d4d7_F85_summary.json')
                ts=summary['new_targets']
                check(len(ts)==81 and not summary['skipped_verified_targets'],label+' target coverage')
                check(sha(z.read(runtime+'a242_d4d7_runner.py'))=='0e20798acb6119e106a182140fa45e34160ed0bd5dd70fabb3361978045facba',label+' runner')
                check(j(runtime+'a242_d4d5g_gpu_readiness.json')['checkpoint_sha256']==CK,label+' checkpoint')
                def records():
                    for t in ts:
                        p=runtime+'d4d7_dekois_81/'+t+'/target_report.json'
                        a=j(p);m=a['metrics']
                        check(sha(z.read(p))==summary['target_reports'][t] and a['gate']=='PASS' and a['target']==t,t)
                        if t=='cdk2':check(a['replay_control']['bitwise_scores_equal'],t+' replay')
                        yield t,a['ligand_count'],a['active_count'],[m['auc'],m['bedroc_80_5']]+[m['ef'][k[3:]] for k in METRICS[2:]]
                wall=info['wall_hours'];gpu=info['attached'];worker=info['worker_seconds']
                check(len(commands)==3 and abs(worker-commands[-1]['seconds'])<1e-6,label+' commands')
            else:
                ts=info['verified']
                check(info['status']=='VERIFIED_15' and not info['fasta_hash_changes_vs_available_history'],label+' status')
                check(j('F86/inputs.json')['input_hashes']==cpu['benchmarks'][key]['input_hashes'],label+' LMDB')
                p='F86_batch/plan.json';plan=j(p)
                check(plan['workers']==0 and plan['checkpoint_sha256']==CK and set(plan['remaining'])==set(ts),label+' plan')
                def records():
                    for t in ts:
                        p='F86_batch/completed/'+t+'/'
                        a=j(p+'audit.json');b=j(p+'inference_report.json');m=a['row']
                        check(a['status']=='PASS' and a['target']==b['target']==t and a['plan_sha256']==sha(z.read('F86_batch/plan.json')) and a['inference_report_sha256']==sha(z.read(p+'inference_report.json')) and b['num_workers']==0 and a['checkpoint_sha256']==CK,t)
                        check(a['score_max_abs_diff']<=1e-6 and a['frozen_metric_match'],t+' audit')
                        yield t,m['n_ligands'],m['n_actives'],[m['auc'],m['bedroc']]+[m[k] for k in METRICS[2:]]
                wall=info['elapsed_s']/3600;gpu=len(info['gpu']);worker=sum(c['seconds'] for c in commands if 'infer' in c['argv'])
                check(len(commands)==33,label+' commands')
                check([(c['argv'][4],c['argv'][6]) for c in commands[3:]]==[(step,t) for t in ts for step in ('infer','audit')],label+' order')
            check(len(ts)==len(set(ts))==n,label+' targets')
            count=0
            for t,total,active,v in records():
                check((key,t) not in seen and t in ref[key],t+' unique')
                seen.add((key,t));r=ref[key][t]
                check((int(total),int(active))==(int(r['n_total']),int(r['n_actives'])),t+' counts')
                delta=max(abs(float(a)-float(r[k])) for a,k in zip(v,METRICS))
                check(delta<=1e-12 and all(math.isfinite(float(x)) for x in v),t+' metrics')
                comparisons.append(dict(session=label,benchmark=key,target_id=t,n_total=int(total),n_actives=int(active),**dict(zip(METRICS,map(float,v))),max_abs_delta=delta))
                count+=1
            check(count==n and gpu==2 and abs((datetime.fromisoformat(info['end'])-datetime.fromisoformat(info['start'])).total_seconds()/3600-wall)<1e-5,label+' scope')
            check(abs(wall*gpu-info['attached_hours_proxy'])<1e-9,label+' proxy')
            sessions.append(dict(session=label,benchmark=key,targets=n,archive=filename,archive_sha256=sha(raw),hashes=len(sums),commands=len(commands),wall_clock_hours=wall,attached_gpu_hours_proxy=wall*gpu,worker_command_seconds=worker))
    check(seen=={(k,t) for k in ref for t in ref[k]},'coverage')
    result=dict(sessions=sessions,targets=len(seen),ligand_records=sum(x['n_total'] for x in comparisons),metric_comparisons=6*len(seen),max_abs_delta=max(x['max_abs_delta'] for x in comparisons),wall_clock_hours=sum(s['wall_clock_hours'] for s in sessions),gpu_hours=sum(s['attached_gpu_hours_proxy'] for s in sessions))
    return result,comparisons

if __name__=='__main__':
    result,comparison=audit()
    if sys.argv[1:]==['--export']:
        (A/'final_run_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        with (A/'final_run_comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(comparison[0]),lineterminator='\n');w.writeheader();w.writerows(comparison)
    else:
        check(result==json.loads((A/'final_run_summary.json').read_bytes()),'final summary')
        s=json.loads((A/'summary.json').read_bytes())
        for k in ('wall_clock_hours','gpu_hours'):check(abs(s['run'][k]-result[k])<1e-10,k)
    print('FINAL_RUN_AUDIT=PASS',result['targets'],result['metric_comparisons'],result['wall_clock_hours'],result['gpu_hours'])
