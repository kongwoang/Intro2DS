# Checkpoint A · Additional provenance

## DEKOIS

The two original phase logs contain 81 distinct successful target entries. The first log confirms the four initial evaluations but gives no elapsed seconds. Cell 11 of the saved A242 notebook reads the old log. Its inspection interval cannot be assigned to those evaluations. Cell 12 contains the remaining 77 evaluations. Its duration already appears once in recorded_intervals.csv.

| Phase log | Targets | SHA-256 |
|---|---:|---|
| a242_d4d7_smoke04.log | 4 | 79394d8f173d454304b1e144619c9cbf871ec9595fb449c6d025a4b402c2beae |
| a242_d4d7_remaining77_run01.log | 77 | c5de1aa9f6b28fd1ed90f1d3169a95e1395ca0df3f20410d46875d743f98284c |

## LIT-PCBA

The R7g12 notebook embeds a controller byte-identical to the archived R7g13/code/A243_R7g12_batch.py (SHA-256 `b7097c1a19a21cc7aa55883d1753c07ea827229f59adf3cb1b8ce1153ce6ceef`). The following calls are copied from saved cells 4, 6 and 8 in source order. This copy has no execution timestamps. It documents intended invocation for the final ten targets, without establishing a complete command transcript or runtime. It cannot fill the missing TP53, ESR1_ant, ESR1_ago and PPARG times.

```python
import subprocess, sys
controller = "/kaggle/working/A243_R7g12_batch.py"
subprocess.run([sys.executable, "-u", controller, "preflight"], check=True)
```

```python
import subprocess, sys
controller = "/kaggle/working/A243_R7g12_batch.py"
subprocess.run([sys.executable, "-u", controller, "batch"], check=True)
```

```python
import subprocess, sys
controller = "/kaggle/working/A243_R7g12_batch.py"
subprocess.run([sys.executable, "-u", controller, "finalize"], check=True)
```
