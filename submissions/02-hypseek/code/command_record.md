# Historical command extracts

Zero-based cell numbers. Extracts preserve the saved Python or IPython calls in notebook order. They depend on surrounding notebook state. The complete session history, including the exact PCBA invocation sequence, was not retained. Do not execute this file.

## DUD-E · A235

Cell 135 · 2026-10-26T14:39:38.484369Z

```python
subprocess.run(
    [sys.executable, "-B", str(RUNNER), "--run-target", "inha"],
    check=True,
)
```

Cell 140 · 2026-10-26T15:22:19.699352Z

```python
subprocess.run(
    [
        sys.executable,
        "-B",
        str(RUNNER),
        "--run-target",
        "urok",
    ],
    check=True,
)
```

Cell 163 · 2026-10-26T19:03:18.637697Z

```python
subprocess.run(
    [sys.executable, "-B", str(RUNNER), "--run-target", "fnta"],
    check=True,
)
```

Cell 166 · 2026-10-26T19:25:29.404027Z

```python
subprocess.run(
    [
        sys.executable,
        "-B",
        str(RUNNER),
        "--run-next", "1",
    ],
    check=True,
)
```

Cell 168 · 2026-10-26T19:31:06.851185Z

```python
subprocess.run(
    [
        sys.executable,
        "-B",
        str(RUNNER),
        "--run-next",
        "4",
    ],
    check=True,
)
```

Cell 171 · 2026-10-26T19:46:01.616617Z

```python
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNNER),
            "--run-target",
            target,
        ],
        check=True,
    )
```

MK01 · earlier launch identified by ledger entry `mk01_20261027T052006026619Z_end.json`.
Cell 190 reports exit 0 and a duration of 45.00571232399989 seconds.
Cell 192 verifies the launch. The ledger records 45.005712 seconds once.
The original launch command is unconfirmed.

Cell 189 · 2026-10-27T05:27:38.538612Z · **Source only. The attempt failed before launch.**

The archived traceback stops at the assertion that the plan contained 12 completed
targets. The command definition below follows that assertion. This cell cannot
establish the command or start time of the earlier successful launch.

```python
command = [
    str(PY),
    "-u",
    "-B",
    str(RUNNER),
    "--run-target",
    TARGET,
]
```

Cell 199 · 2026-10-27T06:21:40.7763Z · **Launch observed. End time missing.**

The archived stream reaches target 45 of 89. The 89 individual launcher records
supply the durations. The cell's start time alone cannot establish total runtime.

```python
%run /kaggle/working/a241_r9_full_dude_orchestrator_ready.py
```

## DEKOIS · A242

Saved notebook SHA-256 `b785355f7a4cf224f8148904c6a10e568d33145b331aff351161c636842a3c26`.

Cell 10 · 2026-10-27T17:09:36.232994Z · **Source only. This attempt stopped before launch.**

The saved traceback shows that the assertion checking for an existing phase log
failed before Python reached the call below. This timestamp belongs to the failed
attempt. The successful smoke04 invocation time remains unknown.

```python
    process = subprocess.Popen(
        [sys.executable, "-u", str(RUNNER)],
        cwd=str(RUN),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
```

Cell 11 · 2026-10-27T17:13:20.771149Z · **Inspection only.**

The output records four completed targets and zero new targets. The smoke04 log
identifies the same summary as the archive (SHA-256
`84348fcabeecf65ac300cca9d10efca3ad3e36be897a4d9c299c5ed9a247eb35`).
Neither inspection time nor the gap between notebook cells measures these four evaluations.

Cell 12 · 2026-10-27T17:17:30.044409Z · **77 new targets.**

The notebook output and phase log identify the archived remaining77_run01 summary
(SHA-256 `1becc0f6e3f77987a7244393852c7d4da11f9de4a639108303b5673870312270`).
The corresponding cell interval is already included once in recorded_intervals.csv.

```python
        proc = subprocess.Popen(
            [sys.executable, "-u", str(RUNNER)],
            cwd=str(RUN),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
```

## LIT-PCBA · A243

See [additional_provenance.md](additional_provenance.md) for the saved batch calls.
The TP53 report and the three-target screening manifest identify the earlier runs.
Neither establishes the original command sequence or elapsed time for those four targets.
The CDK2 and PPARG session files under DUDE refer to a different benchmark.

| Evidence | SHA-256 |
|---|---|
| r7g7/tp53_screening_report.json | `8f6dabea07daabd70cc789174b41c80b09ea274e34b1ba8e5fadaf6f9d50e597` |
| r7g9/screening_manifest.json | `8c3212e36c1e773d11d57deb51e59d2ad6c79c20393d8737a5d887f899c27fab` |
