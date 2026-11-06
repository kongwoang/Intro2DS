#!/usr/bin/env bash
# Actual executed commands, appended by run.py.
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git clone --no-checkout https://github.com/anjie-qiao/BindCLIP /workspace/bindclip-study/sources/BindCLIP
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git -c core.autocrlf=false checkout --detach 356ea5cedd41e04c28703a1a6ca30b3733d3af1d
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git rev-parse HEAD
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git clone --no-checkout https://github.com/dptech-corp/Uni-Core /workspace/bindclip-study/sources/Uni-Core
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git -c core.autocrlf=false checkout --detach ace6fae1c8479a9751f2bb1e1d6e4047427bc134
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git rev-parse HEAD
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git diff -- unimol/tasks/drugclip.py
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git apply --check /workspace/bindclip-runpack/changes.diff
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git apply /workspace/bindclip-runpack/changes.diff
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/tools/micromamba create -y -p /workspace/bindclip-study/env --file /workspace/bindclip-runpack/conda-linux-64.lock
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env/bin/python -c 'import importlib.util; print(importlib.util.find_spec('"'"'unicore'"'"') is not None)'
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env/bin/python -m pip install --no-deps --no-build-isolation .
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env/bin/python /workspace/bindclip-runpack/gpu_probe.py
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git rev-parse HEAD
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git rev-parse HEAD
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git diff -- unimol/tasks/drugclip.py
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/tools/micromamba create -y -p /workspace/bindclip-study/env-mkl2024 --file /workspace/bindclip-runpack/conda-linux-64.lock
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-mkl2024/bin/python -c 'import torch; print(torch.__version__); print(torch.version.cuda)'
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-mkl2024/bin/python -c 'import importlib.util; print(importlib.util.find_spec('"'"'unicore'"'"') is not None)'
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-mkl2024/bin/python -m pip install --no-deps --no-build-isolation .
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-mkl2024/bin/python -m pip check
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git rev-parse HEAD
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git rev-parse HEAD
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled git diff -- unimol/tasks/drugclip.py
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/tools/micromamba create -y -p /workspace/bindclip-study/env-depsfix --file /workspace/bindclip-runpack/conda-linux-64.lock
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip install --no-deps --no-build-isolation --require-hashes -r /workspace/bindclip-runpack/pip-tools.lock
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -c 'import torch; print(torch.__version__); print(torch.version.cuda)'
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -c 'import importlib.util; print(importlib.util.find_spec('"'"'unicore'"'"') is not None)'
cd /workspace/bindclip-study/sources/Uni-Core
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip install --no-deps --no-build-isolation .
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip check
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python /workspace/bindclip-runpack/gpu_probe.py
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m gdown 'https://drive.google.com/uc?id=1ftr3UjpjhN6ISLsFJb7-RSPOxAWbmpV2' --continue -O /workspace/bindclip-study/downloads/dude.zip
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m gdown 'https://drive.google.com/uc?id=1ApPfAx8-terj8nxrx63egiGuY8p6j_cu' --continue -O /workspace/bindclip-study/downloads/pcba.zip
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m gdown 'https://drive.google.com/uc?id=19OZAzYOFjqKy9Vi8uTV0mL69wSfls3go' --continue -O /workspace/bindclip-study/downloads/train_no_test_af.zip
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m gdown 'https://drive.google.com/uc?id=1O6FvnzDJpTC1jpdmGr64krw2it6qjOtc' --continue -O /workspace/bindclip-study/downloads/BindCLIP_hardneg.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m gdown 'https://drive.google.com/uc?id=1PUdD7GnN0aFX8TGetwR2bbWAfGvr7pno' --continue -O /workspace/bindclip-study/downloads/train_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m gdown 'https://drive.google.com/uc?id=1jlN4LWtOIIrMqqo2aJPJz0knsdWF3nmq' --continue -O /workspace/bindclip-study/downloads/valid_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled curl --fail --location --retry 3 --continue-at - --output /workspace/bindclip-study/downloads/mol_pre_no_h_220816.pt https://huggingface.co/dptech/Uni-Mol-Models/resolve/9f19c45c718192888a1c8a1c905f69f0755ea502/mol_pre_no_h_220816.pt
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled curl --fail --location --retry 3 --continue-at - --output /workspace/bindclip-study/downloads/pocket_pre_220816.pt https://huggingface.co/dptech/Uni-Mol-Models/resolve/9f19c45c718192888a1c8a1c905f69f0755ea502/pocket_pre_220816.pt
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z l -slt /workspace/bindclip-study/downloads/BindCLIP_hardneg.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z t /workspace/bindclip-study/downloads/BindCLIP_hardneg.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z x -y -o/workspace/bindclip-study/extracted/BindCLIP_hardneg /workspace/bindclip-study/downloads/BindCLIP_hardneg.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z l -slt /workspace/bindclip-study/downloads/train_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z t /workspace/bindclip-study/downloads/train_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z x -y -o/workspace/bindclip-study/extracted/train_with_hardneg_by_unimol /workspace/bindclip-study/downloads/train_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z l -slt /workspace/bindclip-study/downloads/valid_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z t /workspace/bindclip-study/downloads/valid_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/7z x -y -o/workspace/bindclip-study/extracted/valid_with_hardneg_by_unimol /workspace/bindclip-study/downloads/valid_with_hardneg_by_unimol.7z
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python /workspace/bindclip-runpack/study/tools/apply_variant.py --check-source /workspace/bindclip-runpack/study/splits/specs/bindclip_unimol_ligandish/bindclip_unimol_ligandish.json.gz /workspace/bindclip-study/data/training/train_with_hard_from_unimol.lmdb
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python /workspace/bindclip-runpack/gpu_probe.py
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python /workspace/bindclip-runpack/study/tools/apply_variant.py --check-source /workspace/bindclip-runpack/study/splits/specs/bindclip_unimol_ligandish/bindclip_unimol_ligandish.json.gz /workspace/bindclip-study/data/training/train_with_hard_from_unimol.lmdb
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study/profile-views/DUDE
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled BINDCLIP_TARGET_DIR=/workspace/bindclip-study/out/submissions/05-bindclip/A2_reproduce/profile-DUDE/targets /workspace/bindclip-study/env-depsfix/bin/python unimol/test.py --user-dir ./unimol /workspace/bindclip-study/data/training --valid-subset test --results-path /workspace/bindclip-study/out/upstream-test --num-workers 0 --ddp-backend c10d --batch-size 8 --task drugclip --loss in_batch_softmax --arch drugclip --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --seed 42 --path /workspace/bindclip-study/data/pretrained/BindCLIP_hardneg.pt --log-interval 100 --log-format simple --max-pocket-atoms 511 --test-task DUDE
cd /workspace/bindclip-study/profile-views/PCBA
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled BINDCLIP_TARGET_DIR=/workspace/bindclip-study/out/submissions/05-bindclip/A2_reproduce/profile-PCBA/targets /workspace/bindclip-study/env-depsfix/bin/python unimol/test.py --user-dir ./unimol /workspace/bindclip-study/data/training --valid-subset test --results-path /workspace/bindclip-study/out/upstream-test --num-workers 0 --ddp-backend c10d --batch-size 8 --task drugclip --loss in_batch_softmax --arch drugclip --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --seed 42 --path /workspace/bindclip-study/data/pretrained/BindCLIP_hardneg.pt --log-interval 100 --log-format simple --max-pocket-atoms 511 --test-task PCBA
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled BINDCLIP_TARGET_DIR=/workspace/bindclip-study/out/submissions/05-bindclip/A2_reproduce/full-DUDE/targets /workspace/bindclip-study/env-depsfix/bin/python unimol/test.py --user-dir ./unimol /workspace/bindclip-study/data/training --valid-subset test --results-path /workspace/bindclip-study/out/upstream-test --num-workers 0 --ddp-backend c10d --batch-size 8 --task drugclip --loss in_batch_softmax --arch drugclip --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --seed 42 --path /workspace/bindclip-study/data/pretrained/BindCLIP_hardneg.pt --log-interval 100 --log-format simple --max-pocket-atoms 511 --test-task DUDE
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled BINDCLIP_TARGET_DIR=/workspace/bindclip-study/out/submissions/05-bindclip/A2_reproduce/full-PCBA/targets /workspace/bindclip-study/env-depsfix/bin/python unimol/test.py --user-dir ./unimol /workspace/bindclip-study/data/training --valid-subset test --results-path /workspace/bindclip-study/out/upstream-test --num-workers 0 --ddp-backend c10d --batch-size 8 --task drugclip --loss in_batch_softmax --arch drugclip --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --seed 42 --path /workspace/bindclip-study/data/pretrained/BindCLIP_hardneg.pt --log-interval 100 --log-format simple --max-pocket-atoms 511 --test-task PCBA
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python -m pip freeze --all
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/unicore-train /workspace/bindclip-study/data/smoke --user-dir ./unimol --train-subset train --valid-subset valid --num-workers 0 --ddp-backend c10d --task drugclip --loss in_batch_softmax_hinge --arch drugclip --max-pocket-atoms 256 --optimizer adam --adam-betas '(0.9, 0.999)' --adam-eps 1e-8 --clip-norm 1.0 --lr-scheduler polynomial_decay --lr 1e-3 --warmup-ratio 0.06 --max-epoch 1 --batch-size 48 --batch-size-valid 64 --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --update-freq 4 --seed 42 --tensorboard-logdir /workspace/bindclip-study/checkpoints/A3_smoke/tensorboard --log-interval 100 --log-format json --validate-interval 1 --best-checkpoint-metric valid_bedroc --patience 2000 --all-gather-list-size 2048000 --save-dir /workspace/bindclip-study/checkpoints/A3_smoke --tmp-save-dir /workspace/bindclip-study/checkpoints/A3_smoke/tmp --keep-last-epochs 5 --find-unused-parameters --maximize-best-checkpoint-metric --finetune-pocket-model /workspace/bindclip-study/data/pretrained/pocket_pre_220816.pt --finetune-mol-model /workspace/bindclip-study/data/pretrained/mol_pre_no_h_220816.pt
cd /workspace/bindclip-study/sources/BindCLIP
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python /workspace/bindclip-runpack/reload_checkpoint.py /workspace/bindclip-study/checkpoints/A3_smoke/checkpoint_last.pt /workspace/bindclip-study/data/smoke
cd /workspace/bindclip-study
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=disabled /workspace/bindclip-study/env-depsfix/bin/python /workspace/bindclip-runpack/study/scripts/validate_submission.py /workspace/bindclip-study/out/submissions/05-bindclip
