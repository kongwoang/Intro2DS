"""Prove that the saved smoke model reloads, including its complete model state."""
import argparse
import json
from pathlib import Path
import torch
from unicore import checkpoint_utils, tasks
import unimol

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", type=Path)
parser.add_argument("data", type=Path)
options = parser.parse_args()
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
state = checkpoint_utils.load_checkpoint_to_cpu(str(options.checkpoint))
args = state["args"]
args.data = str(options.data)
args.finetune_mol_model = None
args.finetune_pocket_model = None
task = tasks.setup_task(args)
model = task.build_model(args)
model.load_state_dict(state["model"], strict=True)
model.cuda().eval()
torch.cuda.synchronize()
print(json.dumps({"checkpoint_reloaded": True, "parameters": sum(p.numel() for p in model.parameters()),
                  "epoch": state.get("extra_state", {}).get("train_iterator", {}).get("epoch")}))
