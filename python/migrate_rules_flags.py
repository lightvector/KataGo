#!/usr/bin/python3
import os
import argparse
import torch

import katago.train.load_model

description = """
Mark a training checkpoint as preferring the newer rules behaviors, by setting the corresponding keys in its model
config. A model exported from the checkpoint (export_model_pytorch.py) then declares these preferences in its model
file, and engines whose search parameters leave these behaviors at their default follow the model's declaration.

  -always-compute-pass-alive-under-suicide-rules
      sets always_compute_pass_alive_under_suicide_rules: pass-alive areas, for input features and adjudication,
      are computed as if multi-stone suicide were legal, regardless of the actual suicide rule.
  -exclude-territory-adjacent-to-atari
      sets exclude_territory_adjacent_to_atari: territory scoring with no seki tax does not count empty points
      adjacent to the owner's own chains in atari.

Only these config keys change. Weights, optimizer state, training state and the rest of the config are left as they
are, and training itself does not read these keys, so a run continues from the migrated checkpoint exactly as before.
Training saves the config it loaded, so later checkpoints of the run, forks copied from it, and exports keep the keys.

The output may be the same path as the input: it is written to a temporary file and then renamed into place.
Running it again on an already migrated checkpoint changes nothing.
"""

parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('-checkpoint', help='Checkpoint file path', required=True)
parser.add_argument('-output', help='Output checkpoint file path (may equal -checkpoint)', required=True)
parser.add_argument('-always-compute-pass-alive-under-suicide-rules', action='store_true',
                    help='Set always_compute_pass_alive_under_suicide_rules in the model config')
parser.add_argument('-exclude-territory-adjacent-to-atari', action='store_true',
                    help='Set exclude_territory_adjacent_to_atari in the model config')
args = vars(parser.parse_args())

keys_to_set = []
if args["always_compute_pass_alive_under_suicide_rules"]:
    keys_to_set.append("always_compute_pass_alive_under_suicide_rules")
if args["exclude_territory_adjacent_to_atari"]:
    keys_to_set.append("exclude_territory_adjacent_to_atari")
if not keys_to_set:
    parser.error("Specify at least one of -always-compute-pass-alive-under-suicide-rules, -exclude-territory-adjacent-to-atari")

checkpoint_path = args["checkpoint"]
output_path = args["output"]

data = katago.train.load_model.load_checkpoint(checkpoint_path)
if "config" not in data:
    raise RuntimeError(f"{checkpoint_path} has no model config to migrate")

config = data["config"]
for key in keys_to_set:
    print(f"{key}: {config.get(key)!r} -> True")
    config[key] = True

tmp_path = output_path + ".tmp"
torch.save(data, tmp_path)
os.replace(tmp_path, output_path)
print(f"Wrote {output_path}")
