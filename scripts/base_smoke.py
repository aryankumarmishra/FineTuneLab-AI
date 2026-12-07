import argparse
import json
from inference.model import Engine, DEFAULT

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT)
args = p.parse_args()
engine = Engine(args.model)
for event in engine.generate(
    "What does len([1, 2]) return? Answer with the number only.", "base", 0, 8
):
    print(json.dumps(event), flush=True)
