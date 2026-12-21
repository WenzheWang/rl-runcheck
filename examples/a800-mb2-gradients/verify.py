"""Replay the archived 5390 receipt and check the six diagnostic rejections."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


CASE = Path(__file__).resolve().parent


def verify():
    receipt = CASE / "receipt.json"
    command = [sys.executable, "-I", str(CASE / "summarize.py")]
    positive = subprocess.run([*command, str(receipt)], capture_output=True, text=True)
    if positive.returncode != 0:
        raise RuntimeError(f"5390 witness replay failed: {positive.stderr.strip()}")
    result = json.loads(positive.stdout)["full_5390_witness"]
    comparisons = result["controlled_comparisons"]
    if (
        result["native"]["cut_endpoints"]["retained"] != 11
        or result["native"]["byte_witness"]["dq_only_confirmed"] != 7
        or result["qualifying_native_updates"] != 5
        or result["verified_tensor_reads"] != 78
        or result["fixed_token_positions"] != 16
        or [(row["arms"], row["differing_tokens"], row["max_abs"]) for row in comparisons] != [
            (["a1", "a2"], 11, 0.055935800075531006),
            (["a1", "b"], 11, 0.05191302299499512),
            (["a2", "b"], 11, 0.05570423603057861),
        ]
        or result["ab_above_aa"] != 0
        or result["recovery_hard_gate"] != "structural_only"
    ):
        raise RuntimeError("5390 witness replay disagrees with the audited reference")

    base = json.loads(receipt.read_text(encoding="utf-8"))
    rejected = []
    with TemporaryDirectory(prefix="runcheck-5390-") as temp:
        def reject(name, reason, edit):
            document = deepcopy(base)
            edit(document["full_5390_witness"])
            candidate = Path(temp) / f"{name}.json"
            candidate.write_text(json.dumps(document), encoding="utf-8")
            trial = subprocess.run([*command, str(candidate)], capture_output=True, text=True)
            if trial.returncode != 2 or reason not in trial.stderr:
                raise RuntimeError(f"{name}: unexpected rejection ({trial.returncode}): {trial.stderr.strip()}")
            rejected.append(name)

        reject("missing-native-dk", "byte witness is incomplete",
               lambda item: item["native"]["witness"]["w01"]["tensors"].pop("5390.dK"))
        reject("changed-delayed-bytes", "not bound to the same execution",
               lambda item: item["native"]["witness"]["w01"]["tensors"]["5390.dQ"].__setitem__(1, 999))
        reject("wrong-consumer", "did not read the witnessed dQ",
               lambda item: item["native"]["witness"]["w01"]["tensors"]["5425.dQ"].__setitem__(
                   slice(0, 2), [999, 999]))
        reject("defined-dbias", "gradient mask must certify",
               lambda item: item["native"]["witness"]["w01"]["gradient_mask"].__setitem__(3, True))
        reject("reused-worker", "reused a worker",
               lambda item: item["controlled"]["arms"]["b"].__setitem__(
                   "processes", item["controlled"]["arms"]["a1"]["processes"]))
        reject("changed-score-total", "disagree with the independent audit",
               lambda item: item["controlled"]["reported_maxima"].__setitem__(0, 0.0))
    return {"positive": result, "rejected": rejected}


if __name__ == "__main__":
    print(json.dumps(verify(), allow_nan=False, indent=2))
