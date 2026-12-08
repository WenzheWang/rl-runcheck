# Empty expert rank in a top-2 EP route

This project-owned Apache-2.0 case turns the [MindSpeed-Agent first-divergence method](https://gitcode.com/wangxiaoxin-sherie/MindSpeed-Agent/blob/ca3a671e610bc08dc749ed52c9f7ff5674106728/skills/rl-model-skills/alignment/train-inference-consistency/references/first-divergence.md) into a small, reproducible control and fault. It uses a two-rank **logical CPU replay** with six experts, three owned by each rank, and two source tokens. Scores choose two experts per token, using expert ID to break ties. The replay sends each routed value to its expert owner, computes `value * (expert_id + 1) + expert_id`, and combines weighted expert outputs back at the token's source rank.

The fixture routes both tokens to experts 0 and 1. Expert 2 receives no token, while rank 1 receives no token for **any** of its experts. Rank 1 still originates token 1 and records a dispatch row with local counts `[0, 0, 0]` in the healthy case. This distinguishes one empty expert from a wholly empty receiving rank.

## Run

Python 3.10 or later is sufficient; the example has no third-party dependencies.

```bash
python3 examples/empty-ep-rank/check.py --case pair
python3 examples/empty-ep-rank/check.py --emit-receipt fault > /tmp/empty-ep-fault.json
python3 examples/empty-ep-rank/check.py --receipt /tmp/empty-ep-fault.json
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_empty_ep_rank_case.py' -v
```

The pair prints JSON. The healthy result has `status: healthy`, `first_boundary: null`, and an explicit zero-count dispatch receipt for rank 1. The fault removes **only** rank 1's dispatch row. It reports `status: fault_observed`, `first_boundary: dispatch.rank_1_participation`, and `missing_rows: [{"stage": "dispatch", "rank": 1}]`. Both cases retain the same route, expert outputs, and combined token values. The omitted receipt identifies where evidence stops. An actual transport fault requires another observation, such as a separate collective or worker receipt.

`check.py --receipt path.json` checks a saved receipt using the same bounded schema. A receipt contains `schema`, `top_k`, `expert_owners`, `tokens`, and `rows`; rows have a `stage` and `rank` plus that stage's data. The checker rejects altered configuration, malformed, duplicate or foreign rows, altered values, and other missing stages. A missing rank 1 dispatch row is the sole supported fault. To create an input in Python, import `check.py` and serialize `make_receipt()` or `make_receipt(skip_empty_rank_dispatch=True)` as JSON.

This case establishes receipt participation and arithmetic for the stated logical route. Hardware validation must exercise the target EP kernel, topology, backward path and collectives with the same fixture route, rank mapping and per-stage receipts.

A two-rank A800 canary replayed the route through NCCL `all_to_all_single`. Rank 1 sent two assignments, received zero and completed the return combine. That canary covers the collective and split sizes. The missing dispatch receipt remains a controlled example for the checker.
