# A Kimi K3 KDA convolution can retain old derived weights

The source weight can match the new version while a KDA convolution still reads a packed tensor derived from the old version. A source-weight checksum alone cannot establish what the convolution consumed.

## Device observation

This component test ran on 2026-12-11 on one Ascend 950DT using the installed vLLM-Ascend Kimi K3 KDA packing implementation and its native causal convolution. It used generated weights and an eight-token input with 384 channels. The source convolution weights were FP32 with shape `[384, 1, 4]`. The derived buffer was BF16 with shape `[4, 384]`.

| Observation | Source weight | Derived buffer | Native convolution output |
| --- | --- | --- | --- |
| Baseline A | A | Packed from A | Matches A |
| Independent cold B | B | Packed from B | Matches B |
| Copy B and omit repacking | B | Still packed from A | Matches A exactly |
| Repack after copying B | B | Packed from B | Matches cold B exactly |

With the stale packed buffer, the maximum absolute output difference from cold B was **5.7734375** for this fixed input. The repair preserved the derived buffer's device address. This value measures the component's convolution output on generated tensors.

The test used torch-npu `2.10.0.post7`. The installed `vllm_ascend/ops/kimi_kda.py` had SHA-256 `36689e6e8d6069fa59fa16f43fbdbd3a08d527b992b7c8cb6fb89de2e3a43ef0`. For the controlled inputs, A contained repeating values from `(arange(384 * 4) % 11 - 5) / 32` and B added 0.25 to each value. The fixed input used `arange(8 * 384) % 7 + 1`, reshaped to `[8, 384]` and cast to BF16.

The retained device result has SHA-256 `2703c00cc57cf842130d563971dfbdc12d6e0c4e0e00a0eebdd0eecc5362e9e4`. The probe that produced it has SHA-256 `fdbe9a7d89d3a4f2ff184cb724ff679c3843b1943f06031bb0d0c78256ec32e6`. The raw capture and probe are retained separately from the public case.

## Replay the device receipts offline

Use the development build and the captured digests. Both comparisons use the independent cold B load as the reference. The stale case also binds its active packed tensor to the earlier A capture.

```sh
rl-runcheck diagnose --format text --exit-policy ci derived-state examples/kimi-k3-kda/stale.json
rl-runcheck diagnose --format text --exit-policy ci derived-state examples/kimi-k3-kda/repaired.json
```

The stale replay exits 10 at `derived_state`. The repaired replay verifies the source weight, derived buffer and fixed-input output and exits 0. A missing active or cold-reference digest returns 20 at the earliest unchecked boundary. A reused observation or a foreign update, rank, component, runtime, layout or input rejects the receipt with exit 2. [Capture provenance and scope](../examples/kimi-k3-kda/provenance.json)

## What to collect after a reload

1. Read back the source parameter and the derived buffer separately for the same update.
2. Check the derived buffer against a fresh load of the target weights and record its layout, dtype, and identity.
3. Score the same input on the native operator before and after refresh. If the runtime reuses captured addresses, verify address stability separately from value equality.

The derived-state receipt checks one component on one rank. Use the [weight-update receipt contract](architecture.md#audit-a-vllm-weight-update) to check transport, rank coverage and first-request versions. Whole-model Kimi K3, MXFP4 and graph replay each need target evidence. [Upstream reduced-model KDA reload work](https://github.com/vllm-project/vllm-ascend/pull/22064)

## Two native TP2 IPC updates

The reduced four-layer BF16 Kimi K3 text model ran on two Ascend 950DT devices. Each of two independent reference processes loaded a different generated checkpoint at startup. The live TP2 worker group received B and then C over native unpacked IPC. A request returned its policy version from the engine along with its token scores.

![Independent cold B and C references verify consecutive live IPC updates](kimi-k3-tp2-ipc.svg)

| Live update | Per-rank KDA readback | First requests | Maximum absolute logprob difference |
| --- | --- | --- | --- |
| `kimi-b` | The source convolution weight and packed buffer match cold B in 3 layers on each of 2 ranks. | Both requests report `kimi-b` for all 8 generated tokens each. | 0 |
| `kimi-c` | The corresponding source and packed state match cold C, and all 6 packed digests changed from B. | Both requests report `kimi-c` for all 8 generated tokens each. | 0 |

The capture used vLLM `62d4bc3c7` and the vLLM-Ascend Python sources at `f5aee58df` on the test image's existing native extensions. The local model configuration and tokenizer came from Moonshot's ModelScope revision `2eb18524a268f`. The controlled checkpoints used generated parameters. The evidence covers the sampled KDA weights and the observed generation requests in this reduced model. [Upstream fixture and runtime](https://github.com/vllm-project/vllm-ascend/pull/22064) · [Moonshot model assets](https://modelscope.cn/models/moonshotai/Kimi-K3)

Replay the published tensor and request digests and the original policy-version spans on CPU.

```sh
python examples/kimi-k3-kda/check_tp2_ipc.py examples/kimi-k3-kda/tp2-ipc.json \
  --provenance examples/kimi-k3-kda/tp2-ipc-provenance.json
```

The capture program can run within a compatible isolated Ascend runtime with the pinned upstream tests and this example directory on `PYTHONPATH`. The upstream runner builds both reference checkpoints from the local model assets. The development RPC is used within the isolated test server.

```sh
python examples/kimi-k3-kda/capture_tp2_ipc.py MODEL_ASSET_DIR tp2-observations.json
```

The live capture contains request scores and worker addresses for local review. The [replay receipt](../examples/kimi-k3-kda/tp2-ipc.json) retains hashes, rank and layer coverage, token counts and native version spans. The [provenance record](../examples/kimi-k3-kda/tp2-ipc-provenance.json) binds the runtime, model inputs and both capture hashes.

## Controlled omission on one TP2 rank

The [rank omission case bundle](../examples/kimi-k3-kda/tp2-rank-omission.json) uses the same reduced four-layer BF16 Kimi K3 text model on Ascend TP2. Independent processes cold-loaded B and C as references. The live group received two native unpacked IPC updates, first B and then C. Three KDA layers were read back on each rank. The controlled fault omitted the C repack only for rank 1, `model.layers.0.self_attn`; a fresh-process normal refresh supplied the repair arm.

| After the C update | Source weights | Packed KDA buffers | Request evidence |
| --- | --- | --- | --- |
| Controlled omission | All 6 match cold C | 5 match cold C; rank 1 layer 0 remains B | Both request version spans say C, yet natural generation diverges from cold C at token 1 |
| Normal refresh repair | All 6 match cold C | All 6 match cold C | Both natural requests match cold C across 16 generated token scores |

The rank-tagged source and packed digests localize the omitted refresh. An end-to-end deterministic engine response digest for fixed prompts corroborates the output comparison; it does not replace the rank readback. In a separate forced eight-token trajectory, all eight logprobs differed from cold C despite C version spans (mean absolute difference 0.617437; maximum 1.665607). The natural-generation comparison and forced-token comparison are separate runs, so their token scores are not pooled.

The bundle contains normal `derived-state` receipts for the six scoped rank/layer components and the request observations. Replay it from the source distribution with `python scripts/verify_release_wheel.py --wheel WHEEL --out NEW_DIRECTORY`. The verifier runs `rl-runcheck diagnose --exit-policy ci derived-state` with the installed wheel. In the omission arm, the five unaffected components verify both weight digests and report the shared mismatch at `fixed_input_output`. Only the target component stops at `derived_state`. Removing its active packed-buffer digest from the repair arm returns exit 20. The verifier separately checks request-version coverage and the forced-token score differences in the archived fixture.

## Block resume and repair in the same workers

The [same-process recovery receipt](../examples/kimi-k3-kda/tp2-recovery.json) uses the same reduced BF16 Kimi K3 model and two native IPC updates. After the C transfer, the experiment caller invokes RunCheck's component audit before requesting KV wake. Both engine status endpoints still report paused and sleeping. The audit finds C in all six source weights and B in only the rank 1 layer 0 packed buffer. The caller holds the wake request while the affected worker reruns the native KDA packing hook.

The same two worker processes remain alive and the packed buffer keeps its address. A second readback matches all six cold C source and packed digests before KV wake. The first two requests report C for all 16 generated tokens and match the cold reference. Eight further forced-token logprobs also match cold C exactly.

The installed-wheel regression replays the healthy B, blocked C, repaired C and missing packed-digest cases. It also checks the archived two-rank state, hold and wake order, request-version spans, and fixed-token scores. The experiment caller owns the pause and repair. RunCheck supplies the component decision used by the caller.
