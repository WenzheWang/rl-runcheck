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
