# Preview releases

**[v0.2.0rc4](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc4) is the current public preview.** Use the [RC4 quickstart](quickstart.md) to run the matching wheel and source archive. Use the exact earlier preview when reproducing a result collected against that release. Each release has its own wheel, source archive, `SHA256SUMS`, and `REPRODUCTION.md`.

The RC5 candidate adds [replay of native weight updates through the first GRPO loss](quickstart.md#replay-a-native-update-with-the-rc5-candidate).

| Release | Source commit | Use it for | CLI |
| --- | --- | --- | --- |
| [v0.2.0rc4](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc4) | [`30130a3`](https://github.com/WenzheWang/rl-runcheck/commit/30130a309c90b1502a3923a910047d16ab423943) | Diagnose an archived vLLM encoder-cache miss after checkpoint reload and preserve per-rank loss evidence from incomplete native GRPO jobs. | `rl-runcheck` and `rl-fault-proxy` |
| [v0.2.0rc3](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc3) | [`5bc4cc0`](https://github.com/WenzheWang/rl-runcheck/commit/5bc4cc09044eecf3676ee9dea9bdd7878d34adbc) | Diagnose native GRPO job directories through publication, first actor loss, and Slurm accounting. Replay recorded BF16 and AutoRLBench faults offline. | `rl-runcheck` and `rl-fault-proxy` |
| [v0.2.0rc2](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc2) | [`0046321`](https://github.com/WenzheWang/rl-runcheck/commit/004632141aecbd70cc6bbd3620e4320a79ff900c) | Earlier preview. Diagnose a saved launcher directory or compare declared rank receipts. Use the reproduction instructions attached to the RC2 release. | `rl-runcheck` and `rl-fault-proxy` |
| [v0.2.0rc1](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc1) | [`d146beb`](https://github.com/WenzheWang/rl-runcheck/commit/d146bebacd2ab33c24eeaad246796526e4768de8) | Frozen baseline for the planned independent diagnosis comparison. Includes the BF16 publication case and protocol v2 budget scoring. | `rl-fault-proxy` |
| [v0.1.0](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.1.0) | [`add8920`](https://github.com/WenzheWang/rl-runcheck/commit/add89208089ea1422bf74472f8630507c2898972) | Initial public preview. Reproduce its packaged PPO critic-backend and small-to-large examples. | `rl-fault-proxy` |

The distribution name in these wheels is `rl-fault-proxy`, and the Python import is `rl_fault_proxy`. RC2 adds the `rl-runcheck` console command. Use the wheel filename for the specific release when installing offline.

## Verify a candidate before publishing

The CPU workflow keeps all six checks. The proposed merge ruleset requires five jobs after the
maintainer switches branch protection separately.

- `verify-source-py310`
- `build-and-verify-py312`
- `verify-release-wheel (ubuntu-24.04, 3.10, linux-py3.10)`
- `verify-release-wheel (ubuntu-24.04, 3.12, linux-py3.12)`
- `verify-release-wheel (windows-2025, 3.12, windows)`

The hosted `verify-release-wheel (macos-26, 3.12, macos)` job continues to run. Before creating
release tags or uploading release assets, require the five successful checks and a passing
macOS 26 ARM64 offline receipt for the same commit and wheel. Investigate a hosted test failure
before releasing. A cancellation before runner assignment can use the local replay below.
The five-check merge policy takes effect only after the branch ruleset is changed.

Select the full release commit and its push run on `main`. Verify the run's repository, event,
branch, commit and five job results. Download `canonical-release-wheel` from that run and use the
wheel bytes and `wheel-build.json` shipped together. If the hosted macOS job passed, download that
run's `release-wheel-evidence-macos` into your evidence directory. An earlier PR run can qualify a
workflow change, but its test merge commit cannot qualify a subsequent main release.

To produce the same evidence locally, use CPython 3.12 on a native macOS 26 ARM64 Mac. Use an
unchanged checkout of the build commit and keep the download and output outside the checkout.
Set `RUN_ID`, `COMMIT`, `BUNDLE` and `EVIDENCE` to the selected run, full commit and absolute
paths, then run these commands from that checkout.

```sh
gh run download "$RUN_ID" -R WenzheWang/rl-runcheck -n canonical-release-wheel -D "$BUNDLE"
python3.12 scripts/macos_release_gate.py record --bundle "$BUNDLE" --out "$EVIDENCE"
```

With either hosted or local evidence, run the release gate before publishing. It verifies
the canonical wheel's hash again and checks the build commit, required replay input hashes, receipt,
validation summary, platform, offline install and required outcomes. Run this check from the
same source checkout. A failed gate stops release preparation.

```sh
python3 scripts/macos_release_gate.py check --commit "$COMMIT" --bundle "$BUNDLE" --evidence "$EVIDENCE"
```

Retain `wheel-build.json`, `macos-release-receipt.json` and `validation-summary.json` with the
release record, along with the CI run and validator identity. Attach only the verified wheel
and matching source archive when publication is authorized. The gate checks consistency of
the supplied files. Use artifacts from the selected GitHub run and locally generated evidence
from a trusted operator. A local pass does not update GitHub's hosted status.

## Reproduce an older result

1. Open the release link for the recorded version and download its wheel, source archive, and checksum list.
2. Check the hashes and install the wheel in a separate virtual environment. Use the `REPRODUCTION.md` shipped on the same release page.
3. Record the tag, commit, and wheel hash with the new result. Use the matching source archive for repository examples and the matching configuration for device captures.

The RC1 wheel stays pinned for the held-out comparison. Use RC4 for current public replay and the matching candidate artifacts when testing RC5. [Release notes](../CHANGELOG.md) · [Evidence and platform coverage](compatibility.md)
