# Preview releases

**[v0.2.0rc3](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc3) is the current public preview.** Use the [RC3 quickstart](quickstart.md) to run the matching wheel and source archive. Use the exact earlier preview when reproducing a result collected against that release. Each release has its own wheel, source archive, `SHA256SUMS`, and `REPRODUCTION.md`.

| Release | Source commit | Use it for | CLI |
| --- | --- | --- | --- |
| [v0.2.0rc3](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc3) | [`5bc4cc0`](https://github.com/WenzheWang/rl-runcheck/commit/5bc4cc09044eecf3676ee9dea9bdd7878d34adbc) | Diagnose native GRPO job directories through publication, first actor loss, and Slurm accounting. Replay recorded BF16 and AutoRLBench faults offline. | `rl-runcheck` and `rl-fault-proxy` |
| [v0.2.0rc2](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc2) | [`0046321`](https://github.com/WenzheWang/rl-runcheck/commit/004632141aecbd70cc6bbd3620e4320a79ff900c) | Earlier preview. Diagnose a saved launcher directory or compare declared rank receipts. Use the reproduction instructions attached to the RC2 release. | `rl-runcheck` and `rl-fault-proxy` |
| [v0.2.0rc1](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc1) | [`d146beb`](https://github.com/WenzheWang/rl-runcheck/commit/d146bebacd2ab33c24eeaad246796526e4768de8) | Frozen baseline for the planned independent diagnosis comparison. Includes the BF16 publication case and protocol v2 budget scoring. | `rl-fault-proxy` |
| [v0.1.0](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.1.0) | [`add8920`](https://github.com/WenzheWang/rl-runcheck/commit/add89208089ea1422bf74472f8630507c2898972) | Initial public preview. Reproduce its packaged PPO critic-backend and small-to-large examples. | `rl-fault-proxy` |

The distribution name in these wheels is `rl-fault-proxy`, and the Python import is `rl_fault_proxy`. RC2 adds the `rl-runcheck` console command. Use the wheel filename for the specific release when installing offline.

## Reproduce an older result

1. Open the release link for the recorded version and download its wheel, source archive, and checksum list.
2. Check the hashes and install the wheel in a separate virtual environment. Use the `REPRODUCTION.md` shipped on the same release page.
3. Record the tag, commit, and wheel hash with the new result. Use the matching source archive for repository examples and the matching configuration for device captures.

The RC1 wheel stays pinned for the held-out comparison while RC3 is used for current development and replay. The current default branch contains documentation that may differ from either archive. [Release notes](../CHANGELOG.md) · [Evidence and platform coverage](compatibility.md)
