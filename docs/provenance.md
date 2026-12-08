# Source and data provenance

The project contributes its own Python implementation, test data, diagrams and documentation under [Apache-2.0](../LICENSE). The published replay fixtures are synthetic. Their numeric values demonstrate validation and accounting and do not describe a device benchmark. The small-model study spec is a configuration template for separately obtained public weights. It does not contain weights, prompts or a runnable data path.

| Component | Included | Source and license |
|---|---|---|
| Core Python, tests and diagrams | Project-authored files and generated synthetic fixtures | Apache-2.0 |
| FlowGRPO diagnostic fixture | Invented process IDs, module names and digest placeholders shipped with the source distribution | Project-authored under Apache-2.0. The fixture reads no model, dataset or archived device trace. |
| Optional verl gradient capture | Patch generator and a short source anchor for matching the selected upstream file | [Pinned verl source and Apache-2.0 license](https://github.com/verl-project/verl/blob/bfff4d90b911f412a0856abecffc15eeafb78977/LICENSE). The caller supplies upstream source and reviews the generated patch. |
| Optional model study | Recipe and explicit weight checksum placeholder | Obtain the model separately from its [model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Preserve upstream terms if redistributing a model or a derivative. |
| Local evidence and runtime profiles | Format and commands only | Users keep their own artifacts under their applicable access and redistribution rules. |

Keep raw device traces, job and account identifiers, checkpoints, nonpublic profiles, and held-out evaluation data outside the source tree and distribution. Open-source licensing of the code does not grant rights to imported experiment evidence. A reproducible external contribution should provide a minimal, independently shareable fixture or a command that constructs one.
