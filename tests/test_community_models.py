"""Metadata-only shortlist tests; fixtures mirror public HF response shapes."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rl_fault_proxy import community_models as cm


TARGET = "Qwen/Qwen3.5-397B-A17B"
SMALL = "Qwen/Qwen3.5-35B-A3B"
SAME = "Qwen/Qwen3.5-122B-A10B"
OTHER = "Other/Qwen3.5-35B-A3B"


def info(repo_id, sha, total=397_000_000_000, weights=True):
    siblings = [{"rfilename": "config.json"}]
    if weights:
        siblings += [{"rfilename": "model.safetensors-00001-of-00002.safetensors"},
                     {"rfilename": "model.safetensors-00002-of-00002.safetensors"},
                     {"rfilename": "model.safetensors.index.json"},
                     {"rfilename": "README.md"}]
    return {"id": repo_id, "sha": sha, "siblings": siblings,
            "safetensors": {"total": total, "parameters": {"BF16": total}} if total is not None else None}


def config(experts=512, top_k=10, model_type="qwen3_5_moe", layers=60, width=7168,
           intermediate=2048, layer_types=None):
    return {"architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe", "text_config": {
                "model_type": model_type, "layer_types": layer_types or
                ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_hidden_layers": layers, "hidden_size": width,
                "intermediate_size": intermediate, "num_experts": experts,
                "num_experts_per_tok": top_k}}


class CommunityModelsTests(unittest.TestCase):
    def write_snapshot(self, root, repo_id, metadata, cfg):
        folder = root.joinpath(*repo_id.split("/"))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model_info.json").write_text(json.dumps(metadata))
        (folder / "config.json").write_text(json.dumps(cfg))

    def fixture_root(self, root):
        self.write_snapshot(root, TARGET, info(TARGET, "a" * 40), config())
        self.write_snapshot(root, SMALL, info(SMALL, "b" * 40, 35_000_000_000),
                            config(256, 8, layers=40, width=5120))
        self.write_snapshot(root, SAME, info(SAME, "c" * 40, 122_000_000_000),
                            config(512, 10, layers=48, width=6144))
        self.write_snapshot(root, OTHER, info(OTHER, "d" * 40, 35_000_000_000),
                            config(256, 8, layers=40, width=5120))

    def test_offline_search_and_moe_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture_root(root)
            report = cm.resolve(TARGET, [], "Qwen3.5", root)
            self.assertFalse(report["search"]["exhaustive"])
            self.assertEqual([x["candidate"]["id"] for x in report["candidates"]], [SAME, SMALL])
            by_id = {x["candidate"]["id"]: x for x in report["candidates"]}
            self.assertEqual(by_id[SMALL]["status"], "shared_path_candidate")
            self.assertEqual(by_id[SMALL]["router"]["route"], "target_condition_replay")
            self.assertEqual(by_id[SAME]["router"]["route"], "expert_count_topk_match_only")
            self.assertEqual(report["target"]["revision"], "a" * 40)
            self.assertEqual(len(report["target"]["weights"]["files"]), 2)
            self.assertIn("safetensors is a weight file format", by_id[SMALL]["missing_or_unverified"][-2])

    def test_wrong_family_owner_unknown_attention_and_larger(self):
        target = cm._model_record(TARGET, info(TARGET, "a" * 40), config(), "test")
        wrong = cm._model_record(SMALL, info(SMALL, "b" * 40, 35),
                                 config(model_type="qwen3_moe"), "test")
        self.assertFalse(cm.assess_candidate(target, wrong)["common_path"]["eligible_for_precheck"])
        foreign = cm._model_record(OTHER, info(OTHER, "b" * 40, 35),
                                   config(), "test")
        self.assertFalse(cm.assess_candidate(target, foreign)["common_path"]["eligible_for_precheck"])
        unknown = cm._model_record(SMALL, info(SMALL, "b" * 40, 35),
                                   {"text_config": {"model_type": "qwen3_5_moe"}}, "test")
        self.assertFalse(cm.assess_candidate(target, unknown)["common_path"]["eligible_for_precheck"])
        self.assertEqual(unknown["architecture"]["layer_type_summary"]["coverage"], "unknown")
        self.assertEqual(cm.assess_candidate(target, unknown)["router"]["route"], "target_condition_replay")
        different_head = config(256, 8, layers=40, width=5120)
        different_head["model_type"] = "qwen3_5_moe_text_only"
        different_head["architectures"] = ["Qwen3_5MoeForCausalLM"]
        head_record = cm._model_record(SMALL, info(SMALL, "b" * 40, 35), different_head, "test")
        head_decision = cm.assess_candidate(target, head_record)
        self.assertFalse(head_decision["common_path"]["eligible_for_precheck"])
        self.assertEqual(head_decision["router"]["route"], "target_condition_replay")
        self.assertEqual(target["architecture"]["layer_type_summary"]["coverage"], "partial_or_pattern")
        larger = cm._model_record(SMALL, info(SMALL, "b" * 40, 500_000_000_000),
                                  config(256, 8, layers=40, width=5120), "test")
        self.assertFalse(cm.assess_candidate(target, larger)["common_path"]["eligible_for_precheck"])

    def test_missing_metadata_or_weights_is_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture_root(root)
            no_weights = "Qwen/Qwen3.5-NoWeights"
            self.write_snapshot(root, no_weights, info(no_weights, "e" * 40, weights=False), config())
            report = cm.resolve(TARGET, [no_weights, "Qwen/Missing"], snapshot_dir=root)
            self.assertEqual([x["status"] for x in report["candidates"]], ["error", "error"])
            self.assertIn("no root-level full-model safetensors", report["candidates"][0]["error"])
            self.assertEqual(cm.main(["--target", TARGET, "--candidate", no_weights,
                                      "--snapshot-dir", str(root)]), 2)

    def test_pinned_live_config_url_and_snapshot_identity(self):
        metadata = info(TARGET, "f" * 40)
        cfg = config()
        seen = []

        def fake_json(url):
            seen.append(url)
            if url.endswith(cm.INDEX_NAME):
                return {"weight_map": {"a": metadata["siblings"][1]["rfilename"],
                                       "b": metadata["siblings"][2]["rfilename"]}}
            return metadata if "/api/models/" in url else cfg

        with patch.object(cm, "_json_url", side_effect=fake_json):
            record = cm.load_model(TARGET)
        self.assertEqual(seen, [f"https://huggingface.co/api/models/{TARGET}",
                                f"https://huggingface.co/{TARGET}/resolve/{'f' * 40}/config.json",
                                f"https://huggingface.co/{TARGET}/resolve/{'f' * 40}/{cm.INDEX_NAME}"])
        self.assertEqual(record["weights"]["file_set_evidence"], "tensor_index_matches_listing")
        self.assertEqual(record["revision"], "f" * 40)
        self.assertEqual(record["metadata_url"], f"https://huggingface.co/api/models/{TARGET}")
        seen.clear()
        with patch.object(cm, "_json_url", side_effect=fake_json):
            mirrored = cm.load_model(TARGET, hub="https://hf-mirror.com")
        self.assertEqual(seen, [f"https://hf-mirror.com/api/models/{TARGET}",
                                f"https://hf-mirror.com/{TARGET}/resolve/{'f' * 40}/config.json",
                                f"https://hf-mirror.com/{TARGET}/resolve/{'f' * 40}/{cm.INDEX_NAME}"])
        self.assertEqual(mirrored["source_url"], f"https://huggingface.co/{TARGET}/tree/{'f' * 40}")
        self.assertEqual(mirrored["config_url"], seen[1])
        with self.assertRaisesRegex(cm.LookupFailure, "--hub"):
            cm.load_model(TARGET, hub="https://example.com")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_snapshot(root, TARGET, info("Qwen/Wrong", "f" * 40), cfg)
            with self.assertRaisesRegex(cm.LookupFailure, "does not match"):
                cm.load_model(TARGET, root)
            self.write_snapshot(root, TARGET, info(TARGET, "main"), cfg)
            with self.assertRaisesRegex(cm.LookupFailure, "40-hex"):
                cm.load_model(TARGET, root)

    def test_dimension_fallback_requires_complete_comparison(self):
        target = cm._model_record(TARGET, info(TARGET, "a" * 40, None), config(), "test")
        small = cm._model_record(SMALL, info(SMALL, "b" * 40, None),
                                 config(256, 8, layers=40, width=5120), "test")
        self.assertTrue(cm.assess_candidate(target, small)["common_path"]["eligible_for_precheck"])
        huge = cm._model_record(SMALL, info(SMALL, "b" * 40, None),
                                config(256, 8, layers=40, width=9000), "test")
        self.assertFalse(cm.assess_candidate(target, huge)["common_path"]["eligible_for_precheck"])

    def test_exact_recipe_leads_and_weight_precision_metadata(self):
        for repo_id, expected_npus in ((SMALL, 16), (SAME, 64), (TARGET, 256)):
            with self.subTest(repo_id=repo_id):
                record = cm._model_record(repo_id, info(repo_id, "a" * 40), config(), "test")
                lead = record["recipe_leads"][0]
                self.assertEqual(lead["default_npu_count"], expected_npus)
                self.assertEqual(lead["stage"], "GRPO")
                self.assertIn(lead["script_path"], lead["script_url"])
                self.assertIn("unverified", lead["status"])
        unknown_id = "Qwen/Qwen3.5-Unknown"
        unknown = cm._model_record(unknown_id, info(unknown_id, "a" * 40), config(), "test")
        self.assertEqual(unknown["recipe_leads"], [])
        quantized = config()
        quantized["quantization_config"] = {"quant_method": "fp8", "bits": 8}
        quantized["torch_dtype"] = "bfloat16"
        record = cm._model_record(SMALL, info(SMALL, "b" * 40), quantized, "test")
        self.assertEqual(record["weights"]["quantization_method_declared"], "fp8")
        self.assertEqual(record["weights"]["source_dtype_declared"], "bfloat16")
        self.assertFalse(record["weights"]["execution_precision_verified"])

    def test_missing_numbered_shard_is_not_a_complete_checkpoint(self):
        metadata = info(SMALL, "b" * 40)
        metadata["siblings"].pop(2)
        with self.assertRaisesRegex(cm.LookupFailure, "incomplete weight shard"):
            cm._model_record(SMALL, metadata, config(), "test")

    def test_gpt_oss_zero_based_index_and_expert_count(self):
        repo = "openai/gpt-oss-20b"
        files = [f"model-{i:05d}-of-00002.safetensors" for i in range(3)]
        metadata = info(repo, "e" * 40)
        metadata["siblings"] = [{"rfilename": f} for f in ["config.json", "model.safetensors.index.json", *files]]
        cfg = {"model_type": "gpt_oss", "num_local_experts": 32, "num_experts_per_tok": 4,
               "quantization_config": {"quant_method": "mxfp4"}}
        index = {"weight_map": {f"tensor.{i}": f for i, f in enumerate(files)}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_snapshot(root, repo, metadata, cfg)
            folder = root / repo
            with self.assertRaises(cm.LookupFailure):
                cm.load_model(repo, root)
            (folder / "model.safetensors.index.json").write_text(json.dumps(index))
            record = cm.load_model(repo, root)
            self.assertEqual(record["weights"]["files"], files)
            self.assertEqual(record["architecture"]["num_experts"], 32)
            self.assertEqual(record["architecture"]["num_experts_per_tok"], 4)
            self.assertEqual(record["weights"]["quantization_method_declared"], "mxfp4")
            metadata["siblings"].remove({"rfilename": files[0]})
            (folder / "model_info.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(cm.LookupFailure, "tensor index"):
                cm.load_model(repo, root)

    def test_existing_offline_snapshot_reports_listing_only_and_checks_available_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = info(SMALL, "b" * 40)
            self.write_snapshot(root, SMALL, metadata, config())
            self.assertEqual(cm.load_model(SMALL, root)["weights"]["file_set_evidence"], "file_listing_only")
            (root / SMALL / cm.INDEX_NAME).write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
            with self.assertRaisesRegex(cm.LookupFailure, "tensor index"):
                cm.load_model(SMALL, root)

    def test_packed_checkpoint_is_not_a_smaller_architecture(self):
        base = cm._model_record(TARGET, info(TARGET, "a" * 40), config(), "test")
        packed = config()
        packed["quantization_config"] = {"quant_method": "compressed-tensors"}
        other = cm._model_record(SMALL, info(SMALL, "b" * 40, total=123), packed, "test")
        self.assertFalse(cm.assess_candidate(base, other)["common_path"]["eligible_for_precheck"])
        unknown = info(SMALL, "b" * 40, total=123)
        unknown["safetensors"]["parameters"] = {"U8": 123}
        packed_without_method = cm._model_record(SMALL, unknown, config(), "test")
        self.assertFalse(cm.assess_candidate(base, packed_without_method)["common_path"]["eligible_for_precheck"])

    def test_adapter_or_auxiliary_safetensors_not_full_model(self):
        adapter_id = "Qwen/Adapter"
        adapter = info(adapter_id, "a" * 40)
        adapter["siblings"] = [{"rfilename": "config.json"},
                               {"rfilename": "adapter_config.json"},
                               {"rfilename": "model.safetensors"}]
        with self.assertRaisesRegex(cm.LookupFailure, "adapter_config"):
            cm._model_record(adapter_id, adapter, config(), "test")
        auxiliary = info(adapter_id, "a" * 40)
        auxiliary["siblings"] = [{"rfilename": "config.json"},
                                 {"rfilename": "vision/model.safetensors"},
                                 {"rfilename": "adapter_model.safetensors"}]
        with self.assertRaisesRegex(cm.LookupFailure, "no root-level full-model"):
            cm._model_record(adapter_id, auxiliary, config(), "test")

    def test_offline_cli_prints_machine_readable_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture_root(root)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = cm.main(["--target", TARGET, "--candidate", SMALL,
                                "--snapshot-dir", str(root)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["candidates"][0]["status"], "shared_path_candidate")


if __name__ == "__main__":
    unittest.main()
