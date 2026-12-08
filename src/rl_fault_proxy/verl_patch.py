"""Render an opt-in observation patch for one exact upstream source snapshot."""

import ast
import difflib
import hashlib
from pathlib import Path

from .contracts import ContractError

REVISION = "bfff4d90b911f412a0856abecffc15eeafb78977"
SOURCE_PATH = "verl/workers/engine/fsdp/transformer_impl.py"
SOURCE_SHA256 = "717b595c729469bde375234710b967e5b4a8d39ba93419f7b2a380f080483842"
ANCHOR = "        if isinstance(self.module, FSDP):\n            grad_norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)"
INSERT = '''        # Explicit opt-in; observations do not establish optimizer application.
        if os.environ.get("RL_FAULT_PROXY_CAPTURE_DIR"):
            from rl_fault_proxy.verl_capture import capture_gradients

            capture_gradients(self)

'''


def render_patch(source_root: str | Path) -> tuple[str, str, dict]:
    """Read verified bytes; return diff, patched text, receipt without mutations."""
    path = Path(source_root) / SOURCE_PATH
    if path.is_symlink() or not path.is_file():
        raise ContractError("expected regular upstream FSDP engine source")
    with path.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ContractError("unsupported verl source SHA256; target version or local edits differ")
    original = raw.decode("utf-8")
    if original.count(ANCHOR) != 1:
        raise ContractError("ambiguous optimizer capture insertion point")
    patched = original.replace(ANCHOR, INSERT + ANCHOR, 1)
    ast.parse(patched)
    diff = "".join(difflib.unified_diff(original.splitlines(True), patched.splitlines(True),
                                     fromfile="a/" + SOURCE_PATH, tofile="b/" + SOURCE_PATH))
    receipt = {"schema_version": 1, "repository": "https://github.com/verl-project/verl",
               "reference_revision": REVISION, "source_path": SOURCE_PATH,
               "source_sha256": digest, "patched_sha256": hashlib.sha256(patched.encode()).hexdigest(),
               "patch_sha256": hashlib.sha256(diff.encode()).hexdigest(),
               "phase": "unscaled_pre_clip",
               "scope": "local gradient observation only; no optimizer-applied or sync ACK proof",
               "limitations": ["Exact file bytes checked; Git checkout, dependencies and runtime are not authenticated.",
                               "FSDP engine only; other engines and overridden methods require separate integration.",
                               "Disabled without capture directory environment variable; capture errors propagate when enabled."]}
    return diff, patched, receipt
