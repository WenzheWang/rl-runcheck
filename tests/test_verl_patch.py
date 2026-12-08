import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.verl_patch import SOURCE_PATH, render_patch


class VerlPatchTests(unittest.TestCase):
    def test_unknown_or_modified_source_rejected_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / SOURCE_PATH
            path.parent.mkdir(parents=True)
            path.write_text("class FSDPEngine: pass\n")
            before = path.read_bytes()
            with self.assertRaises(ContractError):
                render_patch(root)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["prepare-verl-patch", str(root), "--out", str(root / "out")]), 2)
            self.assertFalse((root / "out").exists())
            self.assertEqual(path.read_bytes(), before)

    def test_symlink_or_missing_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ContractError):
                render_patch(root)
            path = root / SOURCE_PATH
            path.parent.mkdir(parents=True)
            target = root / "other.py"
            target.write_text("pass\n")
            path.symlink_to(target)
            with self.assertRaises(ContractError):
                render_patch(root)
