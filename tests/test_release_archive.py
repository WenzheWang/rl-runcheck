"""Source packaging preserves the declared payload and rejects extra files."""

import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile
import tempfile
import unittest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_cpu.py"
_SPEC = importlib.util.spec_from_file_location("validate_cpu", _SCRIPT)
_VALIDATOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_VALIDATOR)


class SourceArchiveTest(unittest.TestCase):
    def test_rejects_unlisted_regular_file(self):
        readme = b"# Example"
        identity = {"files": [{"path": "README.md", "sha256": hashlib.sha256(readme).hexdigest()}]}
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "example.tar.gz"
            with tarfile.open(archive, "w:gz") as contents:
                for path, payload in (("README.md", readme), ("unlisted.json", b"{}")):
                    member = tarfile.TarInfo(f"example/{path}")
                    member.size = len(payload)
                    contents.addfile(member, io.BytesIO(payload))
            with self.assertRaisesRegex(RuntimeError, "undeclared source distribution files: unlisted.json"):
                _VALIDATOR.check_sdist(archive, identity)
