"""Exercise the downloader without making network requests."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from when_judges_agree import inputs


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.body = b"valid source"
        self.path = self.folder / "payload"
        manifest = self.folder / "manifest.json"
        manifest.write_text(json.dumps([{
            "url": "https://example.org/payload", "filename": "payload",
            "sha256": hashlib.sha256(self.body).hexdigest(), "size": len(self.body),
        }]), encoding="utf-8")
        stub = patch.object(inputs, "MANIFEST", manifest)
        stub.start()
        self.addCleanup(stub.stop)

    def test_cached_release_is_validated_without_network(self):
        with patch.object(inputs, "urlopen", return_value=io.BytesIO(self.body)) as get:
            inputs.ensure_inputs(self.folder, download=True)
            inputs.ensure_inputs(self.folder, download=True)
            get.assert_called_once()
        self.assertEqual(self.path.read_bytes(), self.body)

    def test_mismatched_cache_is_preserved(self):
        self.path.write_bytes(b"x" * len(self.body))
        with self.assertRaisesRegex(ValueError, "Checksum"):
            inputs.ensure_inputs(self.folder, download=True)
        self.assertEqual(self.path.read_bytes(), b"x" * len(self.body))

    def test_incomplete_download_does_not_poison_cache(self):
        with patch.object(inputs, "urlopen", return_value=io.BytesIO(self.body[:4])):
            with self.assertRaises(ValueError):
                inputs.ensure_inputs(self.folder, download=True)
        self.assertFalse(self.path.exists())

    def test_offline_missing_input(self):
        with self.assertRaises(FileNotFoundError):
            inputs.ensure_inputs(self.folder)
