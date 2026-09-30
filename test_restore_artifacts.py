import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from restore_artifacts import restore, sha256


class RestoreArtifactsTest(unittest.TestCase):
    def fixture(self, base):
        archive = base / 'bundle.tar.gz'
        data = b'raw measured experiment\n'
        with tarfile.open(archive, 'w:gz') as tar:
            item = tarfile.TarInfo('bundle/results/raw.jsonl'); item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
        manifest = {'archive': {'sha256': sha256(archive), 'root_directory': 'bundle'},
                    'external_files': [{'path': 'results/raw.jsonl', 'bytes': len(data),
                                        'sha256': hashlib.sha256(data).hexdigest()}]}
        return archive, manifest, data

    def test_restore_is_verified_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d); archive, manifest, data = self.fixture(base)
            dest = base/'checkout'; dest.mkdir()
            self.assertEqual(restore(archive, manifest, dest)['restored'], 1)
            self.assertEqual((dest/'results/raw.jsonl').read_bytes(), data)
            self.assertEqual(restore(archive, manifest, dest)['restored'], 0)

    def test_preserves_existing_different_file(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d); archive, manifest, _ = self.fixture(base)
            dest = base/'checkout'; (dest/'results').mkdir(parents=True)
            file = dest/'results/raw.jsonl'; file.write_bytes(b'user edits')
            with self.assertRaises(ValueError): restore(archive, manifest, dest)
            self.assertEqual(file.read_bytes(), b'user edits')

    def test_rejects_corrupt_archive_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d); archive, manifest, _ = self.fixture(base)
            archive.write_bytes(b'corrupt'); dest = base/'checkout'; dest.mkdir()
            with self.assertRaises(ValueError): restore(archive, manifest, dest)
            self.assertEqual(list(dest.iterdir()), [])

    def test_preserves_preexisting_partial_file(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d); archive, manifest, _ = self.fixture(base)
            dest = base/'checkout'; (dest/'results').mkdir(parents=True)
            partial = dest/'results/raw.jsonl.restore-part'; partial.write_bytes(b'prior partial')
            with self.assertRaises(FileExistsError): restore(archive, manifest, dest)
            self.assertEqual(partial.read_bytes(), b'prior partial')
