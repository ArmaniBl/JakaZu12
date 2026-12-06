import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cleanup_scanner import cleanup


class ScannerCleanupTests(unittest.TestCase):
    def test_removes_only_old_temporary_data_and_preserves_calibration_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            scans = workspace / 'scans'
            archives = workspace / 'native-archives'
            calibration = scans / 'calibration'
            calibration.mkdir(parents=True)
            archives.mkdir()

            def capture(char, manifest=None, timestamp=100):
                path = archives / ('dense-job-' + char * 32)
                path.mkdir()
                (path / 'patterns').mkdir()
                if manifest:
                    report = path / 'manifest.json'
                    report.write_text(manifest)
                    os.utime(report, (timestamp, timestamp))
                os.utime(path, (timestamp, timestamp))
                return path

            completed = capture('a', '{"status":"complete"}')
            abandoned = capture('b', timestamp=99)
            referenced = capture('c', '{"status":"complete"}')
            copied = capture('d', '{"status":"complete","exposure":100}')
            pinned = capture('e', '{"status":"complete"}')
            recent = capture('f', '{"status":"complete"}', timestamp=995)
            active = capture('0', '{"status":"capturing"}')
            measured = capture('1', '{"status":"complete"}')
            (pinned / 'keep-for-calibration').touch()
            (calibration / 'placement.json').write_text('{"capture_id":"' + 'c' * 32 + '"}')
            (calibration / 'manifest.json').write_bytes((copied / 'manifest.json').read_bytes())
            (calibration / 'camera-0-000.png').write_bytes(b'calibration frame')
            with zipfile.ZipFile(calibration / 'measurement.npz', 'w') as archive:
                archive.writestr('capture_id.npy', ('1\x00' * 32).encode())
            linked = archives / ('dense-job-' + '2' * 32)
            linked.symlink_to(calibration, target_is_directory=True)
            cache = scans / 'scan_status.json'
            cache.write_text('{"capture_id":"' + 'a' * 32 + '"}')
            os.utime(cache, (100, 100))
            calibration_cache = scans / 'preview-cloud-cache.npz'
            with zipfile.ZipFile(calibration_cache, 'w') as archive:
                archive.writestr('capture_id.npy', ('c\x00' * 32).encode())
            os.utime(calibration_cache, (100, 100))

            expected = {completed, abandoned, cache}
            self.assertEqual(set(cleanup(workspace, archives, dry_run=True, now=1000)), expected)
            self.assertTrue(all(path.exists() for path in expected))
            self.assertEqual(set(cleanup(workspace, archives, now=1000)), expected)
            self.assertTrue(all(not path.exists() for path in expected))
            self.assertTrue(all(path.exists() for path in (referenced, copied, pinned, recent, active, measured)))
            self.assertTrue(linked.is_symlink())
            self.assertTrue(calibration_cache.is_file())
            self.assertEqual((calibration / 'camera-0-000.png').read_bytes(), b'calibration frame')
            self.assertEqual(cleanup(workspace, archives, now=1000), [])
