#!/usr/bin/env python3
"""Remove temporary scanner captures from earlier sessions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import zipfile

from table_stereo_preview import capture_archive_path


ARCHIVE = re.compile(r'dense-job-([0-9a-f]{32})')
CAPTURE_ID = re.compile(rb'(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])', re.I)
CAPTURE_PREFIX = re.compile(rb'"capture_id_prefix"\s*:\s*"([0-9a-f]{8,31})"', re.I)
METADATA = {'.json', '.md', '.yaml', '.yml', '.txt', '.py', '.log'}
WORKSPACE_CACHE = {'preview-cloud-cache.npz', 'scan_status.json', 'table-stereo-progress.json'}
LIVE_REPORTS = WORKSPACE_CACHE | {'auto_workpiece.json'}
PIN = 'keep-for-calibration'


def npz_metadata(path):
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.file_size < 16384 and any(
                    key in member.filename.lower() for key in ('capture', 'source', 'archive')):
                yield archive.read(member).replace(b'\x00', b'')


def protected_captures(workspace):
    scans = workspace / 'scans'
    identifiers = set()
    manifests = set()

    def remember(data):
        identifiers.update(value.decode().lower() for value in CAPTURE_ID.findall(data))
        identifiers.update(value.decode().lower() for value in CAPTURE_PREFIX.findall(data))

    for folder in (scans, workspace / 'src/jaka_zu12_moveit_config/config',
                   workspace / 'src/ur10_isaac_moveit_config/config'):
        for path in folder.rglob('*'):
            if not path.is_file() or (path.parent == scans and path.name in LIVE_REPORTS):
                continue
            if path.suffix in METADATA:
                data = path.read_bytes()
                remember(data)
                if path.name == 'manifest.json':
                    manifests.add(hashlib.sha256(data).digest())
            elif path.suffix == '.npz':
                for data in npz_metadata(path):
                    remember(data)
    return identifiers, manifests


def cleanup(workspace, archive_root, *, dry_run=False, now=None):
    now = time.time() if now is None else now
    workspace = workspace.resolve(strict=True)
    root = archive_root.resolve()
    scans = workspace / 'scans'
    protected, manifests = protected_captures(workspace)

    def references_calibration(data):
        return any(value.decode().lower().startswith(prefix)
                   for value in CAPTURE_ID.findall(data) for prefix in protected)

    targets = []
    for path in sorted(root.iterdir()) if root.is_dir() else ():
        match = ARCHIVE.fullmatch(path.name)
        if (match is None or path.is_symlink() or not path.is_dir()
                or path.resolve(strict=True) != root / path.name):
            continue
        if any(match[1].startswith(prefix) for prefix in protected) or (path / PIN).exists():
            continue
        manifest = path / 'manifest.json'
        if manifest.is_symlink():
            continue
        if manifest.is_file():
            content = manifest.read_bytes()
            if hashlib.sha256(content).digest() in manifests:
                continue
            try:
                record = json.loads(content)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get('status') not in ('complete', 'failed'):
                continue
            if max(path.stat().st_mtime, manifest.stat().st_mtime) >= now - 60:
                continue
        else:
            # A native capture can create its directory before it writes a manifest.
            if (root / 'hardware.token').exists() or path.stat().st_mtime >= now - 900:
                continue
            if not (path / 'patterns').is_dir():
                continue
        targets.append(path)

    latest = root / 'latest-scan.json'
    if (not latest.is_symlink() and latest.is_file() and latest.stat().st_mtime < now - 60
            and not (root / 'hardware.token').exists()
            and not references_calibration(latest.read_bytes())):
        targets.append(latest)
    if not scans.is_symlink():
        for name in sorted(WORKSPACE_CACHE):
            path = scans / name
            if path.is_symlink() or not path.is_file() or path.stat().st_mtime >= now:
                continue
            if path.suffix == '.npz' and zipfile.is_zipfile(path):
                if any(references_calibration(data) for data in npz_metadata(path)):
                    continue
            targets.append(path)

    if not dry_run:
        for path in targets:
            if path.parent == root and ARCHIVE.fullmatch(path.name):
                if path.is_symlink() or path.resolve(strict=True) != root / path.name:
                    continue
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    configured = 'windows-station'
    for name in ('table-stereo-preview.json', 'zone-s-preview.json'):
        config = args.workspace / 'scans' / name
        if config.is_file():
            configured = json.loads(config.read_text(encoding='utf-8'))['captures_path']
            break
    targets = cleanup(args.workspace, capture_archive_path(configured), dry_run=args.dry_run)
    action = 'Would remove' if args.dry_run else 'Removed'
    print(f'{action} {len(targets)} temporary scanner archives and cache entries.')


if __name__ == '__main__':
    main()
