#!/usr/bin/env python3
"""Restore large experiment files from this PRIVATE repository's Release asset.

Uses the caller's authenticated GitHub CLI. Credentials are never stored here.
Only paths listed in artifacts/large-files.json are restored; tracked code is
never replaced by the historical full-bundle archive.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def target(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Invalid artifact path: {relative}')
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f'Artifact escapes destination: {relative}')
    return result


def restore(archive, manifest, root):
    if sha256(archive) != manifest['archive']['sha256']:
        raise ValueError('Archive SHA256 mismatch; nothing was extracted')
    pending = {}
    for item in manifest['external_files']:
        dest = target(root, item['path'])
        if dest.exists():
            if not dest.is_file() or sha256(dest) != item['sha256']:
                raise ValueError(f'Refusing to overwrite a different file: {item["path"]}')
        else:
            pending[item['path']] = item
    wanted = len(pending)
    prefix = manifest['archive']['root_directory'] + '/'
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            relative = member.name[len(prefix):] if member.name.startswith(prefix) else ''
            if relative not in pending:
                continue
            item = pending[relative]
            if not member.isfile() or member.size != item['bytes']:
                raise ValueError(f'Unexpected archive member: {relative}')
            dest = target(root, relative)
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_name(dest.name + '.restore-part')
            digest = hashlib.sha256()
            created_partial = False
            try:
                with partial.open('xb') as output, tar.extractfile(member) as source:
                    created_partial = True
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk); digest.update(chunk)
                if digest.hexdigest() != item['sha256']:
                    raise ValueError(f'File SHA256 mismatch: {relative}')
                os.replace(partial, dest)
            except Exception:
                if created_partial:
                    partial.unlink(missing_ok=True)
                raise
            del pending[relative]
    if pending:
        raise ValueError(f'Archive is missing {len(pending)} files')
    return {'restored': wanted, 'already_present': len(manifest['external_files']) - wanted,
            'verified_external_files': len(manifest['external_files'])}


def download(manifest):
    cache = ROOT / '.artifact-cache'
    cache.mkdir(exist_ok=True)
    archive = cache / manifest['archive']['name']
    if archive.exists():
        return archive
    gh = shutil.which('gh') or shutil.which('gh.exe')
    windows_gh = Path('/mnt/c/Program Files/GitHub CLI/gh.exe')
    if not gh and windows_gh.exists():
        gh = str(windows_gh)
    if not gh:
        raise SystemExit('Authenticate GitHub CLI first, or pass --archive /path/to/full.tar.gz')
    directory = str(cache)
    if gh.lower().endswith('.exe') and os.name != 'nt':
        directory = subprocess.check_output(['wslpath', '-w', directory], text=True).strip()
    subprocess.run([gh, 'release', 'download', manifest['release_tag'], '--repo', manifest['repository'],
                    '--pattern', manifest['archive']['name'], '--dir', directory], check=True)
    return archive


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, help='use an already downloaded full bundle')
    ap.add_argument('--verify-only', action='store_true', help='verify restored files without downloading')
    args = ap.parse_args()
    manifest = json.loads((ROOT/'artifacts/large-files.json').read_text())
    if args.verify_only:
        bad = [item['path'] for item in manifest['external_files']
               if not target(ROOT, item['path']).is_file()
               or sha256(target(ROOT, item['path'])) != item['sha256']]
        print(json.dumps({'checked': len(manifest['external_files']), 'missing_or_changed': bad}))
        return int(bool(bad))
    print(json.dumps(restore(args.archive or download(manifest), manifest, ROOT)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
