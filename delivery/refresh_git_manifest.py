#!/usr/bin/env python3
"""Refresh identities of tracked checkout files, excluding the manifest itself."""
import hashlib
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
with (root/'SHA256SUMS').open('w') as output:
    for name in sorted(n for n in names if n and n != 'SHA256SUMS'):
        with (root/name).open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        output.write(f'{digest}  {name}\n')
