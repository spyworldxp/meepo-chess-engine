"""Offline verification from the root of a Meepo starter ZIP extraction.
Needs only Python's standard library. Compare the ZIP digest to the separately
published hash first; this checks internal completeness, not publisher identity.
"""
import hashlib
import json
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'kit-manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!='meepo-gpu-untrained-starter-v1': raise ValueError('unexpected kit')
    for rel,expected in manifest['files'].items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root) or not p.is_file():raise ValueError(f'missing/unsafe {rel}')
        with p.open('rb') as f:
            h=hashlib.file_digest(f,'sha256').hexdigest()
        if h!=expected:raise ValueError(f'checksum failed: {rel}')
    print(f"Verified {len(manifest['files'])} files; width {manifest['width']}; no model or optimizer checkpoint.")
if __name__=='__main__':main()
