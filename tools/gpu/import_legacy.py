"""Import the pinned, original v11 label checkpoint (never weights/optimizer).
No game re-splitting, fabricated WDL/outcomes, or reconstructed node counts.
Run: python -m tools.gpu.import_legacy docs/v11-body/generated-data.zip RAW_DIR
"""
import argparse
import collections
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
import chess
from .common import SCHEMA, digest, hash_json, split_for, write_json_atomic

SOURCE = 'original-meepo-v11-labels'
ARCHIVE_SHA = '4ad17e08543a8efa137fb87680b329471c24a7cb6434f08b29f4361fe9a36e45'
ARCHIVES={ARCHIVE_SHA:'body-runs/data',
          '225c9cf8111aeaf2342738993dd45e9ac15454c968948d0f7c7c75f90c96ffb5':'training'}
LABEL_SHA = {
    'static': 'f256561cbb17a1e3ab60d0c1ee79239adc5975a8898da7c55ff8cbd32a064b98',
    'ranking': '73f37cf5a8809e52acffdf1d541244ee56ca45e04c9db924e06cad4426f4e842',
}
IDENTITY = 'meepo-v11:' + hash_json(LABEL_SHA)[:24] + ':'
LICENSE = 'Original synthetic chess games and numeric Stockfish 19 UCI labels; no third-party game corpus or networks included.'

def require(test, message):
    if not test:
        raise ValueError(message)

def convert(r, kind):
    """Keep original game and split. Root POV for ranks, static STM POV."""
    split = r['split']
    if kind == 'static':
        b = chess.Board(r['fen'])
        white_cp = r['white_cp']
        cp = white_cp * (1 if b.turn else -1)
        require(isinstance(white_cp, int) and b.is_valid() and r['teacher_cp'] == cp and abs(cp) <= 2000, 'invalid static CP/POV')
        cohort, number = r['game'].split(':')
        require(cohort == r['source'] and cohort in ('independent', 'static0', 'static1'), 'unexpected static cohort')
        require(number.isdecimal(), 'invalid static game')
        expected = 'test' if cohort == 'independent' else ('validation' if int(number) % 5 == 0 else 'train')
        require(split == expected, 'changed historical static split')
        return dict(kind=kind, source=SOURCE, game=IDENTITY + 'static:' + r['game'], split=split, fen=r['fen'],
                    cp=cp, white_cp=white_cp, nodes=None, wdl=None, outcome=None, tactical=r['tactical'])
    gid = r['game']
    require(isinstance(gid, int) and gid >= 0 and split == split_for(gid), 'changed historical ranking split')
    cand = []
    for c in r['candidates']:
        final_nodes = c['deep_nodes'] if r['deep'] else c['teacher_nodes']
        budget = 48000 if r['deep'] else 24000
        require(final_nodes >= .95*budget and c['pv_len'] == len(c['pv']), 'invalid historical search')
        cand.append(dict(move=c['move'], fen=c['leaf'], pv=c['pv'], sign=c['leaf_root_sign'],
                         teacher_cp=c['teacher_cp'], nodes=final_nodes, teacher_wdl=None))
    return dict(kind=kind, source=SOURCE, game=IDENTITY + 'ranking:' + str(gid), split=split,
                root=r['root'], mode=r['source'], deep=r['deep'], candidates=cand, outcome=None)

def run(archive, out, buckets=12):
    require(1 <= buckets <= 512, 'bucket count out of bounds')
    prefix=ARCHIVES.get(digest(archive))
    require(prefix is not None, 'expected the published original v11 label archive or checkpoint')
    out.mkdir(parents=True, exist_ok=True)
    marker = out/'legacy-import.json'
    settings = dict(accepted_archive_sha256=sorted(ARCHIVES), label_sha256=LABEL_SHA, buckets=buckets, converter_sha256=digest(__file__))
    if marker.exists():
        existing = json.loads(marker.read_text())
        require(existing['settings'] == settings, 'existing configuration differs')
        for name, h in existing['files'].items():
            require(digest(out/name) == h, 'incomplete or changed previous import')
        return existing
    provenance = dict(v11_commit='e3c7399cdb4fe623b69428713ed24b5c687a7132', **settings,
                      static_cp='side to move; checked against original white_cp',
                      ranking_cp='original teacher child score from root side, not a leaf CP target',
                      missing_static_metadata='No per-position node counts, original WDL or game result recorded.',
                      ranking_node_budget='original 24000 or 48000 per candidate; actual final nodes retained')
    with tempfile.TemporaryDirectory(prefix='legacy-import-', dir=out) as temp, zipfile.ZipFile(archive) as z:
        tmp = Path(temp)
        files=[tmp/f'legacy-{i:04d}.jsonl' for i in range(buckets)]
        from contextlib import ExitStack
        games=[{} for _ in files]; counts=[collections.Counter() for _ in files]; kinds=[collections.Counter() for _ in files]
        with ExitStack() as stack:
            w=[stack.enter_context(f.open('wb')) for f in files]
            for kind, expected in LABEL_SHA.items():
                h = hashlib.sha256()
                with z.open(f'{prefix}/{kind}.jsonl') as rows:
                    for line in rows:
                        h.update(line)
                        r = convert(json.loads(line), kind)
                        game = r['game']
                        slot = int.from_bytes(hashlib.sha256(game.encode()).digest()[:8], 'little') % buckets
                        require(games[slot].setdefault(game, r['split']) == r['split'], 'game split collision')
                        counts[slot][r['split']] += 1; kinds[slot][kind] += 1
                        w[slot].write((json.dumps(r, separators=(',', ':'))+'\n').encode())
                require(h.hexdigest() == expected, 'label source digest mismatch')
        manifests=[]
        for i, f in enumerate(files):
            if not games[i]: continue
            m=dict(schema=SCHEMA, source=SOURCE, teacher_name='Stockfish 19', license=LICENSE, fingerprint=hash_json(provenance),
                   source_provenance=provenance, counts=dict(counts[i]), kinds=dict(kinds[i]), games=games[i],
                   settings=dict(ranking_nodes=24000, ranking_deep_nodes=48000), file=f.name, sha256=digest(f))
            manifest=f.with_suffix('.manifest.json')
            write_json_atomic(manifest,m); manifests.extend([f,manifest])
        hashes={f.name:digest(f) for f in manifests}
        for f in manifests:
            os.replace(f, out/f.name)
    result=dict(settings=settings,files=hashes)
    write_json_atomic(marker, result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path);p.add_argument('--buckets',type=int,default=12)
    a=p.parse_args(); result=run(a.archive,a.out,a.buckets)
    print('Verified legacy data files:',len(result['files']))
if __name__=='__main__': main()
