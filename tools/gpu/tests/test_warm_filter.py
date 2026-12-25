import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from tools.gpu.filter_warm_cohort import canonical, positions, run


class FilterTests(unittest.TestCase):
    def test_full_row_rejection_for_overlapping_leaf(self):
        n = '8/8/8/8/8/2k5/8/K7 w - - 0 1'
        other = '7k/8/8/8/8/8/8/K7 w - - 0 1'
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            raw = d/'raw'; raw.mkdir()
            base = d/'base'; base.mkdir()
            before = base/'known.jsonl'
            before.write_text(json.dumps(dict(kind='static',fen=n,game='old'))+'\n')
            h = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
            (base/'dataset.json').write_text(json.dumps({'shards':[dict(records_file=before.name,records_sha256=h(before))]}))
            src = raw/'raw-0000000.jsonl'
            rows = [dict(kind='ranking',root=other,candidates=[dict(fen=n)],game='new',split='test'),
                    dict(kind='static',fen=other,game='new2',split='train')]
            src.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (raw/'raw-0000000.manifest.json').write_text(json.dumps(dict(source='original-generated',file=src.name,sha256=h(src))))
            a=run(base, raw, d/'out', 1)
            self.assertEqual((a['raw_records'],a['retained'],a['dropped_prior_position']),(2,1,1))
            self.assertEqual(json.loads((d/'out'/src.name).read_text()),rows[1])
            self.assertEqual(json.loads((d/'out'/'raw-0000000.manifest.json').read_text())['parent_raw_sha256'],h(src))
            self.assertRaises(ValueError,run,base,raw,d/'other',2)

    def test_counters_and_illegal_en_passant_are_not_new_positions(self):
        a='rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1'
        self.assertEqual(canonical(a),canonical(a.replace('e3 0 1','- 19 55')))
        self.assertEqual(len(positions(dict(kind='ranking',root=a,candidates=[dict(fen=a)]))),2)


if __name__=='__main__':unittest.main()
