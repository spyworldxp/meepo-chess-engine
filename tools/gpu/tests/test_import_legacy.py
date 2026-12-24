import copy
import unittest
import chess
from tools.gpu.import_legacy import convert

class LegacyFixtureTests(unittest.TestCase):
    def test_static_pov_and_no_invented_measurements(self):
        b=chess.Board();b.push_uci('e2e4')
        r=dict(fen=b.fen(),white_cp=77,teacher_cp=-77,game='static0:12',source='static0',split='train',tactical=False)
        out=convert(r,'static')
        self.assertEqual(out['cp'],-77)
        self.assertTrue(all(out[k] is None for k in ('nodes','wdl','outcome')))
        with self.assertRaises(ValueError):
            convert(dict(r,teacher_cp=77),'static')
        with self.assertRaises(ValueError):
            convert(dict(r,split='test'),'static')

    def test_rank_uses_final_nodes_and_root_cp(self):
        c=dict(move='e2e4',leaf='x',pv=['e7e5'],pv_len=1,leaf_root_sign=1,
               teacher_cp=62,teacher_nodes=24012,deep_nodes=48015)
        r=dict(game=100000,split='test',root='x',source='mixed',deep=True,candidates=[c])
        out=convert(r,'ranking')['candidates'][0]
        self.assertEqual((out['teacher_cp'],out['nodes'],out['sign']),(62,48015,1))
        shallow=copy.deepcopy(r);shallow['deep']=False;shallow['candidates'][0]['deep_nodes']=0
        self.assertEqual(convert(shallow,'ranking')['candidates'][0]['nodes'],24012)
        bad=copy.deepcopy(r);bad['candidates'][0]['deep_nodes']=100
        with self.assertRaises(ValueError):convert(bad,'ranking')
