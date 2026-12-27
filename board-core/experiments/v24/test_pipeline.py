"""Small CPU-only protocol checks; full evidence uses real engines and GPU."""
import unittest
from pathlib import Path
import chess,numpy as np
import distill as d
class PilotProtocol(unittest.TestCase):
    def setUp(self):
        self.r={'id':'seed','fen':chess.STARTING_FEN,'split':'train','group':'opening'}
        self.v={t:{'cp':50,'mate':None,'bestmove':'e2e4'} for t in d.TEACHERS}
    def test_aspiration_bounds_are_not_mate_values(self):
        cal={t:dict(x=[0,100],y=[0,100]) for t in d.TEACHERS}
        for t in d.TEACHERS:
            self.assertGreater(d.val({'cp':None,'mate':2},t,cal),.99)
            self.assertLess(d.val({'cp':None,'mate':-2},t,cal),-.99)
            self.assertEqual(d.val({'cp':0,'mate':None},t,cal),0)
            self.assertAlmostEqual(d.val({'cp':60,'mate':None},t,cal),-d.val({'cp':-60,'mate':None},t,cal))
    def test_train_only_calibration(self):
        row=(self.r,self.v); orig=d.calibrate([row])
        self.assertEqual(d.calibrate([row,({**self.r,'split':'test'},{t:{**x,'cp':-999} for t,x in self.v.items()})]),orig)
        for t in d.TEACHERS:
            self.assertTrue(all(i<=j for i,j in zip(orig[t]['y'],orig[t]['y'][1:])))
    def test_majority_move_not_stockfish_vote(self):
        for t in d.TEACHERS[1:]:self.v[t]['bestmove']='d2d4'
        hi,lo,w=d.pair(self.r,self.v,d.TEACHERS);b=chess.Board();b.push_uci('d2d4');self.assertEqual(hi,b.fen())
        self.assertGreater(w,0);self.assertNotEqual(hi,lo)
        sfhi,_,_=d.pair(self.r,self.v,('stockfish',));b=chess.Board();b.push_uci('e2e4');self.assertEqual(sfhi,b.fen());self.assertNotEqual(sfhi,hi)
    def test_duplicate_feature_canonical_orientation(self):
        b=chess.Board();b.push_uci('e2e4')
        def k(f):return d.feat_key(d.encode(f)[0][None,0,:])[0]
        self.assertEqual(k(b.fen()),k(b.mirror().fen()))
        self.assertEqual(k(b.fen()),k(b.transform(chess.flip_horizontal).fen()))
        self.assertNotEqual(k(b.fen()),k(chess.STARTING_FEN))
if __name__=='__main__':unittest.main()
