"""Integration test of component exclusion/phase-safe merge using real Rust encoder."""
import json,os,pathlib,subprocess,sys,tempfile,unittest
import chess
from tools.gpu.common import ENCODED
from tools.gpu.pack import encode_part
from tools.gpu.v17_merge import key,keys_for

ENCODER=os.environ.get('MEEPO_V17_TEST_ENCODER')

def board(moves):
    b=chess.Board()
    for move in moves.split():b.push_uci(move)
    return b
def static(b,tag,split,public=False):
    d=dict(kind='static',source='public-lichess-cc0'if public else 'original-generated',game=tag,split=split,fen=b.fen(en_passant='fen'),cp=10,wdl=None,outcome=None)
    if public:d.update(depth=24,group_unknown=True)
    return d
def rank(b,tag,split):
    cs=[]
    for i,m in enumerate(sorted(b.legal_moves,key=lambda m:m.uci())[:2]):
        leaf=b.copy(stack=False);leaf.push(m)
        lm=sorted(leaf.legal_moves,key=lambda m:m.uci())[0];leaf.push(lm)
        cs.append(dict(move=m.uci(),pv=[lm.uci()],fen=leaf.fen(en_passant='fen'),sign=1 if leaf.turn==b.turn else -1,teacher_cp=30-20*i,teacher_wdl=None))
    return dict(kind='ranking',source='original-generated',game=tag,split=split,root=b.fen(en_passant='fen'),candidates=cs,phase_group='opening')
def make_component(path,rows):
    path.mkdir()
    shards=[encode_part(path,split,ENCODER,group,split)for split,group in rows.items()]
    (path/'dataset.json').write_text(json.dumps(dict(schema=ENCODED,complete=True,shards=shards)))

@unittest.skipUnless(ENCODER and pathlib.Path(ENCODER).is_file(),'provide explicit MEEPO_V17_TEST_ENCODER to exercise real encoded component merge')
class MergeTest(unittest.TestCase):
    def test_exact_cross_component_leakage_exclusion(self):
        with tempfile.TemporaryDirectory()as t:
            d=pathlib.Path(t)
            replay={'train':[static(board('e2e4 e7e5'),'oldtrain','train')],
                    'validation':[static(board('d2d4 d7d5'),'oldval','validation')],
                    'test':[static(board('c2c4 e7e5'),'oldtest','test')]}
            deep={s:[rank(board(m),s+'rank',s)]for s,m in [('train','c2c4 c7c5'),('validation','e2e4 c7c5'),('test','d2d4 g8f6')]}
            protected={key(chess.Board().copy().fen())}
            for move in chess.Board().legal_moves:
                b=chess.Board();b.push(move);protected.add(key(b.fen()))
            benchmark=d/'bench.txt';benchmark.write_text('\n'.join(sorted(protected))+'\n')
            deepkeys=set().union(*(keys_for(r)[1]for rs in deep.values()for r in rs))
            dp=d/'deep.txt';dp.write_text('\n'.join(sorted(deepkeys))+'\n')
            # One legal eligible position, one blocked book position, one
            # deep val leaf, one prior val record. A sees only novel public.
            leaf=chess.Board(deep['validation'][0]['candidates'][0]['fen'])
            public={'train':[static(board('g2g3 d7d5'),'pubnew','train',True),
                             static(board('g1f3'),'pubbench','train',True),
                             static(leaf,'pubdeep','train',True),
                             static(board('d2d4 d7d5'),'pubold','train',True)]}
            for c,rows in [('replay',replay),('deep',deep),('public',public)]:make_component(d/c,rows)
            result=subprocess.run([sys.executable,'-m','tools.gpu.v17_merge','--replay',str(d/'replay'),'--deep',str(d/'deep'),'--public',str(d/'public'),'--encoder',ENCODER,'--benchmark-protected',str(benchmark),'--deep-protected',str(dp),'--out',str(d/'merged')],capture_output=True,text=True,check=True)
            r=json.loads((d/'merged/merge-report.json').read_text())
            self.assertEqual(r['counts']['public:train:accepted:static'],1)
            self.assertEqual(r['cross_split_position_overlap'],0)
            self.assertEqual(r['rejected_records']['public:train:benchmark_protection'],1)
            self.assertEqual(r['rejected_records']['public:train:new_deep_reservation'],1)
            self.assertEqual(r['rejected_records']['public:train:cross_split'],1)
            a=json.loads((d/'merged/A-public-replay/dataset.json').read_text());b=json.loads((d/'merged/B-full/dataset.json').read_text())
            self.assertFalse(any(x['component']=='deep'for x in a['shards']))
            self.assertEqual(b['splits']['validation']['ranking_records'],1)
            self.assertEqual(a['splits']['train']['positions'],2)
            self.assertEqual(b['splits']['train']['positions'],4)
if __name__=='__main__':unittest.main()
