import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from tools.gpu.common import ENCODED
from tools.gpu.scale_slice import assemble, filter_public


def put_json(path, obj):path.write_text(json.dumps(obj))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put_dataset(path, rows, split):
    path.mkdir();data=path/'f.npz';data.write_bytes(b'fixture')
    side=path/'f.jsonl';side.write_text(''.join(json.dumps(r)+'\n'for r in rows))
    entry=dict(file=data.name,records_file=side.name,sha256=sha(data),records_sha256=sha(side),
               positions=len(rows),records=len(rows),split=split)
    put_json(path/'dataset.json',dict(schema=ENCODED,settings=dict(architecture={'maps':42}),shards=[entry]))


class SliceTests(unittest.TestCase):
    def test_train_only_replay_and_leakage_guard(self):
        with tempfile.TemporaryDirectory()as t:
            d=Path(t); f1='8/8/8/8/8/2k5/8/K7 w - - 0 1'
            def r(game,split,fen=f1):return dict(game=game,split=split,kind='static',source='original-generated',fen=fen)
            put_dataset(d/'new',[r('a','test')],'test')
            put_dataset(d/'old-val',[r('x','validation')],'validation')
            res=assemble(d/'new',[d/'old-val'],d/'ok',[])
            self.assertEqual(res['test']['positions'],1);self.assertEqual(res['train']['positions'],0)
            put_dataset(d/'old-train',[r('z','train')],'train')
            self.assertRaises(ValueError,assemble,d/'new',[d/'old-train'],d/'reject',[])

    def test_public_dedup_and_no_old_gold(self):
        with tempfile.TemporaryDirectory()as t:
            d=Path(t);f1='8/8/8/8/8/2k5/8/K7 w - - 0 1';f2='7k/8/8/8/8/8/8/K7 w - - 0 1';f3=f2.replace(' w ',' b ')
            put_dataset(d/'old',[dict(game='g',kind='static',split='validation',fen=f1)],'validation')
            gold=d/'gold';gold.mkdir();src=d/'public';src.mkdir(); sid='x'
            put_json(src/'public-source.json',{'source_id':sid})
            f=src/'p.jsonl';f.write_text(''.join(json.dumps(dict(source='public-lichess-cc0',source_id=sid,kind='static',split='train',group_unknown=True,fen=q,depth=24))+'\n'for q in [f1,f2,f2,f3]))
            put_json(src/'p.manifest.json',dict(source='public-lichess-cc0',file=f.name,source_id=sid,sha256=sha(f)))
            ans=filter_public(src,d/'filtered',[d/'old'],gold,[],2)
            self.assertEqual([ans[k]for k in ['accepted','dropped_protected','dropped_duplicate']],[2,1,1])


if __name__=='__main__':unittest.main()
