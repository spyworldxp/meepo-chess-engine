"""Independent synthetic sampler tests. Repeat *presentations*, not dataset records."""
import unittest
import numpy as np
from tools.gpu.stream import Data

class FakeData(Data):
    def __init__(self):
        self.manifest={'shards':[
          {'split':'train','component':'deep','file':'d','positions':3,'records':2},
          {'split':'train','component':'replay','file':'r','positions':3,'records':2},
          {'split':'validation','component':'deep','file':'v','positions':3,'records':2},
          {'split':'test','component':'deep','file':'t','positions':3,'records':2}]}
    def load(self,entry):
        return {'cp':np.array([1,2,3],dtype='f4'),
                'wdl':np.full((3,3),-1,dtype='f4'),
                'outcome':np.full(3,np.nan,dtype='f4'),
                'sign':np.ones(3,dtype='i1'),
                'kind':np.array([0,1],dtype='u1'),
                'record_offsets':np.array([0,1,3]),
                'ids':np.arange(12,dtype='u2'), 'offsets':np.arange(0,13,2),
                'phase':np.array([24,12,12],dtype='u1'),'material':np.zeros(3,dtype='i4')}
def summary(batches):
    return [(tuple(x['cp'].tolist()),tuple(map(tuple,x['groups'].tolist()))) for x in batches]

class TestSampler(unittest.TestCase):
    def test_repeat_only_deep_train_rank_groups_and_deterministic_order(self):
        d=FakeData()
        base=list(d.batches('train',123,0,5))
        boosted=list(d.batches('train',123,0,5,deep_rank_repeats=12))
        self.assertEqual(sum(len(x['groups']) for x in base),2)
        self.assertEqual(sum(len(x['groups']) for x in boosted),13)
        self.assertEqual(sum(int(x['static'].sum())for x in boosted),2)
        self.assertEqual(sum(len(x['cp'])for x in boosted),28)
        self.assertTrue(all(b-a==2 for x in boosted for a,b in x['groups']))
        self.assertEqual(summary(boosted),summary(d.batches('train',123,0,5,deep_rank_repeats=12)))
        self.assertEqual(len(list(d.batches('validation',123,0,32))[0]['groups']),1)
        with self.assertRaises(ValueError):list(d.batches('test',123,0,32,deep_rank_repeats=2))
        with self.assertRaises(ValueError):list(d.batches('train',123,0,32,deep_rank_repeats=33))

if __name__=='__main__':unittest.main()
