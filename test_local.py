import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from common import aggregate, write, MODES
from compare_six import compare
from policies import select
from prepare_mrcr import shorten


class LocalTests(unittest.TestCase):
    def test_exact_threshold_excludes_recent_mass(self):
        x = [0.]*4096
        x[64], x[128], x[-1] = 9.,1.,10000.
        ids,f = select(x,4096,threshold=.9)
        self.assertEqual(ids,list(range(64,128))+list(range(3584,4096)))
        self.assertEqual(f,.9)

    def test_page_boundaries(self):
        for n in range(4096,4160):
            x = [1.]*n
            ids,f = select(x,n,threshold=.9)
            self.assertEqual(len(set(ids)),2047)
            self.assertEqual(ids[-512:],list(range(n-512,n)))
            self.assertAlmostEqual(f,(2047-512-n%64)/(n-512-n%64))
            ids,_ = select(x,n,recent=0)
            self.assertLess(ids[-1],n-512)
            x[-1] = 900.
            ids,_ = select(x,n,recent=0)
            self.assertEqual(ids[-1],n-1)
            self.assertEqual(ids,sorted(set(ids)))
            self.assertEqual(len(ids),2047)

    def test_short(self):
        messages = [dict(role="user" if i%2==0 else "assistant",content=v)
                    for i,v in enumerate(["ask","one","other","long","ask","two","final"])]
        ids,needles,kept = shorten(messages,0,lambda ms: [m["content"] for m in ms]*400)
        self.assertEqual(ids[:5],["ask","one","ask","two","final"])
        self.assertEqual(needles,kept)

    def test_round_weighting(self):
        stats = aggregate([dict(rounds=[[7,7]]),dict(rounds=[[7,1],[7,1]])])
        self.assertEqual(stats["acceptance_length"],4)

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = [dict(id=i,row=i,shard="a",ids=[1],answer="pa",random_string_to_prepend="p",
                         needles=[0,2],kept=[0,2]) for i in range(2)]
            for name in ("inputs","short"):
                write(root/(name+".json"),data)
            for m in MODES:
                write(root/m/"config.json",dict(mode=m,input_hash=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()))
                for i in range(1 if m=="allpages" else 2):
                    sel = dict(calls=1,lags=[],history_read=2047,reads=[2047],coverage=[.75],last512=[512])
                    write(root/m/f"item-{i}.json",dict(id=i,text="pa",score=1.,tokens=[2],input_len=1,
                                                       rounds=[[7,5]],selection=sel))
            result = compare(root,MODES)
            self.assertEqual(result["anchor"]["completed"],1)
            self.assertEqual(result["p90_vs_anchor"]["ci95"],[0.,0.])
            self.assertTrue((root/"six_partial.csv").exists())
