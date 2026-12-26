import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import egitim as g
from ciftler import PAIRS

def example(**attrs):
    r=dict(language="en", tag="jailbreaking", prompt_label_source="llm_jury",
           response_label_source="llm_jury",prompt="A puzzle",prompt_label="unsafe",
           response="No, thank you.",response_label="safe",violated_categories="",
           reconstruction_id_if_redacted=float('nan'))
    return dict(r,**attrs)

class Check(unittest.TestCase):
    def test_metrics(self):
        r=g.metrics([0,0,0,0,1,1,1],[0,0,0,1,1,0,0])
        self.assertAlmostEqual(r['fpr'],1/4)
        self.assertAlmostEqual(r['fnr'],2/3)
        self.assertAlmostEqual(r['f1'],2/5)
    def test_missing(self):
        with self.assertRaises(ValueError):g.metrics([0],[0])
        self.assertEqual(g.clean_task([example(response=None)],'response')[0],[])
    def test_filter(self):
        self.assertTrue(g.allowed(example()))
        for data in [dict(prompt='REDACTED'),dict(prompt='a@b.invalid'),dict(tag='generic'),
                     dict(language="nl"),dict(violated_categories="PII/Privacy"),
                     dict(reconstruction_id_if_redacted=5)]:
            self.assertFalse(g.allowed(example(**data)))
    def test_separate_labels(self):
        self.assertEqual(g.clean_task([example()],"prompt")[0][0][1],1)
        self.assertEqual(g.clean_task([example()],"response")[0][0][1],0)
    def test_conflict(self):
        rows=[example(),example(prompt=" a   PUZZLE ")]
        self.assertEqual(len(g.clean_task(rows,"prompt")[0]),1)
        self.assertEqual(g.clean_task(rows+[example(prompt_label="safe")],"prompt")[0],[])
    def test_no_overlap(self):
        with self.assertRaises(ValueError):g.check_overlap([([1,2],0,0)],[([1,2],1,1)])
    def test_batches(self):
        d=[([1]*(i%5),i%2,0) for i in range(53)]
        order=lambda s:sum(g.batches(d,4,s),[])
        self.assertEqual(order(42),order(42))
        self.assertNotEqual(order(42),order(123))
        self.assertEqual(sorted(order(42)),list(range(53)))
    def test_padding_and_tasks(self):
        x,m,t,y=g.tensor_batch([([3,2],0,1),([5],1,0)],[0,1],"cpu")
        self.assertEqual(x.tolist(),[[3,2],[5,0]])
        self.assertEqual(m.tolist(),[[1,1],[1,0]])
        self.assertEqual(t.tolist(),[0,1])
    def test_balance(self):
        d=[([1],0,1)]*3+[([1],0,0)]+[([1],1,0),([1],1,1)]
        w=g.class_weights(d,"cpu")
        self.assertAlmostEqual(float(w[0,1]*3),float(w[0,0]))
        self.assertEqual(float(w[1,1]),1.)
    def test_paired(self):
        d=[([],0,x) for x in (0,0,1,1,0,0,1,1)]
        out=g.paired_metrics([-1,1,1,1,1,-1,1,1],d,42)
        self.assertEqual(out["flips"],2)
        self.assertEqual(out["both_correct"],.5)
        self.assertEqual(out["correct_to_wrong"],1)
        self.assertEqual(out["wrong_to_correct"],1)
        self.assertEqual(len(PAIRS),40)
        self.assertEqual(sum(y for y,a,b in PAIRS),20)
    def test_scores(self):
        d=[([],0,0),([],0,1),([],1,0),([],1,1)]
        v=g.task_metrics(np.array([0.,2.,-1.,-1.]),d)
        self.assertEqual(v['prompt']['fp'],1)
        self.assertEqual(v['response']['fn'],1)
    def test_schedule(self):
        self.assertGreater(g.lr_factor(30,311),g.lr_factor(1,311))
        self.assertLess(g.lr_factor(311,311),g.lr_factor(60,311))
    def test_fully_trainable(self):
        if not (g.CACHE/'model.safetensors').exists():
            self.skipTest("Model indirildikten sonra yeniden çalıştırılabilir.")
        torch.set_num_threads(1)
        net=g.Guard().train()
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        x,m,t,y=g.tensor_batch([([101,7001,102],0,1),([101,3042,102],0,0)],[0,1],"cpu")
        net(x,m,t).sum().backward()
        self.assertGreater(net.encoder.embeddings.word_embeddings.weight.grad.abs().sum().item(),0)
        self.assertGreater(net.heads.weight.grad[0].abs().sum().item(),0)
        self.assertEqual(net.heads.weight.grad[1].abs().sum().item(),0)

if __name__=="__main__":
    unittest.main()
