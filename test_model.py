import unittest
import pandas as pd
from model import train,preset,predict,FEATURES
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.models,cls.results,*_=train()
    def test_presets(self):
        for k in ['On-time','Revolving','Repeated delays']: self.assertEqual(set(preset(k)),set(FEATURES))
    def test_predictions(self):
        for m,c,t,*_ in self.models.values():
            self.assertTrue(0<=predict(m,c,pd.DataFrame([preset('Revolving')]))<=1); self.assertTrue(0<t<1)
    def test_metrics(self): self.assertEqual(len(self.results),6); self.assertTrue(self.results.auc.between(0,1).all())
if __name__=='__main__': unittest.main()
