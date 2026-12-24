import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from pipeline import *
import unittest
class Tests(unittest.TestCase):
    def test_model_outputs(self):
        b=load_bundle()
        df=pd.read_csv(ROOT/'data'/'telco.csv')
        self.assertEqual(len(df),7032)
        self.assertNotIn('customerID',df.columns)
        for k in ['XGBoost','MLP']:
            s=predict(df.iloc[:50],b,k)
            self.assertTrue(np.all(np.isfinite(s)))
            self.assertTrue(np.all((s>=0)&(s<=1)))
            self.assertEqual(sum(map(sum,b[1]['models'][k]['confusion'])),1407)
    def test_pages_and_scenarios(self):
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=45).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        for p in ['02  Risk studio','03  Model laboratory','04  Methodology','01  Executive overview']:
            at.sidebar.radio[0].set_value(p).run()
            self.assertEqual(len(at.exception),0,str(at.exception))
            if p.startswith('02'):
                at.selectbox[0].set_value('Long-tenure contract customer').run()
                self.assertEqual(len(at.exception),0,str(at.exception))
                next(r for r in at.radio if r.label=='Prediction model').set_value('MLP').run()
                self.assertEqual(len(at.exception),0,str(at.exception))
        at.multiselect[0].set_value([]).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        self.assertTrue(len(at.warning)>0)
if __name__=='__main__':unittest.main()
