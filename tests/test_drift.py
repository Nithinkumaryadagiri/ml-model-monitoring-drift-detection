import unittest
from src.drift import make_scores,psi,ks_statistic,drift_report,monitor_features
class T(unittest.TestCase):
    def test_stable(self):
        r=drift_report(make_scores(800,0.5,0.12,1),make_scores(800,0.51,0.12,2)); self.assertEqual(r["status"],"stable")
    def test_drift(self):
        r=drift_report(make_scores(800,0.5,0.12,1),make_scores(800,0.75,0.1,3)); self.assertEqual(r["status"],"drift"); self.assertGreater(r["psi"],0.25)
    def test_ks_bounds(self):
        k=ks_statistic(make_scores(100,seed=1),make_scores(100,seed=2)); self.assertTrue(0<=k<=1)
    def test_features(self):
        out=monitor_features({"a":make_scores(200,seed=1)},{"a":make_scores(200,0.8,0.1,2)}); self.assertIn("a",out)
if __name__=="__main__": unittest.main()
