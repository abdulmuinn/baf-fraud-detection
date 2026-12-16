"""Tes pencatatan metrik BAF tanpa retraining / MLflow server."""
import json
import tempfile
import unittest
from pathlib import Path
from mlflow_tracking import prepare_runs

class MLflowTrackingTests(unittest.TestCase):
    def test_selected_model_only_receives_final_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "reports"
            d.mkdir()
            (d / "metrics.json").write_text(json.dumps({
                "source": "BAF Base.csv",
                "split": {"train_months": [0, 1], "dev_month": 2, "final_month": 3},
                "model_selected_on_dev": "HistGradientBoosting",
                "max_fpr": 0.05,
                "dev": {"threshold": 0.743},
                "final_month3": {"threshold": 0.743, "TPR": 0.69, "FPR": 0.087,
                    "fraud_precision": 0.07, "roc_auc": 0.91, "TP": 10,
                    "FP": 20, "FN": 5, "TN": 100, "n": 135,
                    "fraud_n": 15, "fraud_rate": 15 / 135},
                "final_fpr_within_limit": False,
            }), encoding="utf-8")
            (d / "model_comparison_dev.csv").write_text(
                "model,training_seconds,n,fraud_n,fraud_rate,TP,FP,TN,FN,TPR,FPR,fraud_precision,roc_auc,threshold\n"
                "LogisticRegression,6,100,10,0.1,5,3,87,5,0.5,0.033,0.625,0.8,0.8\n"
                "HistGradientBoosting,3,100,10,0.1,6,4,86,4,0.6,0.044,0.6,0.9,0.743\n",
                encoding="utf-8",
            )
            runs, report = prepare_runs(root)
            self.assertEqual(len(runs), 2)
            self.assertNotIn("final_fpr", runs[0]["metrics"])
            self.assertAlmostEqual(runs[1]["metrics"]["final_fpr"], 0.087)
            self.assertFalse(report["final_fpr_within_limit"])
if __name__ == "__main__":
    unittest.main()
