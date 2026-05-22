"""
utils.py
--------
Utility helpers: train-all pipeline, metrics export, summary printing.
Run directly to train and serialise all three models:
    python src/utils.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import numpy as np
from preprocessing import DataPipeline
from models import CropClassifier, SoilClusterer, YieldPredictor

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_all(csv_path: str | None = None, verbose: bool = True) -> dict:
    """
    Full training pipeline.
    Returns a dict of all performance metrics.
    """
    # ── Data ──────────────────────────────────
    print("=" * 55)
    print(" Smart Agriculture – Training Pipeline")
    print("=" * 55)

    pipeline = DataPipeline(csv_path=csv_path)
    pipeline.load().clean()
    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = pipeline.split()
    feat_names  = pipeline.get_feature_names()
    class_names = pipeline.get_class_names()

    if verbose:
        df = pipeline.df_clean
        print(f"\n[DATA] Samples: {len(df)} | Features: {len(feat_names)} | Classes: {len(class_names)}")
        print(f"       Train: {len(X_tr)} | Test: {len(X_te)}")

    # ── Model 1 – Decision Tree ────────────────
    print("\n[1/3] Training Decision Tree Classifier …")
    clf = CropClassifier(max_depth=8)
    clf.train(X_tr, yc_tr, feat_names, class_names)
    cls_metrics = clf.evaluate(X_te, yc_te)
    clf.plot_feature_importance(save=True)
    clf.plot_confusion_matrix(X_te, yc_te, save=True)
    clf.save()
    if verbose:
        print(f"      Accuracy : {cls_metrics['accuracy']:.4f}")
        print(f"      Precision: {cls_metrics['precision']:.4f}")
        print(f"      Recall   : {cls_metrics['recall']:.4f}")
        print(f"      F1-Score : {cls_metrics['f1']:.4f}")

    # ── Model 2 – KMeans + KNN ─────────────────
    print("\n[2/3] Training KMeans Soil Clusterer …")
    clusterer = SoilClusterer(n_clusters=5)
    clus_metrics = clusterer.train(X_tr)
    clusterer.plot_clusters(X_tr, feat_names, save=True)
    clusterer.save()
    if verbose:
        print(f"      Silhouette Score: {clus_metrics['silhouette_score']:.4f}")
        print(f"      N Clusters      : {clus_metrics['n_clusters']}")

    # ── Model 3 – Linear Regression ────────────
    print("\n[3/3] Training Yield Predictor (Linear Regression) …")
    regressor = YieldPredictor()
    regressor.train(X_tr, yr_tr)
    reg_metrics = regressor.evaluate(X_te, yr_te)
    regressor.plot_residuals(save=True)
    regressor.save()
    if verbose:
        print(f"      RMSE: {reg_metrics['RMSE']:.4f}")
        print(f"      MAE : {reg_metrics['MAE']:.4f}")
        print(f"      R²  : {reg_metrics['R2']:.4f}")

    # ── Save metrics summary ───────────────────
    summary = {
        "classification": cls_metrics,
        "clustering":     clus_metrics,
        "regression":     reg_metrics,
        "class_names":    class_names,
        "feature_names":  feat_names,
    }
    with open(os.path.join(RESULTS_DIR, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[✓] All models trained and serialised.")
    print(f"[✓] Plots saved to: {os.path.abspath(RESULTS_DIR)}")
    print("=" * 55)
    return summary


# ─────────────────────────────────────────────
def print_metrics_table(summary: dict):
    """Pretty-print performance metrics to stdout."""
    print("\n╔══════════════════════════════════════╗")
    print("║  MODEL PERFORMANCE SUMMARY           ║")
    print("╠══════════════════════════════════════╣")
    print("║  Decision Tree Classifier            ║")
    for k, v in summary["classification"].items():
        print(f"║    {k:<12}: {v:.4f}               ║")
    print("╠══════════════════════════════════════╣")
    print("║  KMeans Soil Clusterer               ║")
    print(f"║    Silhouette  : {summary['clustering']['silhouette_score']:.4f}               ║")
    print("╠══════════════════════════════════════╣")
    print("║  Linear Regression (Yield)           ║")
    for k, v in summary["regression"].items():
        print(f"║    {k:<12}: {v:.4f}               ║")
    print("╚══════════════════════════════════════╝")


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else "data/Crop_recommendation.csv"
    summary = train_all(csv_path=csv_arg, verbose=True)
    print_metrics_table(summary)
