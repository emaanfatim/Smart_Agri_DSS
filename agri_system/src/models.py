"""
models.py
---------
Algorithmic Core for the Smart Agriculture Decision Support System.
Implements Decision Tree Classifier, KNN Clustering, and Linear Regression.
All models are serialised to disk for GUI reuse.
"""

import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, confusion_matrix,
)

MODELS_DIR  = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════
#  1. Decision Tree Classifier
# ══════════════════════════════════════════════════════
class CropClassifier:
    """Decision Tree for crop recommendation."""

    def __init__(self, max_depth: int = 8, random_state: int = 42):
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            criterion="gini",
            random_state=random_state,
        )
        self.metrics: dict = {}
        self.feature_names: list = []
        self.class_names: list   = []

    def train(self, X_train, y_train,
              feature_names: list, class_names: list) -> dict:
        self.feature_names = feature_names
        self.class_names   = class_names
        self.model.fit(X_train, y_train)
        return self.metrics

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.model.predict(X_test)
        self.metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall":    recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1":        f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }
        return self.metrics

    def predict(self, X) -> str:
        idx = self.model.predict(X)[0]
        return self.class_names[idx]

    # ── Plots ──────────────────────────────────
    def plot_feature_importance(self, save: bool = True) -> plt.Figure:
        importances = self.model.feature_importances_
        indices     = np.argsort(importances)[::-1]
        sorted_feat = [self.feature_names[i] for i in indices]
        sorted_imp  = importances[indices]

        fig, ax = plt.subplots(figsize=(7, 4))
        colors  = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_feat)))
        bars    = ax.barh(sorted_feat[::-1], sorted_imp[::-1], color=colors[::-1])
        ax.set_xlabel("Gini Importance", fontsize=10)
        ax.set_title("Decision Tree – Feature Importance", fontsize=12, fontweight="bold")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        plt.tight_layout()
        if save:
            fig.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
        return fig

    def plot_confusion_matrix(self, X_test, y_test, save: bool = True) -> plt.Figure:
        y_pred = self.model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                    xticklabels=self.class_names, yticklabels=self.class_names, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix – Crop Classifier", fontsize=12, fontweight="bold")
        plt.tight_layout()
        if save:
            fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
        return fig

    def save(self, path: str | None = None):
        path = path or os.path.join(MODELS_DIR, "decision_tree.pkl")
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | None = None) -> "CropClassifier":
        path = path or os.path.join(MODELS_DIR, "decision_tree.pkl")
        return joblib.load(path)


# ══════════════════════════════════════════════════════
#  2. KNN Clustering  (KMeans used for unsupervised
#     segmentation; KNN used for cluster assignment
#     of new samples)
# ══════════════════════════════════════════════════════
CLUSTER_PROFILES = {
    0: "High-fertility loam – suitable for intensive crops (maize, wheat).",
    1: "Sandy low-nutrient soil – legumes and drought-resistant crops preferred.",
    2: "Clay-rich high-moisture – ideal for rice and aquatic crops.",
    3: "Balanced medium-fertility – versatile; suitable for mixed farming.",
    4: "Alkaline low-phosphorus – pomegranate and citrus perform well.",
}

class SoilClusterer:
    """KMeans soil segmentation + KNN cluster assignment for new samples."""

    def __init__(self, n_clusters: int = 5, k: int = 5, random_state: int = 42):
        self.n_clusters   = n_clusters
        self.kmeans       = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.knn_assign   = KNeighborsClassifier(n_neighbors=k)
        self.metrics: dict = {}
        self.labels_: np.ndarray | None = None

    def train(self, X_train) -> dict:
        self.labels_ = self.kmeans.fit_predict(X_train)
        # Train KNN to assign clusters to unseen samples
        self.knn_assign.fit(X_train, self.labels_)
        sil = silhouette_score(X_train, self.labels_)
        self.metrics = {"silhouette_score": sil, "n_clusters": self.n_clusters}
        return self.metrics

    def predict(self, X) -> int:
        return int(self.knn_assign.predict(X)[0])

    def get_profile(self, cluster_id: int) -> str:
        return CLUSTER_PROFILES.get(cluster_id,
               f"Cluster {cluster_id}: Consult a local agronomist for detailed guidance.")

    # ── Plots ──────────────────────────────────
    def plot_clusters(self, X_train, feature_names: list,
                      save: bool = True) -> plt.Figure:
        """2-D scatter of first two principal features, coloured by cluster."""
        fig, ax = plt.subplots(figsize=(7, 5))
        palette = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
        for cid in range(self.n_clusters):
            mask = self.labels_ == cid
            ax.scatter(X_train[mask, 0], X_train[mask, 1],
                       c=[palette[cid]], label=f"Cluster {cid}",
                       alpha=0.6, edgecolors="none", s=25)
        ax.set_xlabel(feature_names[0]); ax.set_ylabel(feature_names[1])
        ax.set_title("KMeans Soil Cluster Distribution", fontsize=12, fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.7)
        plt.tight_layout()
        if save:
            fig.savefig(os.path.join(RESULTS_DIR, "cluster_scatter.png"), dpi=150)
        return fig

    def save(self, path: str | None = None):
        path = path or os.path.join(MODELS_DIR, "soil_clusterer.pkl")
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | None = None) -> "SoilClusterer":
        path = path or os.path.join(MODELS_DIR, "soil_clusterer.pkl")
        return joblib.load(path)


# ══════════════════════════════════════════════════════
#  3. Linear Regression – Yield Prediction
# ══════════════════════════════════════════════════════
class YieldPredictor:
    """Linear Regression for crop yield prediction (tonnes/ha)."""

    def __init__(self):
        self.model    = LinearRegression()
        self.metrics: dict = {}

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.model.predict(X_test)
        rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
        mae    = mean_absolute_error(y_test, y_pred)
        r2     = r2_score(y_test, y_pred)
        self.metrics = {"RMSE": rmse, "MAE": mae, "R2": r2}
        self._y_test  = y_test
        self._y_pred  = y_pred
        return self.metrics

    def predict(self, X) -> float:
        return float(self.model.predict(X)[0])

    def confidence_bounds(self, X, z: float = 1.96) -> tuple[float, float]:
        """Approximate 95 % prediction interval using residual std."""
        if hasattr(self, "_y_test"):
            residual_std = np.std(self._y_test - self._y_pred)
        else:
            residual_std = 0.3          # fallback
        pred  = self.predict(X)
        return pred - z * residual_std, pred + z * residual_std

    # ── Plots ──────────────────────────────────
    def plot_residuals(self, save: bool = True) -> plt.Figure:
        residuals = self._y_test - self._y_pred
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        # Residual vs Fitted
        axes[0].scatter(self._y_pred, residuals, alpha=0.45, s=20, color="#2e8b57")
        axes[0].axhline(0, color="red", linewidth=1.2, linestyle="--")
        axes[0].set_xlabel("Fitted Values (t/ha)"); axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs Fitted", fontweight="bold")

        # Distribution of residuals
        axes[1].hist(residuals, bins=30, color="#2e8b57", edgecolor="white", alpha=0.85)
        axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Frequency")
        axes[1].set_title("Residual Distribution", fontweight="bold")

        plt.suptitle("Linear Regression – Residual Analysis", fontsize=12, fontweight="bold")
        plt.tight_layout()
        if save:
            fig.savefig(os.path.join(RESULTS_DIR, "residual_plot.png"), dpi=150)
        return fig

    def save(self, path: str | None = None):
        path = path or os.path.join(MODELS_DIR, "yield_predictor.pkl")
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | None = None) -> "YieldPredictor":
        path = path or os.path.join(MODELS_DIR, "yield_predictor.pkl")
        return joblib.load(path)
