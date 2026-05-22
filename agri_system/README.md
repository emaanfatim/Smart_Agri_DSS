# 🌾 Smart Agriculture Decision Support System

> **A multi-model AI pipeline integrating Decision Tree Classification, KNN Clustering, and Linear Regression into a single production-grade agricultural intelligence platform.**

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                 Smart Agri Decision Support System          │
├───────────────┬──────────────────────┬──────────────────────┤
│  Data Layer   │    Model Layer       │  Presentation Layer  │
│               │                      │                      │
│ preprocessing │ Decision Tree  ──────┤                      │
│ .py           │ (Crop Recommend.)    │  gui.py (Tkinter)    │
│               │                      │  ─ Slider inputs     │
│ Raw CSV /     │ KMeans + KNN ────────┤  ─ Prediction output │
│ Synthetic     │ (Soil Clustering)    │  ─ Matplotlib plots  │
│ Generator     │                      │    embedded inline   │
│               │ Linear Regression ───┤                      │
│               │ (Yield Prediction)   │                      │
└───────────────┴──────────────────────┴──────────────────────┘
         ↓ Serialized via joblib ↓
    models/  decision_tree.pkl
             soil_clusterer.pkl
             yield_predictor.pkl
```

---

## Installation & Execution

### Prerequisites
- Python 3.11+
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/smart-agri-dss.git
cd smart-agri-dss

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train all models (generates serialized .pkl files + evaluation plots)
python src/utils.py

# 5. Launch the GUI
python src/gui.py
```

> **Note:** If you have a real Kaggle crop dataset, place it at `data/crop_data.csv` before running `utils.py`. The system auto-detects it; otherwise a 2200-sample synthetic dataset is generated.

---

## Dataset

| Feature | Description | Unit |
|---------|-------------|------|
| N | Nitrogen content | kg/ha |
| P | Phosphorus content | kg/ha |
| K | Potassium content | kg/ha |
| temp | Mean temperature | °C |
| hum | Relative humidity | % |
| ph | Soil pH | — |
| rain | Monthly rainfall | mm |
| **crop** | Target: crop label | categorical |
| **yield** | Target: crop yield | t/ha |

**Preprocessing steps:** duplicate removal → median imputation → IQR outlier capping → StandardScaler normalization → stratified 80/20 train-test split.

---

## Algorithmic Rationale

### 1. Decision Tree Classifier (Crop Recommendation)
- **Why:** Interpretable, no feature-scaling dependency, handles multiclass natively.
- `max_depth=8`, Gini criterion.
- **Metrics:** Accuracy, Precision, Recall, F1 (weighted).

### 2. KMeans + KNN (Soil Profile Segmentation)
- **Why:** KMeans provides unsupervised zone discovery; KNN assigns new samples to discovered clusters in O(1) after training.
- `n_clusters=5`, Euclidean distance.
- **Metrics:** Silhouette Score.

### 3. Linear Regression (Yield Prediction)
- **Why:** Baseline quantitative estimator; coefficients are directly interpretable by agronomists.
- **Metrics:** RMSE, MAE, R².

---

## Performance Summary

| Model | Metric | Value |
|-------|--------|-------|
| Decision Tree | Accuracy | 0.9977 |
| Decision Tree | Precision (weighted) | 0.9978 |
| Decision Tree | Recall (weighted) | 0.9977 |
| Decision Tree | F1 (weighted) | 0.9977 |
| KMeans | Silhouette Score | 0.3376 |
| Linear Regression | RMSE | 0.3126 |
| Linear Regression | MAE | 0.2573 |
| Linear Regression | R² | 0.9128 |

---

## Repository Structure

```
repository/
├── data/                  # Dataset and metadata
├── src/
│   ├── preprocessing.py   # Data engineering layer
│   ├── models.py          # Three ML models + serialisation
│   ├── gui.py             # Tkinter GUI
│   └── utils.py           # Training pipeline + metrics export
├── models/                # Serialised .pkl artifacts
├── results/               # Evaluation plots + metrics JSON
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Industrial Application

This system translates directly to **precision farming management tools** deployable on farm-level tablets or edge devices:

1. **Field Zoning** – The soil clusterer maps heterogeneous farm zones, enabling variable-rate fertiliser application, reducing input costs by 15–30% (industry benchmarks).
2. **Crop Planning** – The classifier recommends optimal crops per zone, replacing trial-and-error with data-driven decisions.
3. **Yield Forecasting** – The regression module feeds into supply-chain planning, insurance underwriting, and commodity trading desks.

Lightweight serialised models (< 5 MB total) meet IoT edge deployment constraints without GPU requirements.

---

## Future Work

1. **IoT Sensor Integration** – Replace manual slider inputs with live MQTT streams from in-field NPK and moisture sensors (e.g., via ESP32 microcontrollers). Real-time retraining via online learning (SGD) would keep models calibrated seasonally.

2. **Ensemble Deep Learning & Satellite Imagery Fusion** – Replace the single Decision Tree with a Random Forest or XGBoost ensemble, augmented with multispectral NDVI indices extracted from Sentinel-2 satellite tiles. This fusion approach has demonstrated 4–8% absolute accuracy gains in recent agri-AI literature.

---

## License

MIT License — see `LICENSE` for details.
