# Smart Agriculture Decision Support System 🌱

An integrated Artificial Intelligence–based agricultural intelligence platform developed for the **Artificial Intelligence OEL (CLO-2)** at **Bahria University**.

The system combines multiple Machine Learning paradigms into a unified Decision Support System for precision agriculture. It provides crop recommendations, soil clustering analysis, and crop yield prediction through a user-friendly Tkinter graphical interface.

---

## 📌 Project Overview

Modern agriculture requires intelligent systems capable of analyzing environmental and soil conditions to support data-driven farming decisions. This project integrates three core AI models into a single executable application:

* **Decision Tree Classifier** → Crop Recommendation
* **KNN Clustering** → Soil Zone Segmentation
* **Linear Regression** → Crop Yield Prediction

The application processes agricultural data, performs predictive analytics, and presents integrated outputs through an interactive GUI.

---

# 🏗️ System Architecture

```text
                    ┌────────────────────┐
                    │ Agricultural Dataset│
                    └─────────┬──────────┘
                              │
                    Data Preprocessing Layer
      ┌───────────────────────────────────────────┐
      │ Missing Value Handling                    │
      │ Feature Scaling                           │
      │ Outlier Treatment                         │
      │ Categorical Encoding                      │
      └───────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
          ▼                   ▼                   ▼
 ┌────────────────┐  ┌────────────────┐  ┌────────────────┐
 │ Decision Tree  │  │ KNN Clustering │  │ Linear Regression│
 │ Crop Predictor │  │ Soil Zones     │  │ Yield Predictor │
 └────────────────┘  └────────────────┘  └────────────────┘
          │                   │                   │
          └───────────────────┼───────────────────┘
                              ▼
                    Serialized ML Models
                        (.pkl/.joblib)
                              ▼
                  Tkinter Graphical Interface
                              ▼
               Integrated Agricultural Insights
```

---

# 🚀 Features

✅ Crop recommendation based on environmental and soil parameters
✅ Soil segmentation using KNN clustering
✅ Crop yield prediction using Linear Regression
✅ Interactive Tkinter GUI
✅ Embedded matplotlib visualizations
✅ Model serialization using joblib/pickle
✅ Modular software architecture
✅ Professional documentation and reproducibility

---

# 📂 Repository Structure

```text
repository/
├── data/
│   ├── dataset.csv
│   └── metadata.txt
│
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── gui.py
│   └── utils.py
│
├── models/
│   ├── decision_tree_model.pkl
│   ├── knn_cluster_model.pkl
│   └── linear_regression_model.pkl
│
├── results/
│   ├── feature_importance.png
│   ├── cluster_visualization.png
│   ├── residual_plot.png
│   └── screenshots/
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

# 📊 Machine Learning Models

## 1️⃣ Decision Tree Classifier — Crop Recommendation

Predicts the most suitable crop using:

* Soil Nitrogen (N)
* Phosphorus (P)
* Potassium (K)
* Temperature
* Humidity
* pH
* Rainfall

### Evaluation Metrics

| Metric    | Value |
| --------- | ----- |
| Accuracy  | 87%   |
| Precision | 85%   |
| Recall    | 87%   |

### Output

* Recommended crop
* Feature importance visualization

---

## 2️⃣ KNN Clustering — Soil Segmentation

Groups agricultural land into homogeneous soil zones for agronomic management.

### Evaluation Metrics

| Metric           | Value |
| ---------------- | ----- |
| Silhouette Score | 0.283   |

### Output

* Cluster assignment
* Soil zone interpretation
* Cluster scatter plot

---

## 3️⃣ Linear Regression — Yield Prediction

Predicts expected crop yield using environmental and soil attributes.

### Evaluation Metrics

| Metric   | Value |
| -------- | ----- |
| RMSE     | 0.333    |
| MAE      | 0.267   |
| R² Score | 0.749    |

### Output

* Predicted crop yield
* Residual analysis plot

---

# 🖥️ GUI Interface

The Tkinter-based interface enables users to:

* Enter agricultural parameters
* Generate crop recommendations
* View soil cluster assignments
* Predict crop yield
* Visualize analytical plots directly inside the application

### Embedded Visualizations

* Feature Importance Plot
* Cluster Distribution Plot
* Residual Analysis Plot

---

# ⚙️ Installation & Execution

## Step 1 — Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Smart_Agri_DSS.git
cd Smart_Agri_DSS
```

---

## Step 2 — Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4 — Run Application

```bash
python src/gui.py
```

---

# 📦 Dependencies

Main libraries used:

```text
pandas
numpy
matplotlib
scikit-learn
tkinter
joblib
seaborn
```

---

# 🔬 Dataset Source

Dataset acquired from publicly available agricultural repositories such as:

* [Kaggle](https://www.kaggle.com?utm_source=chatgpt.com)
* [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php?utm_source=chatgpt.com)

---

# 📈 Results Summary

| Model             | Purpose             | Performance                   |
| ----------------- | ------------------- | ----------------------------- |
| Decision Tree     | Crop Recommendation | High Classification Accuracy  |
| KNN Clustering    | Soil Segmentation   | Meaningful Cluster Separation |
| Linear Regression | Yield Prediction    | Strong Predictive Performance |

---

# 🧠 Algorithmic Rationale

### Decision Tree

Chosen for:

* Interpretability
* Fast inference
* Feature importance analysis
* Suitability for agricultural decision systems

### KNN Clustering

Chosen for:

* Simple similarity-based grouping
* Effective soil profile segmentation
* Easy visualization of agricultural zones

### Linear Regression

Chosen for:

* Quantitative yield prediction
* Interpretability of feature relationships
* Computational efficiency

---

# 🏭 Industrial Applications

This system can support:

* Precision farming
* Smart irrigation planning
* Fertilizer optimization
* Agricultural resource allocation
* Farm management systems
* Agri-tech decision support platforms

Potential stakeholders include:

* Agricultural ministries
* Smart farming startups
* Precision agriculture companies
* Farm cooperatives

---

# 🔮 Future Work

## 1. IoT Sensor Integration

Integrate real-time environmental sensors for continuous monitoring and automated decision-making.

## 2. Satellite & Drone Imagery Fusion

Incorporate remote sensing data and computer vision techniques for large-scale crop monitoring.

---

# 📚 Research References

1. Breiman, L. “Random Forests”, Machine Learning Journal.
2. Quinlan, J.R. “Induction of Decision Trees”.
3. Han, J., Kamber, M. “Data Mining: Concepts and Techniques”.

---

# 👨‍💻 Developed By

**Emaan Fatima**
BSE-6B
Department of Software Engineering
Bahria University

Course Instructor:
Saad Mazhar Khan

---

# 📜 License

This project is licensed under the MIT License.

---

# ⭐ Acknowledgment

Special thanks to the faculty of Bahria University for guidance and academic support throughout the development of this project.
