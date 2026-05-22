# 🩺 Diabetes Risk Prediction App

An end-to-end Machine Learning web application that predicts the risk of diabetes based on patient health indicators. Built with XGBoost and deployed using Streamlit.

---

## 🚀 Live Demo
👉 [Click here to try the app](<your-streamlit-link-here>)

---

## 📌 Project Overview

Diabetes affects over **537 million people** worldwide. Early detection is critical to prevent complications. This project builds a clinical decision support tool that predicts whether a patient is at **high or low risk** of diabetes based on key health metrics.

---

## 🧠 ML Pipeline

```
Raw Data → EDA → Preprocessing → Model Training → Evaluation → Deployment
```

| Stage | Details |
|---|---|
| **EDA** | Distribution analysis, correlation heatmaps, class imbalance detection |
| **Preprocessing** | One-hot encoding, StandardScaler on numerical features |
| **Models Tried** | Logistic Regression, Random Forest, XGBoost |
| **Best Model** | XGBoost with scale_pos_weight=3 |
| **Evaluation** | Accuracy, F1 Score, Precision, Recall, ROC-AUC |
| **Deployment** | Streamlit + Streamlit Cloud |

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| **Accuracy** | 96% |
| **Precision (Diabetic)** | 81% |
| **Recall (Diabetic)** | 77% |
| **F1 Score (Diabetic)** | 79% |

---

## 📁 Project Structure

```
diabetes-prediction-app/
│
├── app.py                  # Streamlit frontend
├── train.py                # Model training script
├── diabetes.csv            # Dataset
├── requirements.txt        # Dependencies
├── .gitignore              
└── README.md               
```

---

## 📦 Dataset

- **Source**: [Kaggle — Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
- **Rows**: 100,000 patient records
- **Target**: `diabetes` (0 = No, 1 = Yes)

### Features Used

| Feature | Description |
|---|---|
| `age` | Age of the patient |
| `bmi` | Body Mass Index |
| `HbA1c_level` | Average blood sugar over 3 months |
| `blood_glucose_level` | Current blood glucose level |
| `hypertension` | Whether patient has hypertension |
| `heart_disease` | Whether patient has heart disease |
| `gender` | Male / Female / Other |
| `smoking_history` | Smoking status of patient |

---

## ⚙️ How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/mathangi/diabetes-prediction-app.git
cd diabetes-prediction-app
```

### 2. Create Virtual Environment
```bash
python -m venv diabetes_env
diabetes_env\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Model
```bash
python train.py
```

### 5. Run the App
```bash
streamlit run app.py
```

---

## 🔍 Key Learnings

- Identified and handled **class imbalance** using `scale_pos_weight` in XGBoost
- Compared **3 ML models** and selected best based on F1 Score and ROC-AUC
- Learned why **accuracy alone is misleading** for imbalanced medical datasets
- Built and deployed a **full end-to-end ML pipeline**
- Used **Pickle** to serialize and load trained models

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0-red)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.3-green)
![Pandas](https://img.shields.io/badge/Pandas-2.0-yellow)

---

## 👩‍💻 Author

**Mathangi**
- GitHub: [@mathangi](https://github.com/mathangi)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
