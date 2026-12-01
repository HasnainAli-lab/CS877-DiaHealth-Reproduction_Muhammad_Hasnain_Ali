# CS877 Project: Diabetes Risk Prediction Reproduction & Evaluation

**Author:** Muhammad Hasnain Ali ([HasnainAli-lab](https://github.com/HasnainAli-lab))  
**Repository:** `CS877-DiaHealth-Reproduction_Muhammad_Hasnain_Ali`  

This repository contains the reproduction, methodological data-leakage audit, robustness experiments, and Streamlit deployment prototype for the paper:

> **Machine Learning-Based Diabetes Risk Prediction via DiaHealth Dataset with Explainable AI and Streamlit Deployment**  
> *Future Internet* (MDPI), 2026, 18(6), 331 · DOI: `10.3390/fi18060331`

---

## Project Overview

1. **Exact Reproduction**: Replicates Tables 2, 3, and 5 and Figures 2–6 of the original study using the DiaHealth dataset (`5,437` patients; `6.33%` diabetic) and the authors' 9-feature pipeline.
2. **Data Leakage Audit (Novelty)**: Demonstrates that applying SMOTE across the entire dataset prior to the 80:20 train-test split inflates Tuned Random Forest performance. Evaluating strictly on held-out real patients (splitting first, applying SMOTE only to training folds) drops Tuned Random Forest F1 from **94.5% ± 0.5%** to **35.1% ± 4.0%** across 15 random seeds.
3. **Cost-Sensitive Thresholding & Stress Testing**: Evaluates probability threshold tuning on training folds (`F1: 40.3% ± 1.5%`) and tests model stability under synthetic Gaussian noise and missing clinical values.
4. **Streamlit Deployment**: Includes an interactive web prototype (`app.py`) for local inference.

---

## Key Results Summary

### Tuned Model Accuracy (Paper Table 5 vs. Reproduction)
| Model | Paper Acc (%) | Reproduced Acc (%) | Gap (pts) |
| :--- | :---: | :---: | :---: |
| Logistic Regression (LR) | 77.09 | 77.09 | 0.00 |
| K-Nearest Neighbors (KNN) | 93.18 | 93.18 | 0.00 |
| Support Vector Machine (SVM) | 90.53 | 90.53 | 0.00 |
| Decision Tree (DT) | 86.51 | 86.70 | +0.19 |
| Random Forest (RF) | 94.80 | 94.85 | +0.05 |

### Leakage Audit (15 Seeds, Tuned Random Forest, Authors' 9 Features)
| Evaluation Pipeline | Accuracy (%) | Diabetic Class F1 (%) |
| :--- | :---: | :---: |
| **Authors' Order** (SMOTE $\rightarrow$ Split) | 94.42 ± 0.48 | 94.5 ± 0.5 |
| **Leakage-Free Order** (Split $\rightarrow$ SMOTE on train) | 89.25 ± 1.18 | 35.1 ± 4.0 |

---

## Repository Contents

```text
├── README.md
├── UPdated_Project_.ipynb                                                        # Full Colab notebook with saved outputs & logs
├── Diabetes_Final_Data_V2.csv                                                    # DiaHealth dataset (5,437 rows, 15 columns)
├── Machine Learning-Based Diabetes Risk Prediction via DiaHealth Dataset...pdf   # Reference paper
├── app.py                                                                        # Streamlit web app prototype
├── requirements.txt                                                              # Python dependencies
└── .gitignore
```

---

## How to Run

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/HasnainAli-lab/CS877-DiaHealth-Reproduction_Muhammad_Hasnain_Ali.git
cd CS877-DiaHealth-Reproduction_Muhammad_Hasnain_Ali
pip install -r requirements.txt
```

### 2. Run the Experiments (Notebook)
Open `UPdated_Project_.ipynb` in Google Colab or Jupyter Notebook and run all cells from top to bottom (`Runtime > Run all`).
- **Step 1**: Dataset summary, class balance, and baseline Random Forest.
- **Step 2 & 2b**: Exact reproduction of Tables 2, 3, and 5 and 15-seed leakage comparison.
- **Step 3**: Reproduces Figures 2–6 (histograms, scaling/tuning charts, confusion matrix, LIME) and exports `model.pkl`.
- **Step 4**: Novelty experiments (leakage-free CV, probability threshold tuning, and noise/missing-value stress tests).
- **Step 5**: Deliverable 2 metrics (headline gap, seed variation, hyperparameter sensitivity, and ablation study).
- **Step 6**: Generates `app.py` and `model.pkl` for local deployment.

### 3. Launch the Streamlit App Locally
After generating `model.pkl` from Step 3 of the notebook and placing it in the root folder alongside `app.py`:
```bash
streamlit run app.py
```

> **Disclaimer**: `app.py` is a university course research prototype and is not intended for clinical or medical diagnosis.
