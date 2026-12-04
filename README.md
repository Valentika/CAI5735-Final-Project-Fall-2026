# Beyond Accuracy: A Governance-Oriented Evaluation of Machine Learning Models for Coronary Heart Disease Risk Prediction

**Author:** Kenia Perez Melendez (solo project)
**Course:** CAI5735: Applied Data Science in Health

## Links

- **Interactive app:** https://valentika.github.io/CAI5735-Final-Project-Fall-2026/
- **Video walkthrough:** [PASTE_YOUTUBE_LINK_HERE](https://youtu.be/Q1WNan5bFBs)
- **Repository:** https://github.com/Valentika/CAI5735-Final-Project-Fall-2026

## Research question

How accurately can logistic regression, a decision tree and a random forest predict 10-year coronary heart disease (CHD) from age, sex, systolic blood pressure, total cholesterol, glucose, cigarettes per day and BMI, and does that performance differ across sex and age groups?

## Dataset

The dataset was provided in CAI5735 (Module 7 dataset, `m7_ds1.csv`) and comes from the Framingham Heart Study. It has 4,240 patients. The outcome is `TenYearCHD` (1 = developed CHD within 10 years, 0 = did not). Predictors used: `age`, `male`, `sysBP`, `totChol`, `glucose`, `cigsPerDay`, `BMI`.

## Repository contents

| File | What it is |
|------|------------|
| `final_project.py` | The marimo analysis notebook |
| `app.py` | The marimo app published to GitHub Pages |
| `public/` | Files used by the app (data) |
| `.github/workflows/` | GitHub Actions workflow that builds and deploys the app |

## How to open the notebook

1. Install Python 3.10 or later.
2. Install the packages:
   ```
   pip install marimo pandas numpy scikit-learn matplotlib
   ```
3. Clone this repository and move into it:
   ```
   git clone https://github.com/Valentika/CAI5735-Final-Project-Fall-2026.git
   cd CAI5735-Final-Project-Fall-2026
   ```
4. Make sure `framingham.csv` is in the same folder as `final_project.py`.
5. Open the notebook:
   ```
   marimo edit final_project.py
   ```
   To view it as a read-only app instead, run `marimo run final_project.py`.

## Main findings

- Logistic regression was the best model (test AUROC 0.722, cross-validated AUROC 0.736).
- At the default 0.5 threshold, all three models missed more than 90% of CHD cases. At a 0.15 threshold, logistic regression caught 72.6% of cases.
- With one threshold for everyone, sensitivity was 59.2% for women vs. 79.2% for men, and 32.1% for patients under 50 vs. 98.3% for patients 60 and over, even though the model's risk estimates were well calibrated for every group.
- Recommendation: not ready for deployment as a single-threshold screening tool; a governed pilot with subgroup monitoring is reasonable.
