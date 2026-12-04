# Interactive app for the CAI5735 Final Project
# Author: Kenia Perez Melendez
# GitHub repository: https://github.com/Valentika/CAI5735-Final-Project-Fall-2026

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium", app_title="Beyond Accuracy: CHD Risk Model Governance")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
    return (
        DecisionTreeClassifier,
        LogisticRegression,
        RandomForestClassifier,
        StandardScaler,
        StratifiedKFold,
        confusion_matrix,
        cross_val_predict,
        make_pipeline,
        mo,
        np,
        pd,
        plt,
        roc_auc_score,
        roc_curve,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo, pd):
    # Load the course dataset and prepare it exactly as in the analysis notebook.
    _path = str(mo.notebook_location() / "public" / "framingham.csv")
    if _path.startswith("http"):
        # On GitHub Pages the browser already unzips the file, so read it as plain text
        # instead of letting pandas try to unzip it a second time.
        from pyodide.http import open_url
        raw = pd.read_csv(open_url(_path))
    else:
        raw = pd.read_csv(_path)

    PREDICTORS = ["age", "male", "sysBP", "totChol", "glucose", "cigsPerDay", "BMI"]
    RESPONSE = "TenYearCHD"
    CHOSEN_THRESHOLD = 0.15
    COLORS = {"blue": "#2a6f97", "orange": "#e07a2e", "green": "#4c956c", "gray": "#8d99ae"}

    labeled = raw.copy()
    labeled["sex"] = labeled["male"].map({1: "Male", 0: "Female"})
    labeled["age_group"] = pd.cut(labeled["age"], bins=[0, 49, 59, 120], labels=["Under 50", "50-59", "60+"])
    data = labeled.dropna(subset=PREDICTORS + [RESPONSE]).reset_index(drop=True)
    return CHOSEN_THRESHOLD, COLORS, PREDICTORS, RESPONSE, data, labeled, raw


@app.cell(hide_code=True)
def _(
    DecisionTreeClassifier,
    LogisticRegression,
    PREDICTORS,
    RESPONSE,
    RandomForestClassifier,
    StandardScaler,
    StratifiedKFold,
    cross_val_predict,
    data,
    make_pipeline,
    train_test_split,
):
    # Same split, models and settings as the analysis notebook.
    X = data[PREDICTORS]
    y = data[RESPONSE]
    X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
        X, y, data[["sex", "age_group"]], test_size=0.25, stratify=y, random_state=42
    )

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=42),
    }
    test_probs = {}
    for _name, _model in models.items():
        _model.fit(X_train, y_train)
        test_probs[_name] = _model.predict_proba(X_test)[:, 1]

    # Out-of-fold predictions for every patient, used for the fairness review.
    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_patients_cv_prob = cross_val_predict(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X, y, cv=cv_folds, method="predict_proba",
    )[:, 1]
    return all_patients_cv_prob, models, test_probs, y, y_test


@app.cell(hide_code=True)
def _(confusion_matrix, np, pd, roc_auc_score):
    def evaluate(y_true, prob, threshold=0.5):
        pred = (np.asarray(prob) >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        return {
            "accuracy": (tp + tn) / len(pred),
            "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
            "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
            "AUROC": roc_auc_score(y_true, prob),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
        }

    def group_table(y_true, prob, groups, threshold):
        y_true = np.asarray(y_true)
        prob = np.asarray(prob)
        order = list(groups.cat.categories) if hasattr(groups, "cat") else sorted(groups.unique())
        labels = np.asarray(groups.astype(str))
        rows = []
        for group in order:
            mask = labels == group
            result = evaluate(y_true[mask], prob[mask], threshold)
            rows.append({
                "group": group,
                "patients": int(mask.sum()),
                "CHD cases": int(y_true[mask].sum()),
                "actual CHD rate": y_true[mask].mean(),
                "mean predicted risk": prob[mask].mean(),
                "percent flagged": (prob[mask] >= threshold).mean(),
                "sensitivity": result["sensitivity"],
                "specificity": result["specificity"],
                "AUROC": result["AUROC"],
            })
        return pd.DataFrame(rows)

    def as_percent(table, columns):
        shown = table.copy()
        for column in columns:
            shown[column] = (shown[column] * 100).round(1).astype(str) + "%"
        return shown
    return as_percent, evaluate, group_table


@app.cell(hide_code=True)
def _(mo):
    # Navigation. This control lives in its own cell so the selected section
    # stays selected while the sliders and dropdowns in each section change.
    section = mo.ui.radio(
        options=["Overview", "Dataset", "Analysis process", "Fairness review", "Risk predictor", "Results"],
        value="Overview",
        inline=True,
    )
    return (section,)


@app.cell(hide_code=True)
def _(mo):
    # Interactive controls used in the different sections.
    model_threshold = mo.ui.slider(0.05, 0.50, step=0.01, value=0.15, label="Threshold", show_value=True, full_width=True)
    model_choice = mo.ui.dropdown(
        options=["Logistic regression", "Decision tree", "Random forest"],
        value="Logistic regression",
        label="Model",
    )
    fair_threshold = mo.ui.slider(0.05, 0.50, step=0.01, value=0.15, label="Threshold", show_value=True, full_width=True)
    fair_grouping = mo.ui.dropdown(options=["Sex", "Age group"], value="Sex", label="Compare by")

    p_age = mo.ui.slider(32, 70, value=55, label="Age", show_value=True, full_width=True)
    p_sex = mo.ui.dropdown(options=["Female", "Male"], value="Female", label="Sex")
    p_sysbp = mo.ui.slider(90, 220, value=145, label="Systolic blood pressure (mmHg)", show_value=True, full_width=True)
    p_chol = mo.ui.slider(120, 400, value=250, label="Total cholesterol (mg/dL)", show_value=True, full_width=True)
    p_glucose = mo.ui.slider(50, 250, value=90, label="Glucose (mg/dL)", show_value=True, full_width=True)
    p_cigs = mo.ui.slider(0, 60, value=10, label="Cigarettes per day", show_value=True, full_width=True)
    p_bmi = mo.ui.slider(15, 50, step=0.5, value=28, label="BMI", show_value=True, full_width=True)
    return (
        fair_grouping,
        fair_threshold,
        model_choice,
        model_threshold,
        p_age,
        p_bmi,
        p_chol,
        p_cigs,
        p_glucose,
        p_sex,
        p_sysbp,
    )


@app.cell(hide_code=True)
def _(mo):
    header = mo.md(
        r"""
        # Beyond Accuracy
        ### A Governance-Oriented Evaluation of Machine Learning Models for Coronary Heart Disease Risk Prediction

        Kenia Perez Melendez | CAI5735: Applied Data Science in Health |
        [GitHub repository](https://github.com/Valentika/CAI5735-Final-Project-Fall-2026)
        """
    )
    return (header,)


@app.cell(hide_code=True)
def _(mo):
    overview_tab = mo.md(
        r"""
        ## Research question

        **How accurately can logistic regression, a decision tree and a random forest predict 10-year
        coronary heart disease (CHD) from age, sex, systolic blood pressure, total cholesterol, glucose,
        cigarettes per day and BMI, and does that performance differ across sex and age groups?**

        ## The problem

        Heart disease is a leading cause of death in the United States, and much of it can be delayed or
        prevented when high-risk patients are identified early. Every predictor in this project comes from a
        routine visit, so a model like this could help a clinic decide who needs follow-up.

        ## Why it matters

        Most model evaluations stop at overall accuracy. In a health system, that is not enough. A model can
        look good on average and still miss more patients in one group than another. Before a risk tool goes
        into a clinical workflow, someone has to ask who it works for and who it misses.

        This project builds and compares three models, then adds a governance review: does the best model
        perform equally well for women and men, and for younger and older patients?

        **How to use this app:** use the menu above to move between sections. The Analysis process,
        Fairness review and Risk predictor sections have sliders and dropdowns you can change.
        """
    )
    return (overview_tab,)


@app.cell(hide_code=True)
def _(COLORS, PREDICTORS, RESPONSE, as_percent, data, labeled, mo, pd, plt, raw):
    _columns = pd.DataFrame(
        {
            "column": PREDICTORS + [RESPONSE],
            "description": [
                "Age in years",
                "Sex (1 = male, 0 = female)",
                "Systolic blood pressure (mmHg)",
                "Total cholesterol (mg/dL)",
                "Glucose (mg/dL)",
                "Cigarettes smoked per day",
                "Body mass index",
                "Outcome: developed CHD within 10 years (1 = yes, 0 = no)",
            ],
        }
    )

    _missing = labeled.assign(missing=labeled[PREDICTORS].isna().any(axis=1))
    _miss_sex = _missing.groupby("sex")["missing"].mean()

    _fig, _ax = plt.subplots(figsize=(6.5, 3.2))
    _rates = data.groupby(["age_group", "sex"], observed=True)[RESPONSE].mean().unstack()
    _x = range(len(_rates))
    _ax.bar([i - 0.2 for i in _x], _rates["Female"] * 100, width=0.4, label="Female", color=COLORS["orange"])
    _ax.bar([i + 0.2 for i in _x], _rates["Male"] * 100, width=0.4, label="Male", color=COLORS["blue"])
    _ax.set_xticks(list(_x), _rates.index.astype(str))
    _ax.set_ylabel("CHD rate (%)")
    _ax.set_title("10-year CHD rate by age group and sex")
    _ax.legend()
    _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()

    dataset_tab = mo.vstack([
        mo.md(
            f"""
            ## Dataset

            **Source:** provided in CAI5735: Applied Data Science in Health (Module 7 dataset, `m7_ds1.csv`).
            The data originally comes from the Framingham Heart Study, a long-running cardiovascular study of
            residents of Framingham, Massachusetts.

            The dataset has **{len(raw):,} patients**. Only **{raw[RESPONSE].mean():.1%}** developed CHD
            within 10 years, so the outcome is imbalanced. After removing patients missing one of the seven
            predictors, **{len(data):,} patients** remain.
            """
        ),
        mo.hstack([
            mo.stat(f"{len(raw):,}", label="Patients in dataset"),
            mo.stat(f"{len(data):,}", label="Patients analyzed"),
            mo.stat(f"{data[RESPONSE].mean():.1%}", label="CHD rate (patients analyzed)"),
        ], justify="start"),
        mo.md("### Columns used in the analysis"),
        _columns,
        mo.md(
            f"""
            ### Data quality finding

            Missing data was not spread evenly. **{_miss_sex['Female']:.1%} of women** were missing at least one
            predictor, compared with **{_miss_sex['Male']:.1%} of men**, mostly because glucose was missing more
            often for women. Removing these records means the model learns from relatively fewer women. From an
            HIM perspective, this is a data stewardship question that should be answered before deployment.
            """
        ),
        mo.md("### CHD rate by group"),
        _fig,
        mo.md(
            "The CHD rate ranges from about 6% in women under 50 to over 30% in men 60 and over. "
            "These different base rates matter when the same threshold is applied to everyone."
        ),
    ])
    return (dataset_tab,)


@app.cell(hide_code=True)
def _(
    COLORS,
    PREDICTORS,
    confusion_matrix,
    evaluate,
    mo,
    model_choice,
    model_threshold,
    models,
    np,
    pd,
    plt,
    roc_auc_score,
    roc_curve,
    test_probs,
    y_test,
):
    _t = model_threshold.value
    _comparison = pd.DataFrame(
        [{"model": name, **evaluate(y_test, prob, _t)} for name, prob in test_probs.items()]
    )
    _shown = _comparison[["model", "accuracy", "sensitivity", "specificity", "AUROC"]].copy()
    for _col in ["accuracy", "sensitivity", "specificity"]:
        _shown[_col] = (_shown[_col] * 100).round(1).astype(str) + "%"
    _shown["AUROC"] = _shown["AUROC"].round(3)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    _palette = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    for _color, (_name, _prob) in zip(_palette, test_probs.items()):
        _fpr, _tpr, _ = roc_curve(y_test, _prob)
        _ax1.plot(_fpr, _tpr, color=_color, label=f"{_name} ({roc_auc_score(y_test, _prob):.3f})")
    _ax1.plot([0, 1], [0, 1], linestyle="--", color=COLORS["gray"], label="Random guess")
    _ax1.set_xlabel("False positive rate (1 - specificity)")
    _ax1.set_ylabel("True positive rate (sensitivity)")
    _ax1.set_title("ROC curves on the test set (AUROC)")
    _ax1.legend(loc="lower right", fontsize=8)

    _cm = confusion_matrix(y_test, (test_probs[model_choice.value] >= _t).astype(int), labels=[0, 1])
    _ax2.imshow(_cm, cmap="Blues")
    for _i in range(2):
        for _j in range(2):
            _ax2.text(_j, _i, _cm[_i, _j], ha="center", va="center", fontsize=14,
                      color="white" if _cm[_i, _j] > _cm.max() / 2 else "black")
    _ax2.set_xticks([0, 1], ["Predicted no CHD", "Predicted CHD"])
    _ax2.set_yticks([0, 1], ["Actual no CHD", "Actual CHD"])
    _ax2.set_title(f"{model_choice.value}: confusion matrix at {_t:.2f}")
    _fig.tight_layout()

    # Logistic regression coefficients (on scaled predictors) to show what drives risk.
    _coef = models["Logistic regression"].named_steps["logisticregression"].coef_[0]
    _order = np.argsort(_coef)
    _names = {"age": "Age", "male": "Male sex", "sysBP": "Systolic BP", "totChol": "Cholesterol",
              "glucose": "Glucose", "cigsPerDay": "Cigarettes/day", "BMI": "BMI"}
    _fig2, _ax3 = plt.subplots(figsize=(6.5, 3.2))
    _ax3.barh([_names[PREDICTORS[i]] for i in _order], _coef[_order], color=COLORS["blue"])
    _ax3.axvline(0, color=COLORS["gray"], linewidth=1)
    _ax3.set_xlabel("Effect on log-odds of CHD (per 1 standard deviation)")
    _ax3.set_title("What drives the logistic regression model")
    _ax3.spines[["top", "right"]].set_visible(False)
    _fig2.tight_layout()

    _lr = _comparison.set_index("model").loc["Logistic regression"]

    analysis_tab = mo.vstack([
        mo.md(
            r"""
            ## Analysis process

            1. **Prepared the data:** selected seven routine-visit predictors, checked missing data by sex and
               age group, and removed patients missing a predictor (3,803 remain).
            2. **Split the data:** 75% training and 25% testing, stratified so both sets have a 15.4% CHD rate.
            3. **Trained three models:** logistic regression, a decision tree (4 levels) and a random forest
               (300 trees).
            4. **Evaluated each model** on the test set with a confusion matrix, accuracy, sensitivity,
               specificity, the ROC curve and AUROC.
            5. **Chose the best model and a threshold**, using cross-validation on the training set so the test
               set was not used to tune the model.
            6. **Ran a governance review** of the chosen model across sex and age groups (see Fairness review).

            ### Try it: move the threshold

            At the default threshold of 0.5, every model looks about 85% accurate but misses more than 90% of
            CHD cases. Move the slider to see how sensitivity and specificity trade off.
            """
        ),
        mo.hstack([model_threshold, model_choice], widths=[3, 1]),
        mo.hstack([
            mo.stat(f"{_lr['sensitivity']:.1%}", label="Sensitivity (logistic regression)",
                    caption=f"Caught {int(_lr['TP'])} of {int(_lr['TP'] + _lr['FN'])} CHD cases"),
            mo.stat(f"{_lr['specificity']:.1%}", label="Specificity (logistic regression)",
                    caption=f"{int(_lr['FP'])} patients flagged without CHD"),
            mo.stat(f"{_lr['accuracy']:.1%}", label="Accuracy (logistic regression)"),
        ], justify="start"),
        _shown,
        _fig,
        mo.md(
            r"""
            ### Best model: logistic regression

            - **Best ranking of patients:** highest AUROC on the test set (0.722) and in cross-validation (0.736).
            - **Explainable:** each predictor has a clear effect on risk (chart below), so a physician or auditor
              can see why a patient was flagged.
            - **Easier to govern:** a simpler model is easier to validate, document and monitor over time.

            **Chosen threshold: 0.15.** It matches the 15% base rate, so the model flags patients whose predicted
            risk is above the population average. At 0.15, the model catches about 73% of CHD cases on the test
            set instead of 10% at 0.5. For screening, missing a patient at risk costs more than an extra follow-up.
            """
        ),
        _fig2,
    ])
    return (analysis_tab,)


@app.cell(hide_code=True)
def _(COLORS, all_patients_cv_prob, as_percent, data, fair_grouping, fair_threshold, group_table, mo, np, plt, y):
    _t = fair_threshold.value
    _col = "sex" if fair_grouping.value == "Sex" else "age_group"
    _table = group_table(y, all_patients_cv_prob, data[_col], _t)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 4))
    _x = np.arange(len(_table))
    _ax1.bar(_x - 0.2, _table["sensitivity"], width=0.4, label="Sensitivity", color=COLORS["blue"])
    _ax1.bar(_x + 0.2, _table["specificity"], width=0.4, label="Specificity", color=COLORS["orange"])
    _ax1.set_xticks(_x, _table["group"])
    _ax1.set_ylim(0, 1)
    _ax1.set_title(f"Sensitivity and specificity at {_t:.2f}")
    _ax1.legend(loc="lower left")
    _ax1.spines[["top", "right"]].set_visible(False)

    _ax2.bar(_x - 0.2, _table["actual CHD rate"], width=0.4, label="Actual CHD rate", color=COLORS["gray"])
    _ax2.bar(_x + 0.2, _table["mean predicted risk"], width=0.4, label="Mean predicted risk", color=COLORS["green"])
    _ax2.set_xticks(_x, _table["group"])
    _ax2.set_title("Calibration: predicted vs. actual risk")
    _ax2.set_ylabel("Rate")
    _ax2.legend(loc="upper left")
    _ax2.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()

    _shown = as_percent(
        _table, ["actual CHD rate", "mean predicted risk", "percent flagged", "sensitivity", "specificity"]
    )
    _shown["AUROC"] = _shown["AUROC"].round(3)

    _gap = (_table["sensitivity"].max() - _table["sensitivity"].min()) * 100
    _low = _table.loc[_table["sensitivity"].idxmin(), "group"]
    _high = _table.loc[_table["sensitivity"].idxmax(), "group"]

    fairness_tab = mo.vstack([
        mo.md(
            r"""
            ## Fairness review

            This section checks whether the chosen model (logistic regression) works equally well for different
            patient groups. Results use 5-fold cross-validation, so every one of the 3,803 patients gets a
            prediction from a model that never saw them. The test set alone was too small: it showed identical
            sensitivity for women and men, which hid the gap below.
            """
        ),
        mo.hstack([fair_grouping, fair_threshold], widths=[1, 3]),
        mo.callout(
            mo.md(
                f"At a threshold of **{_t:.2f}**, sensitivity ranges from **{_table['sensitivity'].min():.1%}** "
                f"({_low}) to **{_table['sensitivity'].max():.1%}** ({_high}), a gap of **{_gap:.0f} percentage points**."
            ),
            kind="warn" if _gap >= 10 else "info",
        ),
        _fig,
        _shown,
        mo.md(
            r"""
            ### What this means

            - **The model ranks patients about equally well** within each sex (AUROC 0.735 for women and 0.721 for men).
            - **Its risk estimates are accurate for every group:** predicted risk is close to the actual CHD rate
              (right chart).
            - **The gap comes from the threshold policy.** One cutoff for everyone means groups with lower average
              risk (women, younger patients) are flagged less often, including some who do develop CHD. At 0.15,
              the model misses about 4 in 10 women who develop CHD, compared with about 2 in 10 men, and it flags
              almost every man 60 and over.

            ### Confidence intervals at the chosen threshold (0.15)

            | Group | Sensitivity (95% CI) | Specificity (95% CI) | AUROC (95% CI) |
            |---|---|---|---|
            | Female | 59.2% (53.4 to 65.1) | 75.6% (73.4 to 77.5) | 0.735 (0.704 to 0.765) |
            | Male | 79.2% (74.7 to 83.9) | 53.4% (51.0 to 56.0) | 0.721 (0.690 to 0.752) |
            | Under 50 | 32.1% (25.0 to 39.1) | 89.9% (88.6 to 91.3) | 0.686 (0.642 to 0.729) |
            | 50-59 | 75.5% (70.3 to 80.3) | 48.5% (45.3 to 51.7) | 0.680 (0.642 to 0.713) |
            | 60+ | 98.3% (96.0 to 100.0) | 7.8% (5.4 to 10.1) | 0.635 (0.585 to 0.680) |

            The sensitivity intervals for women and men do not overlap, so the sex gap is not just random variation.
            Intervals were calculated with 500 bootstrap resamples in the analysis notebook.
            """
        ),
    ])
    return (fairness_tab,)


@app.cell(hide_code=True)
def _(
    CHOSEN_THRESHOLD,
    COLORS,
    RESPONSE,
    data,
    mo,
    models,
    p_age,
    p_bmi,
    p_chol,
    p_cigs,
    p_glucose,
    p_sex,
    p_sysbp,
    pd,
    plt,
):
    _patient = pd.DataFrame([{
        "age": p_age.value,
        "male": 1 if p_sex.value == "Male" else 0,
        "sysBP": p_sysbp.value,
        "totChol": p_chol.value,
        "glucose": p_glucose.value,
        "cigsPerDay": p_cigs.value,
        "BMI": p_bmi.value,
    }])
    _risk = models["Logistic regression"].predict_proba(_patient)[0, 1]
    _flagged = _risk >= CHOSEN_THRESHOLD

    _group = "Under 50" if p_age.value <= 49 else ("50-59" if p_age.value <= 59 else "60+")
    _peer = data[(data["sex"] == p_sex.value) & (data["age_group"].astype(str) == _group)]
    _peer_rate = _peer[RESPONSE].mean()

    _all = {name: model.predict_proba(_patient)[0, 1] for name, model in models.items()}
    _fig, _ax = plt.subplots(figsize=(6.5, 2.6))
    _ax.barh(list(_all.keys()), [v * 100 for v in _all.values()],
             color=[COLORS["blue"], COLORS["orange"], COLORS["green"]])
    _ax.axvline(CHOSEN_THRESHOLD * 100, color="black", linestyle="--", label="Threshold (15%)")
    _ax.axvline(_peer_rate * 100, color=COLORS["gray"], linestyle=":", label=f"Actual rate, {p_sex.value.lower()} {_group}")
    _ax.set_xlabel("Predicted 10-year CHD risk (%)")
    _ax.set_xlim(0, max(50, max(_all.values()) * 110))
    _ax.legend(fontsize=8, loc="lower right")
    _ax.spines[["top", "right"]].set_visible(False)
    _fig.tight_layout()

    predictor_tab = mo.vstack([
        mo.md(
            r"""
            ## Patient risk predictor

            Enter a patient's information to see the predicted 10-year CHD risk from the chosen model
            (logistic regression). The default values are the example patient from the analysis:
            a 55-year-old woman.
            """
        ),
        mo.hstack([
            mo.vstack([p_age, p_sex, p_sysbp, p_chol]),
            mo.vstack([p_glucose, p_cigs, p_bmi]),
        ], widths="equal", gap=2),
        mo.hstack([
            mo.stat(f"{_risk:.1%}", label="Predicted 10-year CHD risk", caption="Logistic regression"),
            mo.stat("Flag for follow-up" if _flagged else "Not flagged", label="Classification at 0.15",
                    caption="Risk is above the 15% threshold" if _flagged else "Risk is below the 15% threshold"),
            mo.stat(f"{_peer_rate:.1%}", label=f"Actual CHD rate, {p_sex.value.lower()} {_group}",
                    caption=f"{len(_peer):,} patients in this group"),
        ], justify="start"),
        _fig,
        mo.callout(
            mo.md(
                "This tool is for education only. A flag should prompt clinical review, not replace it. "
                "As the fairness review shows, the same threshold misses more women and younger patients."
            ),
            kind="neutral",
        ),
    ])
    return (predictor_tab,)


@app.cell(hide_code=True)
def _(mo):
    results_tab = mo.md(
        r"""
        ## Results

        ### Answer to the research question

        **How accurately can the models predict 10-year CHD?** Logistic regression performed best
        (test AUROC 0.722, cross-validated AUROC 0.736), slightly ahead of the random forest (0.719) and clearly
        ahead of the decision tree (0.688). At the default threshold of 0.5, all three models were about 85%
        accurate but missed more than 90% of CHD cases. At a threshold of 0.15, logistic regression caught 72.6%
        of CHD cases with 63.5% specificity.

        **Does performance differ across sex and age groups?** Yes. The model ranks patients about equally well
        for women and men, and its risk estimates are accurate for every group. However, with one threshold for
        everyone, sensitivity is 59.2% for women vs. 79.2% for men, and 32.1% for patients under 50 vs. 98.3%
        for patients 60 and over.

        ### Governance recommendations

        - **Data stewardship:** find out why glucose is missing more often for women (11.3% vs. 6.3%) before
          the model is used.
        - **Data quality:** treat missing data as a fairness issue. Removing incomplete records dropped 12.5% of
          women compared with 7.4% of men.
        - **Information governance:** require subgroup reporting, with confidence intervals and enough patients
          per group, as part of model approval, and repeat it on a regular schedule after go-live.
        - **Clinical governance:** a flag should prompt clinical review, not replace it. A clinical committee
          should decide whether one threshold is acceptable for all patients and document who is accountable
          when the model misses a patient.

        **Recommendation:** the model is not ready for deployment as a single-threshold screening tool. A
        governed pilot with subgroup monitoring and a review of the threshold policy is a reasonable next step.

        ### Main lesson

        Accuracy alone would have told a misleading story. A model can be well built and well calibrated and still
        lead to unequal care, depending on how it is used. Subgroup evaluation should be a standard step before
        any clinical prediction model is deployed.
        """
    )
    return (results_tab,)


@app.cell(hide_code=True)
def _(
    analysis_tab,
    dataset_tab,
    fairness_tab,
    header,
    mo,
    overview_tab,
    predictor_tab,
    results_tab,
    section,
):
    _pages = {
        "Overview": overview_tab,
        "Dataset": dataset_tab,
        "Analysis process": analysis_tab,
        "Fairness review": fairness_tab,
        "Risk predictor": predictor_tab,
        "Results": results_tab,
    }
    mo.vstack([header, section, mo.md("---"), _pages[section.value]])
    return


if __name__ == "__main__":
    app.run()
