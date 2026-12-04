import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beyond Accuracy: A Governance-Oriented Evaluation of Machine Learning Models for Coronary Heart Disease Risk Prediction

    **Author:** Kenia Perez Melendez (solo project)
    **Course:** CAI5735: Applied Data Science in Health
    **GitHub repository:** https://github.com/Valentika/CAI5735-Final-Project-Fall-2026

    ## Research question

    How accurately can logistic regression, a decision tree and a random forest predict 10-year coronary heart disease (CHD) from age, sex, systolic blood pressure, total cholesterol, glucose, cigarettes per day and BMI, and does that performance differ across sex and age groups?

    ## Why this question

    Most model evaluations stop at overall accuracy. In a health system, that is not enough. A model can look good on average and still miss more patients in one group than another. Before a risk tool goes into a clinical workflow, someone has to ask who it works for and who it misses. This project builds the models first, then adds a governance review of how each model performs for men, women and different age groups.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Load libraries

    I use pandas and numpy to work with the data, scikit-learn to split the data and train the models, and marimo to build the notebook and the app.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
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
        confusion_matrix,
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
def _(mo):
    mo.md(r"""
    ## 2. Load the dataset

    The dataset was provided in CAI5735: Applied Data Science in Health (Module 7 dataset, m7_ds1.csv). The data originates from the Framingham Heart Study. Each row represents one patient, and the outcome variable is TenYearCHD, indicating whether coronary heart disease developed within 10 years (1 = yes, 0 = no). The dataset is stored as framingham.csv in the same directory as this notebook and is loaded directly from that location.
    """)
    return


@app.cell
def _(pd):
    raw = pd.read_csv("framingham.csv")
    raw.head()
    return (raw,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Dataset size and outcome balance

    Next, I check how many patients are in the dataset and how many developed CHD.
    """)
    return


@app.cell
def _(pd, raw):
    outcome_balance = pd.DataFrame(
        {
            "TenYearCHD": ["1 = developed CHD", "0 = no CHD", "Total"],
            "patients": [
                int((raw["TenYearCHD"] == 1).sum()),
                int((raw["TenYearCHD"] == 0).sum()),
                len(raw),
            ],
        }
    )
    outcome_balance["percent"] = (outcome_balance["patients"] / len(raw) * 100).round(1)
    outcome_balance
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The dataset has 4,240 patients and 16 columns. Only 644 patients (15.2%) developed CHD within 10 years, while 3,596 (84.8%) did not.

    Because so few patients have the outcome, accuracy alone will be misleading. A model that predicts "no CHD" for everyone would be about 85% accurate and still miss every patient at risk. For that reason, I also report sensitivity, specificity and AUROC.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Select predictor and response variables

    I chose seven predictors that a clinic would normally have from a routine visit: age, sex (`male`), systolic blood pressure (`sysBP`), total cholesterol (`totChol`), glucose, cigarettes per day (`cigsPerDay`) and BMI. The response is `TenYearCHD`.

    I also create two labels that are not model inputs. They are only used for the governance review: a sex label and an age group (under 50, 50 to 59, 60 and over). I did not use "over 65" as a group because only 94 patients in this dataset are older than 65, which is too few to measure performance reliably.
    """)
    return


@app.cell
def _(pd, raw):
    PREDICTORS = ["age", "male", "sysBP", "totChol", "glucose", "cigsPerDay", "BMI"]
    RESPONSE = "TenYearCHD"

    labeled = raw.copy()
    labeled["sex"] = labeled["male"].map({1: "Male", 0: "Female"})
    labeled["age_group"] = pd.cut(
        labeled["age"],
        bins=[0, 49, 59, 120],
        labels=["Under 50", "50-59", "60+"],
    )
    labeled[["age", "age_group", "male", "sex"]].head()
    return PREDICTORS, RESPONSE, labeled


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Data quality check

    From the HIM side, I always want to know what is missing before I trust any analysis. Missing data is not only a technical problem. If one group of patients is missing more data than another, removing incomplete records can quietly shrink that group and change the results of a fairness review before any model is trained.

    First, I count the missing values in each column.
    """)
    return


@app.cell
def _(pd, raw):
    missing_counts = raw.isna().sum()
    missing_table = pd.DataFrame(
        {
            "missing": missing_counts,
            "percent": (missing_counts / len(raw) * 100).round(1),
        }
    ).sort_values("missing", ascending=False)
    missing_table[missing_table["missing"] > 0]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Glucose is missing the most (388 patients, 9.2%). Education is also missing for 105 patients, but I do not use education in the models, so it will not cause anyone to be removed.

    Next, I check how many patients in each sex and age group are missing at least one of the seven predictors. These are the patients who would be removed from the analysis.
    """)
    return


@app.cell
def _(PREDICTORS, labeled, pd):
    labeled_check = labeled.assign(missing_predictor=labeled[PREDICTORS].isna().any(axis=1))

    def missing_summary(group_col, group_name):
        summary = (
            labeled_check.groupby(group_col, observed=True)["missing_predictor"]
            .agg(patients="size", rows_missing="sum")
            .reset_index()
            .rename(columns={group_col: "group"})
        )
        summary["percent_removed"] = (summary["rows_missing"] / summary["patients"] * 100).round(1)
        summary.insert(0, "grouping", group_name)
        return summary

    missing_by_group = pd.concat(
        [missing_summary("sex", "Sex"), missing_summary("age_group", "Age group")],
        ignore_index=True,
    )
    missing_by_group
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Because glucose accounts for most of the missing data, I also check whether glucose is missing more often for one sex.
    """)
    return


@app.cell
def _(labeled):
    glucose_missing_by_sex = (
        labeled.groupby("sex")["glucose"]
        .apply(lambda values: round(values.isna().mean() * 100, 1))
        .rename("glucose_missing_percent")
        .reset_index()
    )
    glucose_missing_by_sex
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Finding:** missing data is not spread evenly. 12.5% of women are missing at least one predictor, compared with 7.4% of men. Most of the gap comes from glucose, which is missing for 11.3% of women and 6.3% of men. The age groups lose a similar share of patients (10.6%, 10.6% and 8.8%).

    This matters for governance. Removing incomplete records means the model learns from relatively fewer women, and the female results in the fairness review rest on a smaller sample. In a real organization, this is a data stewardship question: why is glucose missing more often for women, and is it a documentation gap, an ordering pattern, or something else? I keep this in mind when I interpret the subgroup results later.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Remove incomplete records

    I remove only the patients who are missing one of the seven predictors. Columns I do not use, like education, do not cause a patient to be removed. This keeps as many patients as possible.

    The table below compares each sex and age group before and after removal, along with the number and rate of CHD cases that remain.
    """)
    return


@app.cell
def _(PREDICTORS, RESPONSE, labeled, pd):
    data = labeled.dropna(subset=PREDICTORS + [RESPONSE]).reset_index(drop=True)

    before_after = pd.DataFrame(
        {
            "before": labeled.groupby(["sex", "age_group"], observed=True).size(),
            "after": data.groupby(["sex", "age_group"], observed=True).size(),
            "CHD cases after": data.groupby(["sex", "age_group"], observed=True)[RESPONSE].sum(),
        }
    ).reset_index()
    before_after["CHD rate after (%)"] = (
        before_after["CHD cases after"] / before_after["after"] * 100
    ).round(1)
    before_after
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    After this step, 3,803 of 4,240 patients remain (437 removed), with 584 CHD cases.

    The table also shows how different the groups are. The CHD rate ranges from 6.0% in women under 50 to 32.5% in men 60 and over. These different base rates will affect sensitivity and specificity in each group, so I need to keep them in mind when I compare groups later.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Split into training and testing sets

    I use 75% of patients to train the models and hold back 25% to test them. The split is stratified on `TenYearCHD`, so both sets have the same share of CHD cases. I set a fixed random seed (`random_state=42`) so the results are the same every time the notebook runs.

    The sex and age group labels stay attached to each patient so I can evaluate subgroups later, but they are not used as model inputs.
    """)
    return


@app.cell
def _(PREDICTORS, RESPONSE, data, pd, train_test_split):
    X = data[PREDICTORS]
    y = data[RESPONSE]

    X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
        X,
        y,
        data[["sex", "age_group"]],
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    split_summary = pd.DataFrame(
        {
            "set": ["Training", "Testing"],
            "patients": [len(y_train), len(y_test)],
            "CHD cases": [int(y_train.sum()), int(y_test.sum())],
            "CHD rate (%)": [round(y_train.mean() * 100, 1), round(y_test.mean() * 100, 1)],
        }
    )
    split_summary
    return X, X_test, X_train, groups_test, y, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Both sets have the same CHD rate (15.4%), so the split is balanced.

    Next, I check how many CHD cases from each subgroup ended up in the test set. This tells me how much I can trust subgroup results based on the test set alone.
    """)
    return


@app.cell
def _(RESPONSE, groups_test, pd, y_test):
    test_cases = (
        pd.concat([groups_test, y_test], axis=1)
        .groupby(["sex", "age_group"], observed=True)[RESPONSE]
        .agg(patients="size", CHD_cases="sum")
        .reset_index()
    )
    test_cases
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Some subgroups have very few CHD cases in the test set, as few as 13 for women under 50. A sensitivity based on 13 patients can move by almost 8 percentage points with a single prediction.

    For the governance review, I will therefore also use 5-fold cross-validation, which gives every patient a prediction from a model that never saw them, and I will report 95% confidence intervals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Model development

    I train three classification models on the training set and evaluate each one on the test set. For each model I report:

    - a confusion matrix
    - accuracy, sensitivity and specificity
    - the ROC curve and AUROC
    - a prediction for a new patient

    To make sure all three models are evaluated the same way, I first write three helper functions. `evaluate` calculates the metrics, `metrics_table` puts them in a table, and `plot_results` draws the confusion matrix and the ROC curve side by side. I start with the default threshold of 0.5 and revisit the threshold in Section 10.
    """)
    return


@app.cell
def _(confusion_matrix, pd, plt, roc_auc_score, roc_curve):
    def evaluate(y_true, prob, threshold=0.5):
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        return {
            "accuracy": (tp + tn) / len(y_true),
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "AUROC": roc_auc_score(y_true, prob),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
        }

    def metrics_table(results, model_name):
        table = pd.DataFrame([results])
        table.insert(0, "model", model_name)
        return table.round(3)

    def plot_results(y_true, prob, model_name, threshold=0.5):
        pred = (prob >= threshold).astype(int)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax1.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax1.set_xticks([0, 1], ["Predicted no CHD", "Predicted CHD"])
        ax1.set_yticks([0, 1], ["Actual no CHD", "Actual CHD"])
        ax1.set_title(f"{model_name}: confusion matrix (threshold {threshold})")

        fpr, tpr, _ = roc_curve(y_true, prob)
        ax2.plot(fpr, tpr, label=f"AUROC = {roc_auc_score(y_true, prob):.3f}")
        ax2.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
        ax2.set_xlabel("False positive rate (1 - specificity)")
        ax2.set_ylabel("True positive rate (sensitivity)")
        ax2.set_title(f"{model_name}: ROC curve")
        ax2.legend(loc="lower right")

        fig.tight_layout()
        return fig

    return evaluate, metrics_table, plot_results


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To demonstrate classifying a new patient, I use one example patient: a 55-year-old woman with systolic blood pressure of 145, total cholesterol of 250, glucose of 90, who smokes 10 cigarettes a day and has a BMI of 28. All three models will predict her 10-year CHD risk.
    """)
    return


@app.cell
def _(pd):
    NEW_PATIENT = pd.DataFrame(
        [{"age": 55, "male": 0, "sysBP": 145, "totChol": 250,
          "glucose": 90, "cigsPerDay": 10, "BMI": 28}]
    )
    NEW_PATIENT
    return (NEW_PATIENT,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 8.1 Logistic regression

    Logistic regression is the simplest of the three models and the easiest to explain. It estimates how much each predictor raises or lowers the odds of CHD. I scale the predictors first so that variables measured in different units (like age and cholesterol) are treated fairly.
    """)
    return


@app.cell
def _(
    LogisticRegression,
    StandardScaler,
    X_test,
    X_train,
    evaluate,
    make_pipeline,
    metrics_table,
    mo,
    plot_results,
    y_test,
    y_train,
):
    lr_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr_model.fit(X_train, y_train)
    lr_prob = lr_model.predict_proba(X_test)[:, 1]
    lr_results = evaluate(y_test, lr_prob)

    mo.vstack([
        metrics_table(lr_results, "Logistic regression"),
        plot_results(y_test, lr_prob, "Logistic regression"),
    ])
    return lr_model, lr_prob


@app.cell
def _(NEW_PATIENT, lr_model, pd):
    lr_patient_risk = lr_model.predict_proba(NEW_PATIENT)[0, 1]
    pd.DataFrame({
        "model": ["Logistic regression"],
        "predicted 10-year CHD risk": [round(lr_patient_risk, 3)],
        "classification at 0.5": ["CHD" if lr_patient_risk >= 0.5 else "No CHD"],
    })
    return (lr_patient_risk,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Results:** logistic regression reached 85.1% accuracy, but this number hides the real problem. Sensitivity is only 9.6%: the model caught 14 of the 146 patients who developed CHD and missed the other 132. Specificity is 98.8%. AUROC is 0.722, which means the model does rank higher-risk patients above lower-risk patients most of the time, but the 0.5 threshold is too high to act on that ranking.

    The new patient has a predicted risk of 18.4%, so at 0.5 she is classified as "No CHD."
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 8.2 Decision tree

    A decision tree splits patients into groups using simple yes/no rules, like "systolic blood pressure above 140." It is easy to explain, which is useful for clinical review. I limit the tree to 4 levels and at least 20 patients per final group, so it learns general patterns instead of memorizing individual patients.
    """)
    return


@app.cell
def _(
    DecisionTreeClassifier,
    X_test,
    X_train,
    evaluate,
    metrics_table,
    mo,
    plot_results,
    y_test,
    y_train,
):
    dt_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_prob = dt_model.predict_proba(X_test)[:, 1]
    dt_results = evaluate(y_test, dt_prob)

    mo.vstack([
        metrics_table(dt_results, "Decision tree"),
        plot_results(y_test, dt_prob, "Decision tree"),
    ])
    return dt_model, dt_prob


@app.cell
def _(NEW_PATIENT, dt_model, pd):
    dt_patient_risk = dt_model.predict_proba(NEW_PATIENT)[0, 1]
    pd.DataFrame({
        "model": ["Decision tree"],
        "predicted 10-year CHD risk": [round(dt_patient_risk, 3)],
        "classification at 0.5": ["CHD" if dt_patient_risk >= 0.5 else "No CHD"],
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Results:** the decision tree reached 84.6% accuracy, with a sensitivity of only 2.7% (4 of 146 CHD cases) and a specificity of 99.5%. Its AUROC of 0.688 is the lowest of the three models. The ROC curve has visible steps because a tree with 4 levels can only assign a small number of different risk values.

    The new patient has a predicted risk of 22.8% and is classified as "No CHD" at 0.5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 8.3 Random forest

    A random forest builds many decision trees (here, 300) on different samples of the data and averages their predictions. This usually makes it more accurate and stable than a single tree, but harder to explain, because there is no single set of rules to show a clinician.
    """)
    return


@app.cell
def _(
    RandomForestClassifier,
    X_test,
    X_train,
    evaluate,
    metrics_table,
    mo,
    plot_results,
    y_test,
    y_train,
):
    rf_model = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_prob = rf_model.predict_proba(X_test)[:, 1]
    rf_results = evaluate(y_test, rf_prob)

    mo.vstack([
        metrics_table(rf_results, "Random forest"),
        plot_results(y_test, rf_prob, "Random forest"),
    ])
    return rf_model, rf_prob


@app.cell
def _(NEW_PATIENT, pd, rf_model):
    rf_patient_risk = rf_model.predict_proba(NEW_PATIENT)[0, 1]
    pd.DataFrame({
        "model": ["Random forest"],
        "predicted 10-year CHD risk": [round(rf_patient_risk, 3)],
        "classification at 0.5": ["CHD" if rf_patient_risk >= 0.5 else "No CHD"],
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Results:** the random forest reached 85.1% accuracy, with a sensitivity of 4.1% (6 of 146 CHD cases) and a specificity of 99.8%. Its AUROC of 0.719 is close to logistic regression.

    The new patient has a predicted risk of 22.0% and is classified as "No CHD" at 0.5.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Model comparison

    The table below compares all three models on the test set. I also add a cross-validated AUROC calculated on the training set using 5 folds. This gives a second, more stable estimate of how well each model ranks patients, because it is based on all 2,852 training patients instead of one test set.
    """)
    return


@app.cell
def _(
    X_train,
    dt_model,
    dt_prob,
    evaluate,
    lr_model,
    lr_prob,
    metrics_table,
    mo,
    pd,
    plt,
    rf_model,
    rf_prob,
    roc_auc_score,
    roc_curve,
    y_test,
    y_train,
):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_models = {"Logistic regression": lr_model, "Decision tree": dt_model, "Random forest": rf_model}
    test_probs = {"Logistic regression": lr_prob, "Decision tree": dt_prob, "Random forest": rf_prob}

    cv_probs = {
        name: cross_val_predict(model, X_train, y_train, cv=cv_folds, method="predict_proba")[:, 1]
        for name, model in all_models.items()
    }

    comparison = pd.concat(
        [metrics_table(evaluate(y_test, test_probs[name]), name) for name in all_models],
        ignore_index=True,
    )
    comparison["CV AUROC (training)"] = [round(roc_auc_score(y_train, cv_probs[name]), 3) for name in all_models]

    _fig, _ax = plt.subplots(figsize=(6, 5))
    for _name, _prob in test_probs.items():
        _fpr, _tpr, _ = roc_curve(y_test, _prob)
        _ax.plot(_fpr, _tpr, label=f"{_name} (AUROC = {roc_auc_score(y_test, _prob):.3f})")
    _ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    _ax.set_xlabel("False positive rate (1 - specificity)")
    _ax.set_ylabel("True positive rate (sensitivity)")
    _ax.set_title("ROC curves on the test set")
    _ax.legend(loc="lower right")

    mo.vstack([comparison, _fig])
    return cross_val_predict, cv_folds, cv_probs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Best model: logistic regression.** I chose it for three reasons:

    - **Best ranking of patients.** It has the highest AUROC on the test set (0.722, compared with 0.719 for the random forest and 0.688 for the decision tree) and the highest cross-validated AUROC (0.736, compared with 0.713 and 0.670).
    - **Explainable.** Each predictor has a coefficient that shows how it affects risk. From a governance point of view, this matters. When a physician or an auditor asks why a patient was flagged, there is a clear answer.
    - **Easier to monitor.** A simpler model is easier to validate, document and re-check over time.

    However, at the default threshold of 0.5, all three models miss more than 90% of CHD cases. Their high accuracy comes almost entirely from predicting "No CHD" for the 85% of patients who do not develop it. A screening tool that misses 9 out of 10 at-risk patients is not usable, so the threshold has to change.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Choosing the threshold

    I choose the threshold using the cross-validated predictions on the training set, not the test set. If I picked the threshold by looking at the test set, I would be tuning the model to the same data I use to judge it, and the results would look better than they really are.

    The table shows how accuracy, sensitivity and specificity change at different thresholds for logistic regression.
    """)
    return


@app.cell
def _(cv_probs, evaluate, pd, y_train):
    threshold_table = pd.DataFrame(
        [
            {"threshold": t, **{k: v for k, v in evaluate(y_train, cv_probs["Logistic regression"], t).items()
                                if k in ["sensitivity", "specificity", "accuracy"]}}
            for t in [0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50]
        ]
    ).round(3)
    threshold_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Chosen threshold: 0.15.**

    - **It matches the base rate.** About 15% of patients in this dataset develop CHD. A threshold of 0.15 flags any patient whose predicted risk is higher than the average risk in the population, which is a simple rule to explain to clinicians.
    - **It balances the two errors for a screening purpose.** At 0.15, cross-validated sensitivity is 69.4% and specificity is 66.4%. Lower thresholds catch more cases, but specificity drops below 60% and the number of false alarms grows quickly.
    - **The cost of each error is different.** A false positive means a follow-up visit, a lipid panel or lifestyle counseling. A false negative means a patient at risk gets no preventive care at all. For a screening tool, missing a patient is the more serious error.

    In practice, I would not let the model make this decision alone. A flag should prompt clinical review, not replace it.
    """)
    return


@app.cell
def _(
    evaluate,
    lr_patient_risk,
    lr_prob,
    metrics_table,
    mo,
    pd,
    plot_results,
    y_test,
):
    CHOSEN_THRESHOLD = 0.15
    final_results = evaluate(y_test, lr_prob, CHOSEN_THRESHOLD)

    mo.vstack([
        metrics_table(final_results, f"Logistic regression (threshold {CHOSEN_THRESHOLD})"),
        plot_results(y_test, lr_prob, "Logistic regression", CHOSEN_THRESHOLD),
        pd.DataFrame({
            "new patient": ["55-year-old woman"],
            "predicted 10-year CHD risk": [round(lr_patient_risk, 3)],
            f"classification at {CHOSEN_THRESHOLD}": ["CHD (flag for follow-up)" if lr_patient_risk >= CHOSEN_THRESHOLD else "No CHD"],
        }),
    ])
    return (CHOSEN_THRESHOLD,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Results on the test set at 0.15:** sensitivity rose from 9.6% to 72.6%. The model now catches 106 of the 146 CHD cases instead of 14. Specificity dropped to 63.5% and accuracy to 64.9%, because 294 patients without CHD are now flagged.

    This is the trade-off in plain terms: accuracy went down by 20 points, but the model went from missing almost everyone at risk to catching nearly three out of four. For a screening tool, that is the better model, even though the accuracy number looks worse.

    The new patient (predicted risk 18.4%) is now flagged for follow-up.

    These are overall results. The next question is whether this performance holds equally for men and women and across age groups, which is the focus of the governance review in Section 11.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Governance review: does the model perform equally across patient groups?

    Overall results are not enough before a model goes into a clinical workflow. In this section I check how the chosen model (logistic regression at a threshold of 0.15) performs for women and men and for each age group.

    For each group I report accuracy, sensitivity, specificity and AUROC, each with a 95% confidence interval. I calculate the intervals with bootstrapping: I resample each group's patients 500 times and recalculate the metrics each time. A wide interval means the result is uncertain, usually because the group has few CHD cases.

    The helper function below does this for any grouping.
    """)
    return


@app.cell
def _(evaluate, np, pd):
    def subgroup_metrics(y_true, prob, groups, group_col, threshold, n_boot=500, seed=42):
        rng = np.random.default_rng(seed)
        y_true = np.asarray(y_true)
        prob = np.asarray(prob)
        column = groups[group_col]
        order = list(column.cat.categories) if hasattr(column, "cat") else sorted(column.unique())
        labels = np.asarray(column.astype(str))
        rows = []
        for group in order:
            mask = labels == group
            yg, pg = y_true[mask], prob[mask]
            point = evaluate(yg, pg, threshold)
            boot = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(yg), len(yg))
                if yg[idx].min() == yg[idx].max():
                    continue
                boot.append(evaluate(yg[idx], pg[idx], threshold))
            boot = pd.DataFrame(boot)
            row = {"group": group, "patients": int(mask.sum()), "CHD cases": int(yg.sum())}
            for metric in ["accuracy", "sensitivity", "specificity", "AUROC"]:
                low, high = boot[metric].quantile([0.025, 0.975])
                row[metric] = f"{point[metric]:.3f} ({low:.3f} to {high:.3f})"
            rows.append(row)
        return pd.DataFrame(rows)

    return (subgroup_metrics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 11.1 Subgroup results on the test set

    First, I look at the test set, which is the same data used to evaluate the models in Section 8.
    """)
    return


@app.cell
def _(CHOSEN_THRESHOLD, groups_test, lr_prob, mo, subgroup_metrics, y_test):
    mo.vstack([
        mo.md("**By sex (test set)**"),
        subgroup_metrics(y_test, lr_prob, groups_test, "sex", CHOSEN_THRESHOLD),
        mo.md("**By age group (test set)**"),
        subgroup_metrics(y_test, lr_prob, groups_test, "age_group", CHOSEN_THRESHOLD),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On the test set, sensitivity is exactly the same for women and men (72.6%). If I stopped here, I would conclude there is no difference by sex.

    However, the confidence intervals are wide. For women, sensitivity could be anywhere from about 61% to 84%, because the test set has only 62 female CHD cases. The test set is simply too small to detect a difference between groups with confidence. To get a more reliable answer, I repeat the analysis using cross-validation on all 3,803 patients.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 11.2 Subgroup results with 5-fold cross-validation

    With 5-fold cross-validation, the data is split into five parts. The model is trained on four parts and predicts the fifth, and this repeats until every patient has a prediction from a model that never saw them. This means every subgroup uses all of its patients instead of only the 25% in the test set.
    """)
    return


@app.cell
def _(
    CHOSEN_THRESHOLD,
    LogisticRegression,
    StandardScaler,
    X,
    cross_val_predict,
    cv_folds,
    data,
    make_pipeline,
    mo,
    subgroup_metrics,
    y,
):
    all_patients_cv_prob = cross_val_predict(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X, y, cv=cv_folds, method="predict_proba",
    )[:, 1]
    all_groups = data[["sex", "age_group"]]

    cv_by_sex = subgroup_metrics(y, all_patients_cv_prob, all_groups, "sex", CHOSEN_THRESHOLD)
    cv_by_age = subgroup_metrics(y, all_patients_cv_prob, all_groups, "age_group", CHOSEN_THRESHOLD)

    mo.vstack([
        mo.md("**By sex (5-fold cross-validation, all patients)**"),
        cv_by_sex,
        mo.md("**By age group (5-fold cross-validation, all patients)**"),
        cv_by_age,
    ])
    return all_patients_cv_prob, cv_by_age, cv_by_sex


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **By sex:** with all patients included, a real gap appears. Sensitivity is 59.2% for women (95% CI 53.4% to 65.1%) and 79.2% for men (95% CI 74.7% to 83.9%). The intervals do not overlap. In practical terms, the model misses about 4 in 10 women who will develop CHD, compared with about 2 in 10 men.

    At the same time, AUROC is almost the same for women (0.735) and men (0.721). This means the model ranks patients equally well within each sex. The gap in sensitivity comes from using one threshold for everyone: women have a lower average risk, so fewer of them cross the 0.15 line, including some who do go on to develop CHD.

    **By age:** the differences are even larger. Sensitivity is 32.1% for patients under 50, 75.5% for ages 50 to 59 and 98.3% for 60 and over. Specificity moves in the opposite direction, from 89.9% down to 7.8%. AUROC is also lowest for patients 60 and over (0.635).

    This is an important lesson for governance: the test set alone would have hidden the sex gap. A subgroup review needs enough patients in each group to be trusted.
    """)
    return


@app.cell
def _(CHOSEN_THRESHOLD, cv_by_age, cv_by_sex, np, plt):
    def point_and_error(table, metric):
        values = table[metric].str.extract(r"([\d.]+) \(([\d.]+) to ([\d.]+)\)").astype(float)
        return values[0], [values[0] - values[1], values[2] - values[0]]

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for _ax, _table, _title in [(_axes[0], cv_by_sex, "By sex"), (_axes[1], cv_by_age, "By age group")]:
        _x = np.arange(len(_table))
        for _offset, _metric in [(-0.2, "sensitivity"), (0.2, "specificity")]:
            _point, _err = point_and_error(_table, _metric)
            _ax.bar(_x + _offset, _point, width=0.4, yerr=_err, capsize=4, label=_metric.capitalize())
        _ax.set_xticks(_x, _table["group"])
        _ax.set_ylim(0, 1)
        _ax.set_title(f"{_title} (threshold {CHOSEN_THRESHOLD})")
    _axes[0].set_ylabel("Rate (with 95% confidence interval)")
    _axes[0].legend(loc="lower left")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 11.3 Are the predicted risks accurate for each group?

    A model can have different sensitivity across groups for two very different reasons. Either its risk estimates are wrong for some groups, or the estimates are right but one threshold affects groups differently. To tell these apart, I compare the average predicted risk with the actual CHD rate in each group (this is called calibration). I also show what percent of each group gets flagged at 0.15.
    """)
    return


@app.cell
def _(CHOSEN_THRESHOLD, RESPONSE, all_patients_cv_prob, data):
    calibration = (
        data.assign(predicted_risk=all_patients_cv_prob)
        .groupby(["sex", "age_group"], observed=True)
        .agg(patients=(RESPONSE, "size"), actual_CHD_rate=(RESPONSE, "mean"), mean_predicted_risk=("predicted_risk", "mean"))
        .reset_index()
    )
    calibration["percent flagged"] = (
        data.assign(flagged=all_patients_cv_prob >= CHOSEN_THRESHOLD)
        .groupby(["sex", "age_group"], observed=True)["flagged"].mean().values
    )
    calibration.round(3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The model's risk estimates are accurate in every group. The average predicted risk is within about 2 percentage points of the actual CHD rate for all six groups (for example, 5.8% predicted vs. 6.0% actual for women under 50, and 34.4% vs. 32.5% for men 60 and over).

    So the model is not "wrong" about any group. The disparity comes from the threshold policy. With one cutoff for everyone:

    - Only 2.4% of women under 50 are flagged, so almost every young woman who develops CHD is missed.
    - 98.9% of men 60 and over are flagged, so the flag gives almost no information for this group. It works more like an age rule than a risk assessment.

    This is a key governance finding. Fairness problems do not only come from the algorithm. They can also come from how the organization decides to use the algorithm's output.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 11.4 Two caveats

    - **Age is both a predictor and a grouping variable.** Within one age group, age varies much less, so the model loses one of its strongest signals. Some of the lower AUROC within age groups is expected for this reason and is not necessarily unfair.
    - **Base rates differ.** The CHD rate ranges from 6.0% (women under 50) to 32.5% (men 60 and over). With any single threshold, groups with lower base rates will tend to have lower sensitivity. This explains the pattern, but it does not make it acceptable in practice.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12. Governance discussion

    **Data stewardship.** Glucose was missing for 11.3% of women and 6.3% of men. Before deployment, the organization should find out why. If glucose is ordered or documented less often for women, the model learns from fewer women and the problem continues once the model is live.

    **Data quality.** Removing incomplete records dropped 12.5% of women compared with 7.4% of men. Data quality is not neutral. Missing data can shape who the model learns from before any modeling begins.

    **Information governance.** Overall performance hid two problems: a 20-point sensitivity gap between women and men, and a threshold that flags almost all older patients. An organization should require subgroup reporting, with confidence intervals and enough patients per group, as part of model approval, and should repeat it on a regular schedule after go-live.

    **Clinical governance.** A risk flag should prompt clinical review, not replace it. Before deployment, a clinical committee should decide whether a single threshold is acceptable or whether thresholds should be reviewed by age and sex, and it should document who is accountable when the model misses a patient.

    **Recommendation:** this model is not ready for deployment as a single-threshold screening tool. It is reasonable to continue with a governed pilot that includes subgroup monitoring, a review of the threshold policy, and follow-up on the missing glucose data.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 13. Conclusion

    **How accurately can the models predict 10-year CHD?** Logistic regression performed best (test AUROC 0.722, cross-validated AUROC 0.736), slightly ahead of the random forest and clearly ahead of the decision tree. At the default threshold, all three models missed more than 90% of CHD cases. At a threshold of 0.15, logistic regression caught 72.6% of cases with 63.5% specificity.

    **Does performance differ across sex and age groups?** Yes. The model ranks patients about equally well for women and men, and its risk estimates are accurate for every group. However, with one threshold for everyone, sensitivity is 59.2% for women vs. 79.2% for men, and 32.1% for patients under 50 vs. 98.3% for patients 60 and over.

    The main lesson is that accuracy alone would have told a misleading story. A model can be well built and well calibrated and still lead to unequal care, depending on how it is used. Subgroup evaluation should be a standard step before any clinical prediction model is deployed.
    """)
    return


if __name__ == "__main__":
    app.run()
