"""Step 2: predict who will miss the next payment, and choose a cut-off by cost.

Rules followed here:
- The test set (20%) is used once, at the end.
- The cut-off is chosen on training data only, from out-of-fold predictions.
- Sex, marital status, age and education are left out of the model. Their effect on
  accuracy is measured, and results are checked by group afterwards.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BLUE, GREY, MONTHS, ORANGE, RESULTS, load, save

SEED = 42
COST_MISSED, COST_FALSE_ALARM = 5, 1  # assumption: a missed default costs 5x a false alarm
PERSONAL = ["sex", "marriage", "age", "education"]


def add_features(df):
    """Turn six months of history into a few measures a credit analyst would use."""
    out = df.copy()
    status = df[[f"status_{m}" for m in MONTHS]]
    out["months_late"] = (status > 0).sum(axis=1)
    out["worst_status"] = status.max(axis=1)
    out["utilization"] = df["bill_sep"] / df["credit_limit"]
    out["avg_utilization"] = df[[f"bill_{m}" for m in MONTHS]].mean(axis=1) / df["credit_limit"]
    # the September payment goes towards the August bill
    out["share_of_bill_paid"] = (df["paid_sep"] / df["bill_aug"].clip(lower=1)).clip(0, 1)
    out["paid_vs_limit"] = df[[f"paid_{m}" for m in MONTHS]].sum(axis=1) / df["credit_limit"]
    return out


def cost(y, flagged, missed=COST_MISSED):
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return fn * missed + fp * COST_FALSE_ALARM


def best_cutoff(y, p, missed=COST_MISSED):
    grid = np.arange(0.02, 0.91, 0.01)
    return float(grid[np.argmin([cost(y, p >= c, missed) for c in grid])])


df = add_features(load())
y = df["defaulted"]
X_all = df.drop(columns=["id", "defaulted"])
X = X_all.drop(columns=PERSONAL)
train, test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=SEED)
y_tr, y_te = y[train], y[test]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def boosted():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                          min_samples_leaf=50, l2_regularization=1.0, random_state=SEED)


models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Gradient boosting": boosted(),
}

rows, test_p, cutoffs, oof = [], {}, {}, {}
for name, m in models.items():
    oof[name] = cross_val_predict(m, X.loc[train], y_tr, cv=cv, method="predict_proba")[:, 1]
    cutoffs[name] = best_cutoff(y_tr, oof[name])
    m.fit(X.loc[train], y_tr)
    p = test_p[name] = m.predict_proba(X.loc[test])[:, 1]
    flagged = p >= cutoffs[name]
    tn, fp, fn, tp = confusion_matrix(y_te, flagged).ravel()
    rows.append({"model": name, "cv_auc": roc_auc_score(y_tr, oof[name]), "test_auc": roc_auc_score(y_te, p),
                 "test_avg_precision": average_precision_score(y_te, p), "test_brier": brier_score_loss(y_te, p),
                 "cutoff": cutoffs[name], "caught": tp, "missed": fn, "false_alarms": fp,
                 "recall": tp / (tp + fn), "precision": tp / (tp + fp), "cost": cost(y_te, flagged)})

# Simple rule a bank could use with no model at all: flag anyone currently late.
rule = (df.loc[test, "status_sep"] > 0)
tn, fp, fn, tp = confusion_matrix(y_te, rule).ravel()
rows.append({"model": "Rule: flag anyone late now", "caught": tp, "missed": fn, "false_alarms": fp,
             "recall": tp / (tp + fn), "precision": tp / (tp + fp), "cost": cost(y_te, rule)})
rows.append({"model": "Flag nobody", "caught": 0, "missed": int(y_te.sum()), "false_alarms": 0,
             "recall": 0.0, "cost": cost(y_te, np.zeros(len(y_te), bool))})
table = pd.DataFrame(rows).round(4)
table.to_csv(RESULTS / "model_comparison.csv", index=False)
print(table.to_string(index=False))

best = "Gradient boosting"
p, cut = test_p[best], cutoffs[best]
flagged = p >= cut
default_flag = p >= 0.5

# How much do the personal details add?
auc_personal = roc_auc_score(y_te, boosted().fit(X_all.loc[train], y_tr).predict_proba(X_all.loc[test])[:, 1])

# Does the cut-off depend on the cost assumption?
sens = []
for ratio in [2, 3, 5, 8, 10]:
    c = best_cutoff(y_tr, oof[best], ratio)
    f = p >= c
    sens.append({"missed_default_cost_vs_false_alarm": ratio, "cutoff": round(c, 2),
                 "recall": round(f[y_te == 1].mean(), 3), "share_flagged": round(f.mean(), 3)})
sens = pd.DataFrame(sens)
sens.to_csv(RESULTS / "cost_sensitivity.csv", index=False)
print("\n", sens.to_string(index=False))

# Group check on the test set (these columns were never shown to the model).
g = df.loc[test, ["sex", "age"]].assign(y=y_te, flagged=flagged)
g["group"] = g["sex"].map({1: "Men", 2: "Women"})
g2 = g.assign(group=pd.cut(g["age"], [20, 29, 39, 49, 100], labels=["Age 21-29", "Age 30-39", "Age 40-49", "Age 50+"]).astype(str))
fair = pd.concat([g, g2]).groupby("group").apply(lambda d: pd.Series({
    "clients": len(d), "default_rate": d["y"].mean(), "flagged_rate": d["flagged"].mean(),
    "recall": d.loc[d["y"] == 1, "flagged"].mean(), "false_alarm_rate": d.loc[d["y"] == 0, "flagged"].mean()}),
    include_groups=False).round(3)
fair.to_csv(RESULTS / "group_check.csv")
print("\n", fair.to_string())

imp = permutation_importance(models[best], X.loc[test], y_te, scoring="roc_auc", n_repeats=10, random_state=SEED)
imp = pd.Series(imp.importances_mean, X.columns).sort_values(ascending=False)
imp.round(5).rename("auc_drop").to_csv(RESULTS / "feature_importance.csv")

summary = {"test_clients": len(test), "test_defaults": int(y_te.sum()),
           "auc_without_personal_details": round(roc_auc_score(y_te, p), 4),
           "auc_with_personal_details": round(auc_personal, 4),
           "cutoff": round(cut, 2), "cost_at_chosen_cutoff": int(cost(y_te, flagged)),
           "cost_at_0.50_cutoff": int(cost(y_te, default_flag)),
           "recall_at_0.50": round(float(default_flag[y_te == 1].mean()), 3)}
(RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
print("\n", json.dumps(summary, indent=2))

# ---------- charts ----------
colors = {"Logistic regression": ORANGE, "Gradient boosting": BLUE}
fig, ax = plt.subplots(figsize=(6.4, 5.4))
for name, pr in test_p.items():
    fpr, tpr, _ = roc_curve(y_te, pr)
    ax.plot(fpr, tpr, color=colors[name], lw=2, label=f"{name} (AUC {roc_auc_score(y_te, pr):.3f})")
ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Guessing (AUC 0.500)")
ax.set(xlabel="Good payers wrongly flagged", ylabel="Defaulters caught", title="Model comparison on unseen clients")
ax.legend(frameon=False, loc="lower right")
save(fig, "roc_curve.png")

grid = np.arange(0.02, 0.91, 0.01)
costs = [cost(y_te, p >= c) for c in grid]
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.plot(grid, costs, color=BLUE, lw=2)
for c, label, dx, dy in [(cut, f"Chosen cut-off {cut:.2f}", 0.03, -420), (0.5, "Usual 0.50 cut-off", 0.03, -420)]:
    v = cost(y_te, p >= c)
    ax.plot(c, v, "o", ms=9, color=ORANGE, mec="#ffffff", mew=2)
    ax.text(c + dx, v + dy, f"{label}\ncost {v:,}", va="center")
ax.set_ylim(0, max(costs) * 1.08)
ax.set(xlabel="Cut-off: flag a client when predicted risk is at least this",
       ylabel="Total cost (1 = one false alarm)", title="The usual 0.50 cut-off is an expensive choice")
save(fig, "cost_by_cutoff.png")

nice = {"status_sep": "Latest repayment status", "months_late": "Months late in last six", "worst_status": "Worst status in last six",
        "credit_limit": "Credit limit", "paid_vs_limit": "Six-month payments vs limit", "utilization": "Share of limit used",
        "avg_utilization": "Average share of limit used", "share_of_bill_paid": "Share of last bill paid"}
for m, full in zip(MONTHS, ["September", "August", "July", "June", "May", "April"]):
    nice.setdefault(f"status_{m}", f"{full} repayment status")
    nice[f"bill_{m}"], nice[f"paid_{m}"] = f"{full} bill", f"{full} payment"
top = imp.head(8)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.barh([nice[i] for i in top.index], top.values, color=BLUE, height=0.6)
for i, v in enumerate(top.values):
    ax.text(v + top.max() * 0.01, i, f"{v:.3f}", va="center", fontsize=10)
ax.set(xlabel="Drop in AUC when this input is shuffled", title="What the model relies on most")
ax.grid(axis="y", visible=False)
save(fig, "feature_importance.png")

fig, ax = plt.subplots(figsize=(5.8, 5.2))
obs, pred = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
ax.plot([0, 0.8], [0, 0.8], color=GREY, lw=1, ls="--", label="Perfect match")
ax.plot(pred, obs, "o-", color=BLUE, lw=2, ms=8, label="Gradient boosting")
ax.set(xlabel="Predicted risk", ylabel="Share who actually defaulted", title="Predicted risk matches reality closely")
ax.legend(frameon=False)
save(fig, "calibration.png")
