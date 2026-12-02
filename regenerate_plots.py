"""
Regenerate the confusion matrix grid and ROC curve chart so they are
color-coordinated with the dashboard's own "Vitals" design system
(warm paper background, deep teal ink, ochre/brick/sky/sage accents -
the same palette defined in static/script.js's COLORS object).

Reuses the already-trained models saved in all_models.joblib, so there
is no need to retrain anything.

Usage:
    python regenerate_plots.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CSV_PATH = "project4.csv"
BUNDLE_PATH = "all_models.joblib"
CONFUSION_MATRIX_CHART_PATH = "confusion_matrices.png"
ROC_CHART_PATH = "roc_curves.png"

# ---- Dashboard "Vitals" palette (mirrors COLORS in static/script.js) ----
PAPER       = "#F5F2EA"
SURFACE     = "#FFFFFF"
SURFACE_2   = "#FBF9F4"
LINE        = "#E4DECE"
INK         = "#23261F"
INK_SOFT    = "#6B6759"
TEAL        = "#1F4A46"
TEAL_DEEP   = "#16332F"
SAGE        = "#7C9885"
OCHRE       = "#D08A3E"
BRICK       = "#B85C4E"
BRICK_SOFT  = "#E7C9C2"
SKY         = "#5B7C99"

# Same ordering the dashboard uses for its own categorical charts
MODEL_ACCENTS = [TEAL, SAGE, OCHRE, BRICK, SKY, TEAL_DEEP]

plt.rcParams["font.family"] = "serif"
plt.rcParams["text.color"] = INK
plt.rcParams["axes.edgecolor"] = LINE
plt.rcParams["axes.labelcolor"] = INK_SOFT
plt.rcParams["xtick.color"] = INK_SOFT
plt.rcParams["ytick.color"] = INK_SOFT


def log(msg):
    print(msg, flush=True)


log("Loading bundle...")
bundle = joblib.load(BUNDLE_PATH)
le = bundle["_label_encoder_baseline"]
accuracy_results = bundle["_accuracy_results"]

log("Loading data...")
df = pd.read_csv(CSV_PATH)

# ---- Recreate the baseline (4-feature) test split ----
df_baseline = df.copy()
df_baseline["risk_class"] = pd.cut(
    df_baseline["mental_health_risk"], bins=[0, 3, 6, 10], labels=["Low", "Medium", "High"]
)
feature_cols = ["stress_score", "anxiety_score", "depression_score", "financial_stress_score"]
X_base = df_baseline[feature_cols]
y_base = df_baseline["risk_class"]
y_base_enc = le.transform(y_base)

X_base_train, X_base_test, y_base_train, y_base_test = train_test_split(
    X_base, y_base_enc, test_size=0.2, random_state=42, stratify=y_base_enc
)

baseline_pipe = bundle["Baseline Logistic Regression (4 features)"]
y_base_pred = baseline_pipe.predict(X_base_test)
y_base_score = baseline_pipe.predict_proba(X_base_test)
baseline_labels_sorted = sorted(set(y_base_test) | set(y_base_pred))

plot_store = {
    "Baseline Logistic Regression (4 features)": {
        "y_true": y_base_test,
        "y_pred": y_base_pred,
        "labels": baseline_labels_sorted,
        "display_labels": le.inverse_transform(baseline_labels_sorted),
        "y_true_for_roc": y_base_test,
        "y_score": y_base_score,
        "roc_classes": list(le.inverse_transform(baseline_pipe.named_steps["clf"].classes_)),
    }
}

# ---- Recreate the full-feature test split ----
def bin_risk(x):
    if x <= 4:
        return "Low"
    elif x <= 7:
        return "Medium"
    else:
        return "High"

df["risk_category"] = df["mental_health_risk"].apply(bin_risk)
drop_cols = ["participant_id", "mental_health_risk", "risk_category", "survey_date"]
X = df.drop(columns=drop_cols)
y = df["risk_category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model_names = ["Logistic Regression", "Decision Tree", "Random Forest",
               "Gradient Boosting", "K-Nearest Neighbors"]

for name in model_names:
    pipe = bundle[name]
    y_pred = pipe.predict(X_test)
    y_score = pipe.predict_proba(X_test)
    model_labels = sorted(y.unique().tolist())
    plot_store[name] = {
        "y_true": y_test,
        "y_pred": y_pred,
        "labels": model_labels,
        "display_labels": model_labels,
        "y_true_for_roc": y_test,
        "y_score": y_score,
        "roc_classes": list(pipe.classes_),
    }
    log(f"Reconstructed predictions for {name}")

# =========================================================================
# Graph: Confusion matrix grid, color-coordinated with the dashboard.
# Each model gets its own paper->accent gradient built from the same
# palette the dashboard uses elsewhere (teal / sage / ochre / brick / sky
# / teal-deep), on the dashboard's warm paper background.
# =========================================================================
log("\n=== Generating dashboard-matched confusion matrices ===")

def paper_to_color_cmap(hex_color, name):
    return LinearSegmentedColormap.from_list(name, [SURFACE_2, hex_color])

cmaps = [paper_to_color_cmap(c, f"vitals_{i}") for i, c in enumerate(MODEL_ACCENTS)]

n_models = len(plot_store)
n_cols = 3
n_rows = (n_models + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 5.5 * n_rows))
fig.patch.set_facecolor(PAPER)
axes = np.atleast_1d(axes).flatten()

for idx, (ax, (name, data)) in enumerate(zip(axes, plot_store.items())):
    ax.set_facecolor(SURFACE)
    accent = MODEL_ACCENTS[idx % len(MODEL_ACCENTS)]
    cm_ = confusion_matrix(data["y_true"], data["y_pred"], labels=data["labels"])
    cm_norm = cm_.astype(float) / cm_.sum(axis=1, keepdims=True)

    im = ax.imshow(cm_norm, cmap=cmaps[idx % len(cmaps)], vmin=0, vmax=1)

    n_classes = cm_.shape[0]
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(data["display_labels"], fontfamily="sans-serif", fontsize=10)
    ax.set_yticklabels(data["display_labels"], fontfamily="sans-serif", fontsize=10)
    ax.set_xlabel("Predicted label", fontfamily="sans-serif")
    ax.set_ylabel("True label", fontfamily="sans-serif")
    ax.set_title(f"{name}\nAcc: {accuracy_results[name]*100:.1f}%",
                 fontsize=12, fontweight="bold", color=TEAL_DEEP, pad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor(LINE)

    thresh = 0.55
    for i in range(n_classes):
        for j in range(n_classes):
            value = cm_norm[i, j]
            text_color = SURFACE if value > thresh else INK
            ax.text(j, i, f"{cm_[i, j]}\n({value*100:.1f}%)",
                     ha="center", va="center", color=text_color,
                     fontsize=9, fontfamily="sans-serif")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8, colors=INK_SOFT)
    cbar.outline.set_edgecolor(LINE)

for ax in axes[len(plot_store):]:
    ax.axis("off")

fig.suptitle("Confusion Matrices — All Models (row-normalized)",
             fontsize=17, fontweight="bold", color=TEAL_DEEP, y=1.02)
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_CHART_PATH, dpi=150, bbox_inches="tight", facecolor=PAPER)
plt.close()
log(f"Saved confusion matrix grid: {CONFUSION_MATRIX_CHART_PATH}")

# =========================================================================
# Graph: ROC curves (macro-average, one-vs-rest), built with matplotlib.pyplot,
# color-coordinated with the dashboard's own accent palette and warm paper
# background/gridlines.
# =========================================================================
log("\n=== Generating dashboard-matched ROC curves (pyplot) ===")

fig, ax = plt.subplots(figsize=(9.5, 7.5))
fig.patch.set_facecolor(PAPER)
ax.set_facecolor(SURFACE)

for i, (name, data) in enumerate(plot_store.items()):
    classes = data["roc_classes"]
    y_true_raw = data["y_true_for_roc"]
    y_score = data["y_score"]

    y_true_bin = label_binarize(y_true_raw, classes=classes)
    if y_true_bin.shape[1] == 1:
        y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

    fpr_dict, tpr_dict = {}, {}
    for j in range(y_true_bin.shape[1]):
        fpr_dict[j], tpr_dict[j], _ = roc_curve(y_true_bin[:, j], y_score[:, j])

    all_fpr = np.unique(np.concatenate([fpr_dict[j] for j in fpr_dict]))
    mean_tpr = np.zeros_like(all_fpr)
    for j in fpr_dict:
        mean_tpr += np.interp(all_fpr, fpr_dict[j], tpr_dict[j])
    mean_tpr /= len(fpr_dict)

    macro_auc = auc(all_fpr, mean_tpr)
    color = MODEL_ACCENTS[i % len(MODEL_ACCENTS)]
    ax.plot(all_fpr, mean_tpr, color=color, lw=3, alpha=0.95,
            label=f"{name} (AUC = {macro_auc:.3f})")
    ax.fill_between(all_fpr, mean_tpr, alpha=0.10, color=color)

ax.plot([0, 1], [0, 1], color=INK_SOFT, linestyle="--", lw=1.5, label="Chance (AUC = 0.500)")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("False Positive Rate", fontsize=12, fontfamily="sans-serif", color=INK_SOFT)
ax.set_ylabel("True Positive Rate", fontsize=12, fontfamily="sans-serif", color=INK_SOFT)
ax.set_title("ROC Curves (Macro-Average, One-vs-Rest) — All Models",
             fontsize=16, fontweight="bold", color=TEAL_DEEP, pad=14)
ax.grid(True, color=LINE, linestyle="-", linewidth=0.8, alpha=0.8)
for spine in ax.spines.values():
    spine.set_edgecolor(LINE)
legend = ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95,
                    facecolor=SURFACE_2, edgecolor=LINE)
for text in legend.get_texts():
    text.set_fontfamily("sans-serif")
    text.set_color(INK)
plt.tight_layout()
plt.savefig(ROC_CHART_PATH, dpi=150, bbox_inches="tight", facecolor=PAPER)
plt.close()
log(f"Saved ROC curve chart: {ROC_CHART_PATH}")

log("\nDone.")
