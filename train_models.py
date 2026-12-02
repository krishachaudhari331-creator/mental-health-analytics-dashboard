"""
Mental Health Risk Classification - All-in-One
--------------------------------------------------------
Trains 6 models (your original 4-feature baseline + 5 full-feature
classifiers) to predict mental health risk category (Low/Medium/High),
saves all of them into one bundle, and generates 3 graphs:
  1. Accuracy comparison bar chart
  2. Confusion matrix grid
  3. ROC curves (macro-average, one-vs-rest) for all models, each in a
     different color

Usage:
    python train_models.py
"""

import time
import json
import traceback
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc,
)
import matplotlib.pyplot as plt
import matplotlib.cm as cm

CSV_PATH = "project4.csv"
OUTPUT_BUNDLE = "all_models.joblib"
ACCURACY_CHART_PATH = "model_accuracy_comparison.png"
CONFUSION_MATRIX_CHART_PATH = "confusion_matrices.png"
ROC_CHART_PATH = "roc_curves.png"


def log(msg):
    print(msg, flush=True)


# ===== SECTION 0: Your original 4-feature baseline =====
log("=== SECTION 0: Quick baseline (Logistic Regression, 4 features) ===")

df_baseline = pd.read_csv(CSV_PATH)
df_baseline['risk_class'] = pd.cut(
    df_baseline['mental_health_risk'], bins=[0, 3, 6, 10], labels=['Low', 'Medium', 'High']
)

feature_cols = ['stress_score', 'anxiety_score', 'depression_score', 'financial_stress_score']
X_base = df_baseline[feature_cols]
y_base = df_baseline['risk_class']

le = LabelEncoder()
y_base_enc = le.fit_transform(y_base)

base_scaler = StandardScaler()
X_base_scaled = base_scaler.fit_transform(X_base)

X_base_train, X_base_test, y_base_train, y_base_test = train_test_split(
    X_base_scaled, y_base_enc, test_size=0.2, random_state=42, stratify=y_base_enc
)

baseline_model = LogisticRegression(max_iter=1000)
baseline_model.fit(X_base_train, y_base_train)
y_base_pred = baseline_model.predict(X_base_test)
y_base_score = baseline_model.predict_proba(X_base_test)

baseline_accuracy = accuracy_score(y_base_test, y_base_pred)
log(f"Baseline Accuracy: {baseline_accuracy:.4f}")
log(classification_report(y_base_test, y_base_pred, target_names=le.classes_))

baseline_labels_sorted = sorted(set(y_base_test) | set(y_base_pred))

plot_store = {
    "Baseline Logistic Regression (4 features)": {
        "y_true": y_base_test,
        "y_pred": y_base_pred,
        "labels": baseline_labels_sorted,
        "display_labels": le.inverse_transform(baseline_labels_sorted),
        "y_true_for_roc": y_base_test,
        "y_score": y_base_score,
        "roc_classes": list(le.inverse_transform(baseline_model.classes_)),
    }
}

# ===== SECTION 1: Full pipeline - all features, 5 models =====
log("\n=== SECTION 1: Full pipeline (all features, 5 models) ===")

log("Loading data...")
df = pd.read_csv(CSV_PATH)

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

cat_cols = ["gender", "country", "occupation", "sleep_quality", "exercise_frequency",
            "social_support", "therapy_history", "family_history_mental_illness"]
num_cols = [c for c in X.columns if c not in cat_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
log(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

model_defs = {
    "Logistic Regression": LogisticRegression(max_iter=300),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=40, max_depth=12, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(max_iter=80, max_depth=6, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
}

KNN_SAMPLE_SIZE = 20000

bundle = {}
accuracy_results = {}

for name, model in model_defs.items():
    try:
        t0 = time.time()
        pipe = Pipeline([("prep", preprocess), ("clf", model)])

        if name == "K-Nearest Neighbors":
            sub_idx = X_train.sample(n=KNN_SAMPLE_SIZE, random_state=42).index
            pipe.fit(X_train.loc[sub_idx], y_train.loc[sub_idx])
        else:
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_score = pipe.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        elapsed = time.time() - t0

        log(f"\n=== {name} ===")
        log(f"Accuracy: {acc:.4f}  (time={elapsed:.1f}s)")
        log(classification_report(y_test, y_pred))

        accuracy_results[name] = acc
        bundle[name] = pipe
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

    except Exception as e:
        log(f"{name} FAILED: {e}")
        log(traceback.format_exc())

# ===== SECTION 3: Save bundle =====
bundle["Baseline Logistic Regression (4 features)"] = Pipeline(
    [("scaler", base_scaler), ("clf", baseline_model)]
)
accuracy_results["Baseline Logistic Regression (4 features)"] = baseline_accuracy
bundle["_label_encoder_baseline"] = le

bundle["_accuracy_results"] = accuracy_results
bundle["_info"] = {
    "target": "risk_category (Low/Medium/High, binned from mental_health_risk: <=4 Low, 5-7 Medium, >=8 High)",
    "usage": 'bundle = joblib.load("all_models.joblib"); model = bundle["Gradient Boosting"]; model.predict(new_df)',
}

joblib.dump(bundle, OUTPUT_BUNDLE)
log(f"\nSaved all 6 models + results into: {OUTPUT_BUNDLE}")
log(json.dumps(accuracy_results, indent=2))

# ===== SECTION 4: Graphs =====
log("\n=== Generating graphs ===")

# Graph 1: accuracy bar chart
sorted_results = dict(sorted(accuracy_results.items(), key=lambda kv: kv[1], reverse=True))
names_list = list(sorted_results.keys())
acc_list = [v * 100 for v in sorted_results.values()]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(names_list, acc_list, color="#4C72B0")
ax.axhline(80, color="red", linestyle="--", linewidth=1, label="80% target")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Accuracy Comparison - Mental Health Risk Classification")
ax.set_ylim(0, 100)
plt.xticks(rotation=30, ha="right")
for bar, acc in zip(bars, acc_list):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             f"{acc:.1f}%", ha="center", fontsize=9)
ax.legend()
plt.tight_layout()
plt.savefig(ACCURACY_CHART_PATH, dpi=150)
plt.close()
log(f"Saved accuracy comparison chart: {ACCURACY_CHART_PATH}")

# Graph 2: confusion matrix grid - color-coordinated with the dashboard's
# own "Vitals" design system (same palette as COLORS in static/script.js):
# warm paper background, and a paper->accent gradient per model using
# teal / sage / ochre / brick / sky / teal-deep.
from matplotlib.colors import LinearSegmentedColormap

PAPER, SURFACE, SURFACE_2, LINE_COL = "#F5F2EA", "#FFFFFF", "#FBF9F4", "#E4DECE"
INK, INK_SOFT = "#23261F", "#6B6759"
TEAL, TEAL_DEEP, SAGE, OCHRE, BRICK, SKY = (
    "#1F4A46", "#16332F", "#7C9885", "#D08A3E", "#B85C4E", "#5B7C99"
)
MODEL_ACCENTS = [TEAL, SAGE, OCHRE, BRICK, SKY, TEAL_DEEP]

plt.rcParams["font.family"] = "serif"
plt.rcParams["text.color"] = INK
plt.rcParams["axes.edgecolor"] = LINE_COL
plt.rcParams["axes.labelcolor"] = INK_SOFT
plt.rcParams["xtick.color"] = INK_SOFT
plt.rcParams["ytick.color"] = INK_SOFT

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
        spine.set_edgecolor(LINE_COL)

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
    cbar.outline.set_edgecolor(LINE_COL)

for ax in axes[len(plot_store):]:
    ax.axis("off")

fig.suptitle("Confusion Matrices — All Models (row-normalized)",
             fontsize=17, fontweight="bold", color=TEAL_DEEP, y=1.02)
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_CHART_PATH, dpi=150, bbox_inches="tight", facecolor=PAPER)
plt.close()
log(f"Saved confusion matrix grid: {CONFUSION_MATRIX_CHART_PATH}")

# Graph 3: ROC curves (macro-average, one-vs-rest), built with
# matplotlib.pyplot - color-coordinated with the dashboard's accent
# palette (teal/sage/ochre/brick/sky/teal-deep) on the same warm paper
# background used elsewhere in the app.
log("\n=== Generating ROC curves ===")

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
ax.grid(True, color=LINE_COL, linestyle="-", linewidth=0.8, alpha=0.8)
for spine in ax.spines.values():
    spine.set_edgecolor(LINE_COL)
legend = ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95,
                    facecolor=SURFACE_2, edgecolor=LINE_COL)
for text in legend.get_texts():
    text.set_fontfamily("sans-serif")
    text.set_color(INK)
plt.tight_layout()
plt.savefig(ROC_CHART_PATH, dpi=150, bbox_inches="tight", facecolor=PAPER)
plt.close()
log(f"Saved ROC curve chart: {ROC_CHART_PATH}")
