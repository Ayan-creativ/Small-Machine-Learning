import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import make_scorer
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb

# 2. Spearman Metric
def spearman_corr(y_true, y_pred):
    return spearmanr(y_true, y_pred).correlation
spearman_scorer = make_scorer(spearman_corr, greater_is_better=True)

# 3. Feature Engineering
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

def amino_acid_composition(seq):
    length = len(seq)
    comp = {}
    for aa in AMINO_ACIDS:
        comp[f"aa_{aa}"] = seq.count(aa) / length
    return comp


def basic_seq_features(seq):
    return {
        "length": len(seq),
        "hydrophobic": sum(seq.count(x) for x in "AILMFWYV") / len(seq),
        "polar": sum(seq.count(x) for x in "STNQ") / len(seq),
        "charged": sum(seq.count(x) for x in "DEKR") / len(seq),
    }


def featurize(df):
    features = []

    for seq in df["protein_sequence"]:
        feats = {}
        feats.update(amino_acid_composition(seq))
        feats.update(basic_seq_features(seq))
        features.append(feats)

    return pd.DataFrame(features)

# Load data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Featurize data build-up
X_train = featurize(train)
X_test = featurize(test)

# Add pH
X_train["pH"] = train["pH"]
X_test["pH"] = test["pH"]

y = train["tm"]

# 6. Model (LightGBM > RF for this task)
model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8
)

# 7. Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        verbose=100
    )

    val_preds = model.predict(X_val)
    oof_preds[val_idx] = val_preds

    test_preds += model.predict(X_test) / kf.n_splits

    score = spearman_corr(y_val, val_preds)
    print(f"Fold {fold}: Spearman = {score:.4f}")
    
# 8. Scoring on the validation set for each fold
    final_score = spearman_corr(y, oof_preds)
print("OOF Spearman:", final_score)

# 9. Submission
submission = pd.DataFrame({
    "seq_id": test["seq_id"],
    "tm": test_preds
})

submission.to_csv("submission.csv", index=False)