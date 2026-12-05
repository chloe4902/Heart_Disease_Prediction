"""
Test the techniques seen in the 4 reference decks (feature-engineering ratios, ordinal encoding, gradient boosting,
voting ensemble, class weighting, Optuna-style tuning) on OUR dataset, with leak-free repeated stratified 10-fold CV.
Everything that learns from data (imputer, scaler, selector, model) sits INSIDE the Pipeline -> refit per fold.
Also runs a label-permutation control: same pipeline, shuffled labels -> shows the noise floor of AUC.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB

T = "Heart Disease Status"
df = pd.read_csv("data/raw/heart_disease.csv")
df["Alcohol Consumption"] = df["Alcohol Consumption"].fillna("Unreported")
y = (df[T] == "Yes").astype(int); X = df.drop(columns=T)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, shuffle=True, random_state=42)

num = [c for c in X if X[c].dtype.kind == "f"]
cat = [c for c in X if c not in num]
ordinal = ["Exercise Habits", "Stress Level", "Sugar Consumption", "Alcohol Consumption"]
nominal = [c for c in cat if c not in ordinal]

def ratios(d):                       # idea from MIX002: chol_per_age, trestbps_per_age
    d = d.copy(); d["chol_per_age"] = d["Cholesterol Level"] / d["Age"]; d["bp_per_age"] = d["Blood Pressure"] / d["Age"]; return d

def prep(fe=False, ordinal_enc=False, scale=True):
    n = num + (["chol_per_age", "bp_per_age"] if fe else [])
    t = [("n", Pipeline([("i", SimpleImputer(strategy="median"))] + ([("s", StandardScaler())] if scale else [])), n)]
    if ordinal_enc:
        order = [["Low", "Medium", "High"], ["Low", "Medium", "High"], ["Low", "Medium", "High"], ["Unreported", "Low", "Medium", "High"]]
        t += [("o", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("e", OrdinalEncoder(categories=order))]), ordinal),
              ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("e", OneHotEncoder(handle_unknown="ignore"))]), nominal)]
    else:
        t += [("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("e", OneHotEncoder(handle_unknown="ignore"))]), cat)]
    steps = ([("fe", FunctionTransformer(ratios))] if fe else []) + [("p", ColumnTransformer(t))]
    return steps

def pipe(model, **kw): return Pipeline(prep(**kw) + [("m", model)])

cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=2, random_state=42)
def auc(p, yy=ytr): s = cross_val_score(p, Xtr, yy, cv=cv, scoring="roc_auc", n_jobs=-1); return s.mean(), s.std()

exps = {
 "LogReg (baseline)":                    pipe(LogisticRegression(max_iter=1000)),
 "LogReg + ratio FE":                    pipe(LogisticRegression(max_iter=1000), fe=True),
 "LogReg + ordinal encoding":            pipe(LogisticRegression(max_iter=1000), ordinal_enc=True),
 "LogReg + class_weight=balanced":       pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
 "Hist Gradient Boosting (XGB-like)":    pipe(HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=150, l2_regularization=1.0, random_state=0), scale=False),
 "HistGB + ratio FE":                    pipe(HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=150, l2_regularization=1.0, random_state=0), fe=True, scale=False),
 "Random Forest (200)":                  pipe(RandomForestClassifier(200, min_samples_leaf=5, n_jobs=1, random_state=0), scale=False),
 "Voting (LR+NB+HistGB, soft)":          pipe(VotingClassifier([("lr", LogisticRegression(max_iter=1000)), ("nb", GaussianNB()),
                                              ("gb", HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=100, random_state=0))], voting="soft")),
}
print(f"{'experiment':38s} CV AUC (10-fold x2, train only)")
res = {}
for k, p in exps.items():
    m, s = auc(p); res[k] = m; print(f"{k:38s} {m:.4f} ± {s:.4f}")

# Optuna-style tuning, done properly: tuning loop sees only the training data (here: inner CV via random search)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
rs = RandomizedSearchCV(pipe(LogisticRegression(max_iter=1000)), {"m__C": np.logspace(-3, 2, 30), "m__class_weight": [None, "balanced"]},
                        n_iter=15, cv=StratifiedKFold(5, shuffle=True, random_state=1), scoring="roc_auc", random_state=0, n_jobs=-1).fit(Xtr, ytr)
print(f"{'tuned LogReg: inner best AUC':38s} {rs.best_score_:.4f}   -> on untouched test: {rs.score(Xte, yte):.4f}")

# label-permutation control = noise floor
rng = np.random.default_rng(0); yp = pd.Series(rng.permutation(ytr.values), index=ytr.index)
m, s = auc(exps["LogReg (baseline)"], yp)
print(f"{'LABELS SHUFFLED (noise floor)':38s} {m:.4f} ± {s:.4f}")
print("\nbest real experiment - baseline:", round(max(res.values()) - res["LogReg (baseline)"], 4), "AUC")
