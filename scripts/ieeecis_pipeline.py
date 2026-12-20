"""Second-dataset replication on IEEE-CIS Fraud Detection (train_transaction.csv): same questions as the ULB paper.

Protocol (fixed BEFORE any IEEE-CIS result was seen; see PREREG_IEEECIS.md):
  * Time-ordered split on TransactionDT fractions: train <0.60, validation 0.60-0.80, test >=0.80 of the time span.
  * Four rolling folds (train < a, validation a..a+0.15, test a+0.15..a+0.30; a = .40,.50,.60,.70).
  * Two stages so the final test is touched once:
      --stage dev    : fit on train, evaluate on the VALIDATION window; rolling folds 1-2 (their test windows end before 0.80).
      --stage final  : fit on train, evaluate on the TEST window; rolling folds 3-4. Writes a lock file; refuses to rerun unless --force.
  * Features: TransactionAmt + C*, D*, V* + dist1, dist2. Identifier-like columns (card1-6, addr1-2, e-mail domains,
    categorical M*/ProductCD, identity table) are EXCLUDED to match the ULB setting (no card/merchant IDs); --include-ids adds card1-6/addr1-2.
    TransactionDT is used only to define windows, never as a feature.
  * Models: logistic regression (median imputation, standardised, balanced weights) and XGBoost (300 trees, depth 4, lr 0.05,
    subsample/colsample 0.8). scale_pos_weight = round(sqrt(neg/pos)) computed on the training window only (ULB used 20 for a
    0.17% fraud rate; IEEE-CIS has ~3.5%). This is the one deliberate deviation and it is not tuned on validation or test.
  * Review-cost grid: absolute c in {1,5,10,25,50,100,250} and c at the 25/50/75th percentile of TRAINING fraud amounts
    (labelled q25/q50/q75), because IEEE-CIS amounts are on a different scale from ULB.
  * Intervals: block bootstrap with 1-day blocks over the evaluated window.
Outputs (CSV) go to --out (default results/ieeecis). Nothing here is tuned on the test window."""
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

N_JOBS = min(8, os.cpu_count() or 1)   # cap threads: n_jobs=-1 oversubscribes large machines
ABS_COSTS = [1, 5, 10, 25, 50, 100, 250]
BUDGETS = [0.01, 0.05]
SPLIT = (0.60, 0.80)
FOLDS = [(0.40, 0.55, 0.70), (0.50, 0.65, 0.80), (0.60, 0.75, 0.90), (0.70, 0.85, 1.0)]
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))


def feature_columns(header, include_ids):
    num = lambda p: [c for c in header if c[0] == p and c[1:].isdigit()]
    cols = ["TransactionAmt"] + num("C") + num("D") + num("V") + [c for c in ("dist1", "dist2") if c in header]
    if include_ids:
        cols += [c for c in header if c in {"card1", "card2", "card3", "card5", "addr1", "addr2"}]
    return cols


def load(path, include_ids=False):
    header = list(pd.read_csv(path, nrows=0).columns)
    need = {"TransactionDT", "TransactionAmt", "isFraud"}
    if need - set(header):
        sys.exit(f"Schema check failed: missing {sorted(need - set(header))}. Expected the Kaggle IEEE-CIS train_transaction.csv.")
    feats = feature_columns(header, include_ids)
    if len(feats) < 10:
        sys.exit(f"Schema check failed: only {len(feats)} feature columns found.")
    df = pd.read_csv(path, usecols=["TransactionDT", "isFraud"] + feats, dtype={c: "float32" for c in feats})
    df["t"] = (df.TransactionDT - df.TransactionDT.min()) / (df.TransactionDT.max() - df.TransactionDT.min())
    df["day"] = (df.TransactionDT // 86400).astype(int)
    return df.sort_values("TransactionDT").reset_index(drop=True), feats


def make_models(tr, feats, seeds):
    y = tr.isFraud.values; w = max(1, int(round(np.sqrt((y == 0).sum() / max(1, (y == 1).sum())))))
    models = {"logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                      LogisticRegression(max_iter=2000, class_weight="balanced")).fit(tr[feats], y)}
    for s in seeds:
        models[f"xgb{s}"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                          scale_pos_weight=w, random_state=s, n_jobs=N_JOBS, tree_method="hist", eval_metric="aucpr").fit(tr[feats], y)
    return models, w


def net(y, a, alert, c): return float(a[alert & (y == 1)].sum() - c * alert.sum())


def best_threshold(y, s, a, c):
    cands = np.unique(np.quantile(s, np.linspace(0.80, 0.99999, 400)))
    return float(cands[int(np.argmax([net(y, a, s >= t, c) for t in cands]))])


def recall_at(y, s, frac):
    k = max(1, int(round(frac * len(y)))); return float(y[np.argsort(-s)[:k]].sum() / max(1, y.sum()))


def block_boot(blocks, fn, B, rng):
    ub = np.unique(blocks); idx = {b: np.where(blocks == b)[0] for b in ub}; out = []
    for _ in range(B):
        i = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]); v = fn(i)
        if v == v: out.append(v)
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def evaluate_window(tr, va, te, feats, label, seeds, B, rng):
    models, w = make_models(tr, feats, seeds)
    yv, av, yt, at, dayt = va.isFraud.values, va.TransactionAmt.values, te.isFraud.values, te.TransactionAmt.values, te.day.values
    S = {m: (mod.predict_proba(va[feats])[:, 1], mod.predict_proba(te[feats])[:, 1]) for m, mod in models.items()}
    xs = [m for m in S if m.startswith("xgb")]
    S["xgb_ens"] = (np.mean([S[m][0] for m in xs], axis=0), np.mean([S[m][1] for m in xs], axis=0))
    prev = float(yt.mean()); ta = at[yt == 1]; train_fa = tr.TransactionAmt.values[tr.isFraud.values == 1]
    costs = [(f"{c}", float(c)) for c in ABS_COSTS] + [(f"q{q}", float(np.percentile(train_fa, q))) for q in (25, 50, 75)]
    met, cost_rows, ci_rows = [], [], []
    for m, (sv, st) in S.items():
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(sv).reshape(-1, 1), yv)
        pt = platt.predict_proba(logit(st).reshape(-1, 1))[:, 1]; lo, hi = block_boot(dayt, lambda i: average_precision_score(yt[i], st[i]) if yt[i].sum() else np.nan, B, rng)
        row = dict(window=label, model=m, n_test=len(yt), test_frauds=int(yt.sum()), prevalence=prev, scale_pos_weight=w,
                   pr_auc=average_precision_score(yt, st), pr_lo=lo, pr_hi=hi, roc_auc=roc_auc_score(yt, st),
                   brier_raw=brier_score_loss(yt, st), brier_platt=brier_score_loss(yt, pt), mean_pred_raw=float(st.mean()), mean_pred_platt=float(pt.mean()),
                   pr_auc_platt=average_precision_score(yt, pt))
        for f in BUDGETS: row[f"recall_at_{int(f*100)}pct"] = recall_at(yt, st, f)
        met.append(row)
        for name, c in costs:
            ceil = float(np.maximum(ta - c, 0).sum()); thr = best_threshold(yv, sv, av, c); a_thr = st >= thr; a_ev = pt * at > c
            n_thr, n_ev = net(yt, at, a_thr, c), net(yt, at, a_ev, c)
            cost_rows.append(dict(window=label, model=m, cost_label=name, review_cost=c, test_frauds=int(yt.sum()), share_frauds_gt_cost=float((ta > c).mean()),
                                  ceiling=ceil, ceiling_pct_of_amount=100 * ceil / max(ta.sum(), 1e-9), alerts_tuned=int(a_thr.sum()), alerts_ev=int(a_ev.sum()),
                                  tuned_pct=100 * n_thr / ceil if ceil > 0 else np.nan, ev_pct=100 * n_ev / ceil if ceil > 0 else np.nan))
            if m in ("xgb_ens", "logreg"):
                def pct(i, al):
                    cl = np.maximum(at[i][yt[i] == 1] - c, 0).sum(); return 100 * net(yt[i], at[i], al[i], c) / cl if cl > 0 else np.nan
                full = np.arange(len(yt)); d = lambda i: pct(i, a_ev) - pct(i, a_thr)
                l, h = block_boot(dayt, d, B, rng)
                ci_rows.append(dict(window=label, model=m, cost_label=name, review_cost=c, ev_minus_tuned=d(full), lo=l, hi=h, n_day_blocks=len(np.unique(dayt))))
    # paired PR-AUC difference, XGBoost ensemble minus logistic regression
    sx, sl = S["xgb_ens"][1], S["logreg"][1]
    dfn = lambda i: average_precision_score(yt[i], sx[i]) - average_precision_score(yt[i], sl[i]) if yt[i].sum() else np.nan
    l, h = block_boot(dayt, dfn, B, rng)
    ci_rows.append(dict(window=label, model="xgb_ens-minus-logreg", cost_label="pr_auc", review_cost=np.nan, ev_minus_tuned=dfn(np.arange(len(yt))), lo=l, hi=h, n_day_blocks=len(np.unique(dayt))))
    return met, cost_rows, ci_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to train_transaction.csv (Kaggle IEEE-CIS)")
    ap.add_argument("--stage", required=True, choices=["dev", "final"])
    ap.add_argument("--out", default="results/ieeecis"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--boot", type=int, default=300); ap.add_argument("--include-ids", action="store_true")
    ap.add_argument("--force", action="store_true", help="allow re-running the final stage (logged in the lock file)")
    ap.add_argument("--max-rows", type=int, default=0, help="debug only: use the first N rows after time sorting (NOT for reported results)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); lock = os.path.join(a.out, "FINAL.lock")
    if a.stage == "final" and os.path.exists(lock) and not a.force:
        sys.exit(f"{lock} exists: the final test stage has already been run. Re-running needs --force and is recorded.")
    df, feats = load(a.data, a.include_ids)
    if a.max_rows: df = df.iloc[: a.max_rows].copy(); df["t"] = (df.TransactionDT - df.TransactionDT.min()) / (df.TransactionDT.max() - df.TransactionDT.min())
    seeds = list(range(a.seeds)); rng = np.random.default_rng(0)
    print(f"rows={len(df)} frauds={int(df.isFraud.sum())} ({100*df.isFraud.mean():.2f}%) features={len(feats)} days={df.day.nunique()}")
    t = df.t.values; a1, b1 = SPLIT
    tr = df[t < a1]
    if a.stage == "dev": wins = [("main_val", tr, df[(t >= a1) & (t < b1)], df[(t >= a1) & (t < b1)])]; fold_ids = [0, 1]
    else: wins = [("main_test", tr, df[(t >= a1) & (t < b1)], df[t >= b1])]; fold_ids = [2, 3]
    # dev: the main-val row evaluates on validation with the calibrator and threshold also from validation, so it is a development
    # diagnostic only (optimistic for thresholds); the final stage is the reported one.
    for k in fold_ids:
        fa, fb, fc = FOLDS[k]; wins.append((f"fold{k+1}", df[t < fa], df[(t >= fa) & (t < fb)], df[(t >= fb) & (t < fc + 1e-9)]))
    M, C, I = [], [], []
    for label, trn, val, tst in wins:
        t0 = time.time(); m, c, i = evaluate_window(trn, val, tst, feats, label, seeds, a.boot, rng); M += m; C += c; I += i
        print(f"{label}: train={len(trn)} val={len(val)} test={len(tst)} frauds(test)={int(tst.isFraud.sum())} ({time.time()-t0:.0f}s)", flush=True)
    if a.stage == "final":  # random stratified control, XGBoost seed 0, same sizes as the main split
        r = np.random.default_rng(0); perm = r.permutation(len(df)); n_tr, n_te = len(tr), (t >= b1).sum()
        rtr, rte = df.iloc[perm[:n_tr]], df.iloc[perm[n_tr:n_tr + n_te]]
        mod, _ = make_models(rtr, feats, [0]); M.append(dict(window="random_control", model="xgb0", n_test=len(rte), test_frauds=int(rte.isFraud.sum()),
                          pr_auc=average_precision_score(rte.isFraud, mod["xgb0"].predict_proba(rte[feats])[:, 1])))
    p = os.path.join(a.out, a.stage)
    pd.DataFrame(M).to_csv(p + "_metrics.csv", index=False); pd.DataFrame(C).to_csv(p + "_cost.csv", index=False); pd.DataFrame(I).to_csv(p + "_ci.csv", index=False)
    if a.stage == "final":
        with open(lock, "a") as f:
            f.write(json.dumps(dict(time=time.strftime("%F %T"), forced=a.force, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                                    args=vars(a))) + "\n")
    print("wrote", p + "_{metrics,cost,ci}.csv")


if __name__ == "__main__":
    main()
