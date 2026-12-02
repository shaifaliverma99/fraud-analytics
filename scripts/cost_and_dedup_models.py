from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

def xgb(seed): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                    scale_pos_weight=20, random_state=seed, n_jobs=8, eval_metric="aucpr")
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
