"""Post-hoc ROC diagnostic. Never changes any frozen operational decision."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_curve

root = Path(__file__).resolve().parents[1]
scores = pd.read_csv(root/'decisions.csv').query('cap==5')
rows = []
for bank, batch in scores.groupby('bank'):
    gain = batch.query("method=='gain'")
    ref_fpr = gain[gain.label==0].alert.mean()
    for method, data in batch.groupby('method'):
        fpr, recall, _ = roc_curve(data.label, data.score, drop_intermediate=False)
        rows.append(dict(bank=bank, method=method, observed_recall_at_equal_fpr=max(recall[fpr<=ref_fpr+1e-12]), gain_actual_fpr=ref_fpr))
pd.DataFrame(rows).to_csv(root/'descriptive_roc.csv', index=False)
