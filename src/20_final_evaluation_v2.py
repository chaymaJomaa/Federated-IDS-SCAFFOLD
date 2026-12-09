from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, matthews_corrcoef)
from model import IDSModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'normalized_v2'
OUT = ROOT / 'results' / 'final_v2'
MODEL = ROOT / 'models' / 'v2' / 'weighted_sampling' / 'run01' / 'scaffold_global_latest.pth'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ['Benign', 'FTP-BruteForce', 'SSH-Bruteforce']
LABELS = [0, 1, 2]
start = time.perf_counter()

with np.load(DATA / 'global_scaler.npz', allow_pickle=False) as s:
    mask = ~s['constant_mask'].astype(bool)
    names = s['feature_names'][mask].tolist()
assert len(names) == 67

def load_x(data):
    x = np.ascontiguousarray(data['X'][:, mask], dtype=np.float32)
    assert x.shape[1] == 67 and np.isfinite(x).all()
    x[x == 0] = 0
    return x

def hashes(x):
    return pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy(dtype=np.uint64)

# Fix exclusions using features only, before reading test labels.
with np.load(DATA / 'global_test.npz', allow_pickle=False) as d:
    X = load_x(d)
assert len(X) == 123767
h = hashes(X)
train_overlap = np.zeros(len(X), dtype=bool)
val_overlap = np.zeros(len(X), dtype=bool)
for split, overlap in [('train', train_overlap), ('val', val_overlap)]:
    for agent in range(1, 4):
        with np.load(DATA / f'agent_{agent}_{split}.npz', allow_pickle=False) as d:
            other = load_x(d)
        oh = hashes(other)
        common = np.intersect1d(h, oh)
        keys = {other[i].tobytes() for i in np.flatnonzero(np.isin(oh, common))}
        for i in np.flatnonzero(np.isin(h, common)):
            if X[i].tobytes() in keys:
                overlap[i] = True
        del other, oh, keys
excluded = train_overlap | val_overlap
keep = ~excluded
print('Train/Test :', int(train_overlap.sum()))
print('Validation/Test :', int(val_overlap.sum()))
print('Exclusions uniques :', int(excluded.sum()))
print('Test filtre :', int(keep.sum()))
assert keep.any()
np.save(OUT / 'test_keep_mask.npy', keep)

# Load the already trained model. No optimizer and no training.
assert MODEL.is_file(), f'Modele introuvable : {MODEL}'
checkpoint = torch.load(MODEL, map_location='cpu', weights_only=True)
assert checkpoint['algorithm'] == 'SCAFFOLD'
assert int(checkpoint['input_dim']) == 67
assert int(checkpoint['round']) == 20
for key, expected in [('data_version', 'v2'), ('imbalance_mode', 'weighted_sampling')]:
    if key in checkpoint:
        assert checkpoint[key] == expected, f'Metadata incorrecte : {key}'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = IDSModel(input_dim=67, num_classes=3)
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
model.to(device).eval()
print('Device :', device)

with np.load(DATA / 'global_test.npz', allow_pickle=False) as d:
    y_all = np.asarray(d['y']).reshape(-1).astype(np.int64)
assert len(y_all) == len(X) and np.isin(y_all, LABELS).all()
y = y_all[keep]
X_eval = X[keep]
predictions = []
loss_sum = 0.0
with torch.inference_mode():
    for i in range(0, len(y), 1024):
        xb = torch.from_numpy(X_eval[i:i+1024]).to(device)
        yb = torch.from_numpy(y[i:i+1024]).to(device)
        logits = model(xb)
        loss_sum += torch.nn.functional.cross_entropy(logits, yb, reduction='sum').item()
        predictions.append(logits.argmax(1).cpu().numpy())
pred = np.concatenate(predictions)
cm = confusion_matrix(y, pred, labels=LABELS)
report = classification_report(y, pred, labels=LABELS, target_names=NAMES, zero_division=0, output_dict=True)
# Binary IDS view: any attack versus benign.
binary = confusion_matrix(y != 0, pred != 0, labels=[False, True])
tn, fp, fn, tp = map(int, binary.ravel())
def ratio(a, b):
    return float(a/b) if b else None
counts = np.bincount(y, minlength=3)
recalls = [ratio(int(cm[i,i]), int(counts[i])) for i in LABELS]
summary = {
    'algorithm': 'SCAFFOLD', 'configuration': 'V2-B', 'round': 20,
    'imbalance_mode': 'weighted_sampling', 'input_dim': 67,
    'num_agents': 3, 'test_original_samples': len(X),
    'train_test_overlap_rows': int(train_overlap.sum()),
    'validation_test_overlap_rows': int(val_overlap.sum()),
    'excluded_unique_rows': int(excluded.sum()), 'test_evaluated_samples': len(y),
    'original_class_counts': dict(zip(NAMES, map(int, np.bincount(y_all, minlength=3)))),
    'excluded_class_counts': dict(zip(NAMES, map(int, np.bincount(y_all[excluded], minlength=3)))),
    'evaluated_class_counts': dict(zip(NAMES, map(int, counts))),
    'accuracy': float(accuracy_score(y, pred)),
    'balanced_accuracy': float(balanced_accuracy_score(y, pred)) if np.all(counts > 0) else None,
    'macro_f1': float(f1_score(y, pred, labels=LABELS, average='macro', zero_division=0)),
    'mcc': float(matthews_corrcoef(y, pred)), 'test_loss': loss_sum/len(y),
    'recall_by_class': dict(zip(NAMES, recalls)), 'confusion_matrix': cm.tolist(),
    'binary_ids': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'false_alarm_rate': ratio(fp, fp+tn), 'attack_detection_rate': ratio(tp, tp+fn)},
    'classification_report': report, 'model_retrained': False,
    'dataset_modified': False, 'test_filter_used_labels': False,
    'execution_time_seconds': time.perf_counter()-start
}
with open(OUT / 'final_test_report.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=4, allow_nan=False)
pd.DataFrame(cm, index=NAMES, columns=NAMES).to_csv(OUT / 'test_confusion_matrix.csv')
pd.DataFrame(report).T.to_csv(OUT / 'test_classification_report.csv')
print('\nMATRICE DE CONFUSION (reel / predit)\n', cm)
print(classification_report(y, pred, labels=LABELS, target_names=NAMES, zero_division=0, digits=6))
for key in ['accuracy', 'balanced_accuracy', 'macro_f1', 'mcc', 'test_loss']:
    print(key, ':', summary[key])
print('FTP detectes :', int(cm[1,1]), '/', int(counts[1]))
print('Classes exclues :', summary['excluded_class_counts'])
print('Taux de fausses alertes :', summary['binary_ids']['false_alarm_rate'])
print('Taux de detection des attaques :', summary['binary_ids']['attack_detection_rate'])
if not np.all(counts > 0):
    print('[ATTENTION] Classe absente du test filtre : evaluation incomplete.')
print('[OK] EVALUATION TERMINEE - AUCUN REENTRAINEMENT')
print('Resultats :', OUT)
