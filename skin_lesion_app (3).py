"""Skin-lesion classification under class imbalance: one file, no Node.js, no Electron.
Put this file and the dataset zip (or the processed_images folder) in the same place, open in IDLE, press F5.
The interface opens in its own Edge/Chrome window and talks only to this computer (127.0.0.1).
Optional: HAM10000_metadata.csv inside processed_images gives a lesion-level split."""
import importlib.util, subprocess, sys

PYTHON = sys.executable.replace("pythonw.exe", "python.exe")
NEEDED = {"numpy": "numpy", "cv2": "opencv-python", "skimage": "scikit-image",
          "sklearn": "scikit-learn", "imblearn": "imbalanced-learn"}
missing = [pkg for mod, pkg in NEEDED.items() if not importlib.util.find_spec(mod)]
if missing:
    print("Installing:", ", ".join(missing))
    subprocess.check_call([PYTHON, "-m", "pip", "install", *missing])
import base64, csv, json, os, secrets, threading, time, warnings, webbrowser, zipfile
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED, EVENTS = 42, []
HERE = Path(__file__).resolve().parent
CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
EXT = (".jpg", ".jpeg", ".png")


def emit(kind, **data):
    EVENTS.append({"type": kind, **data})
    if kind in ("data", "progress", "cv", "done", "error", "epoch", "log"):
        print(f"[{kind}] " + ", ".join(f"{k}={v}" for k, v in data.items()), flush=True)


# ---------- 0. Dataset discovery (folder or zip) ----------
def read(path):  # works with non-ASCII Windows paths, unlike cv2.imread
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def find_images(root):
    items, synthetic = [], 0
    for folder, _, files in os.walk(root):
        d = Path(folder)
        images = [f for f in files if f.lower().endswith(EXT)]
        if d.name.lower() in ("augmented", "denoised", "normalized"):
            synthetic += len(images)
            continue
        cls = (d.parent.name if d.name.lower() == "real" else d.name).upper()
        if cls in CLASSES:
            items += [(cls, d / f) for f in images]
    return items, synthetic


def real_members(zf):
    return [n for n in zf.namelist() if "/real/" in n and n.lower().endswith(EXT)]


def load_dataset(source):
    source = Path(source)
    zips = [source]
    if source.is_dir():
        items, synthetic = find_images(source)
        if items:
            return items, synthetic
        zips = sorted(source.glob("*.zip"))
    for z in zips:
        if not zipfile.is_zipfile(z):
            continue
        with zipfile.ZipFile(z) as zf:
            names = real_members(zf)
            if names:
                print("Unpacking the real images from", z.name, flush=True)
                if len(find_images(HERE / "skin_lesion_data")[0]) != len(names):
                    zf.extractall(HERE / "skin_lesion_data", names)
                synthetic = sum(n.lower().endswith(EXT) for n in zf.namelist()) - len(names)
                return find_images(HERE / "skin_lesion_data")[0], synthetic
    inside = ", ".join(os.listdir(source)[:10]) if source.is_dir() else source.name
    raise ValueError(f"No class images (AKIEC, BCC, ...) found in {source}. It contains: {inside or 'nothing'}. "
                     "Choose the folder that holds the dataset zip or the class folders.")


def default_source():
    folder = HERE / "processed_images"
    if folder.is_dir() and find_images(folder)[0]:
        return str(folder)
    for z in sorted(HERE.glob("*.zip")):
        if zipfile.is_zipfile(z):
            with zipfile.ZipFile(z) as zf:
                if real_members(zf):
                    return str(z)
    return ""


# ---------- 1. Preprocessing ----------
def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    hair = cv2.threshold(hat, 15, 255, cv2.THRESH_BINARY)[1]            # DullRazor hair mask
    clean = cv2.medianBlur(cv2.inpaint(img, hair, 3, cv2.INPAINT_TELEA), 3)
    f = clean.astype(np.float32)                                        # Shades-of-Gray constancy
    illum = np.power(np.power(f, 6).mean((0, 1)), 1 / 6)
    norm = np.clip(f * (illum.mean() / (illum + 1e-6)), 0, 255).astype(np.uint8)
    light = cv2.GaussianBlur(cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)[:, :, 0], (5, 5), 0)
    mask = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    if n > 1:  # keep the large component closest to the image centre (ignores dark corners)
        centre = np.array(img.shape[1::-1]) / 2
        i = max(range(1, n), key=lambda k: st[k, 4] / (1 + np.linalg.norm(cen[k] - centre) / 8) ** 2)
        mask = np.uint8(lab == i) * 255
    if not 0.02 < (mask > 0).mean() < 0.95:
        mask = np.zeros_like(gray)
        cv2.circle(mask, (img.shape[1] // 2, img.shape[0] // 2), img.shape[0] // 3, 255, -1)
    return norm, mask


# ---------- 2. Feature extraction ----------
GROUPS = ["Colour moments", "Colour histogram", "GLCM texture", "LBP texture", "Shape / asymmetry", "HOG"]


def extract(path):
    img = cv2.resize(read(path), (64, 64), interpolation=cv2.INTER_AREA)
    img, mask = preprocess(img)
    m = mask > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    moments = []
    for space in (img, hsv, cv2.cvtColor(img, cv2.COLOR_BGR2LAB)):
        for region in (space[m], space[~m]):
            region = region.astype(float) if len(region) else space.reshape(-1, 3).astype(float)
            mu, sd = region.mean(0), region.std(0)
            moments += [*mu, *sd, *np.cbrt(((region - mu) ** 3).mean(0))]
    hist = np.concatenate([cv2.calcHist([hsv], [c], mask, [b], [0, r]).ravel() / max(m.sum(), 1)
                           for c, b, r in ((0, 16, 180), (1, 8, 256), (2, 8, 256))])
    glcm = graycomatrix(gray // 8, [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], 32, True, True)
    tex = np.concatenate([graycoprops(glcm, p).mean(1) for p in
                          ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")])
    lbp = np.concatenate([np.histogram(local_binary_pattern(gray, p, r, "uniform"), p + 2, (0, p + 2),
                                       density=True)[0] for p, r in ((8, 1), (16, 2))])
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    area, per = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
    _, _, w, h = cv2.boundingRect(cnt)
    shape = [m.mean(), per ** 2 / (4 * np.pi * area + 1e-6), area / (cv2.contourArea(cv2.convexHull(cnt)) + 1e-6),
             area / (w * h), min(w, h) / max(w, h),
             (m ^ m[:, ::-1]).sum() / m.sum(), (m ^ m[::-1]).sum() / m.sum()]
    edges = hog(gray, 8, (16, 16), (2, 2))
    parts = [moments, hist, tex, lbp, shape, edges]
    return np.concatenate(parts).astype(np.float32), [len(p) for p in parts]


# ---------- 3. Feature selection ----------
class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        c = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        keep = []
        for j in range(c.shape[1]):
            if not keep or c[j, keep].max() < self.threshold:
                keep.append(j)
        self.keep_ = np.array(keep)
        return self

    def transform(self, X):
        return X[:, self.keep_]


# ---------- 4. Imbalance strategies and classifiers ----------
def build(model, strategy, y, k):
    steps = [("var", VarianceThreshold(1e-8)), ("corr", CorrelationFilter()),
             ("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=k))]
    if strategy == "Hybrid resampling":  # resampling acts on training folds only
        counts = np.bincount(y)
        target = int(np.sort(counts)[-2])
        steps += [("under", RandomUnderSampler(sampling_strategy={int(counts.argmax()): min(2 * target, counts.max())},
                                               random_state=SEED)),
                  ("smote", SMOTE(sampling_strategy={i: max(int(c), target) for i, c in enumerate(counts)
                                                     if i != counts.argmax()}, random_state=SEED))]
    w = "balanced" if strategy == "Class weighting" else None
    clf = {"Logistic regression": LogisticRegression(max_iter=2000, C=0.1, class_weight=w),
           "SVM (RBF)": SVC(C=5, gamma="scale", class_weight=w, cache_size=500),
           "Random forest": RandomForestClassifier(200, min_samples_leaf=2, class_weight=w,
                                                   n_jobs=-1, random_state=SEED)}[model]
    return Pipeline(steps + [("clf", clf)])


def scores_of(pipe, X):
    return pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else pipe.decision_function(X)


def png(img):
    return base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def labelled(source):
    items, excluded = load_dataset(source)
    items.sort(key=lambda t: (t[0], t[1].name))
    classes = sorted({c for c, _ in items})
    if len(classes) < 2:
        raise ValueError("At least two classes are required.")
    paths = [p for _, p in items]
    y = np.array([classes.index(c) for c, _ in items])
    src = Path(source)
    meta = next((f for f in (src / "HAM10000_metadata.csv", src / "processed_images" / "HAM10000_metadata.csv",
                             src.parent / "HAM10000_metadata.csv") if f.exists()), None)
    groups = None
    if meta:
        lesion = {r["image_id"]: r["lesion_id"] for r in csv.DictReader(open(meta))}
        groups = np.array([lesion.get(p.stem, p.stem) for p in paths])
    return paths, y, groups, classes, excluded, meta


def split(n, yy, gg):
    cv = StratifiedGroupKFold if gg is not None else StratifiedKFold
    return list(cv(n, shuffle=True, random_state=SEED).split(yy, yy, gg))


def report(yte, pred, sc, ytr, classes):
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(1000):
        b = rng.integers(0, len(yte), len(yte))
        boot.append((f1_score(yte[b], pred[b], average="macro"), balanced_accuracy_score(yte[b], pred[b])))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    p, r, f1, n = precision_recall_fscore_support(yte, pred, labels=range(len(classes)), zero_division=0)
    return {
        "metrics": {"Macro F1": f1.mean(), "Balanced accuracy": balanced_accuracy_score(yte, pred),
                    "Macro ROC-AUC": np.mean([roc_auc_score(yte == i, sc[:, i]) for i in range(len(classes))]),
                    "MCC": matthews_corrcoef(yte, pred), "Accuracy": accuracy_score(yte, pred),
                    "Majority-class accuracy": float(np.mean(yte == np.bincount(ytr).argmax()))},
        "ci": {"Macro F1": [lo[0], hi[0]], "Balanced accuracy": [lo[1], hi[1]]},
        "per_class": [{"cls": c, "precision": p[i], "recall": r[i], "f1": f1[i], "support": int(n[i])}
                      for i, c in enumerate(classes)],
        "confusion": confusion_matrix(yte, pred).tolist(), "classes": classes}


def run(data, out, k):
    t0 = time.time()
    paths, y, groups, classes, excluded, meta = labelled(data)
    out = Path(out)
    emit("data", classes=classes, counts=np.bincount(y).tolist(), total=len(y), excluded=excluded,
         split="lesion-grouped" if meta else "image-level (no HAM10000_metadata.csv)")

    samples = []
    for i, c in enumerate(classes):
        img = read(paths[np.flatnonzero(y == i)[0]])
        norm, mask = preprocess(img)
        samples.append({"cls": c, "raw": png(img), "clean": png(norm), "mask": png(mask)})
    emit("samples", items=samples)

    rows = []
    with ThreadPoolExecutor() as pool:
        for i, r in enumerate(pool.map(extract, paths), 1):
            rows.append(r)
            if i % 500 == 0 or i == len(paths):
                emit("progress", stage="features", done=i, total=len(paths))
    X, sizes = np.stack([r[0] for r in rows]), rows[0][1]
    emit("features", groups=GROUPS, sizes=sizes, total=X.shape[1])

    tr, te = split(5, y, groups)[0]                          # 80/20 hold-out, untouched until the end
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    gtr = None if groups is None else groups[tr]
    k = min(k, X.shape[1] // 2)

    prep = Pipeline(build("SVM (RBF)", "No correction", ytr, k).steps[:-1]).fit(Xtr, ytr)
    idx = np.arange(X.shape[1])[prep["var"].get_support()]
    after_var = len(idx)
    idx = idx[prep["corr"].keep_]
    after_corr = len(idx)
    f = np.nan_to_num(prep["select"].scores_)
    chosen = prep["select"].get_support()
    group_of = np.repeat(np.arange(len(GROUPS)), sizes)
    emit("selection", funnel=[X.shape[1], after_var, after_corr, k], groups=GROUPS,
         kept=np.bincount(group_of[idx[chosen]], minlength=len(GROUPS)).tolist(),
         top=[{"name": f"{GROUPS[group_of[idx[j]]]} #{idx[j]}", "score": float(f[j])}
              for j in np.argsort(f)[::-1][:12]])

    cv_rows, folds = [], split(3, ytr, gtr)
    names = ["Logistic regression", "SVM (RBF)", "Random forest"]
    strategies = ["No correction", "Class weighting", "Hybrid resampling"]
    for model in names:
        for s in strategies:
            m = []
            for a, b in folds:
                pred = build(model, s, ytr[a], k).fit(Xtr[a], ytr[a]).predict(Xtr[b])
                m.append((f1_score(ytr[b], pred, average="macro"), balanced_accuracy_score(ytr[b], pred),
                          accuracy_score(ytr[b], pred)))
            mean, sd = np.mean(m, 0), np.std(m, 0)
            cv_rows.append({"model": model, "strategy": s, "f1": mean[0], "f1_sd": sd[0],
                            "bacc": mean[1], "acc": mean[2]})
            emit("cv", **cv_rows[-1])

    best = max(cv_rows, key=lambda r: r["f1"])               # chosen on CV only, never on the test set
    pipe = build(best["model"], best["strategy"], ytr, k).fit(Xtr, ytr)
    pred, sc = pipe.predict(Xte), scores_of(pipe, Xte)
    result = {"best": best, "n_train": len(tr), "n_test": len(te), **report(yte, pred, sc, ytr, classes)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"cv": cv_rows, "test": result}, indent=2, default=float))
    emit("results", **json.loads(json.dumps(result, default=float)))
    emit("done", seconds=round(time.time() - t0), saved=str(out / "results.json"))



HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Skin-lesion classification under class imbalance</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
:root{--ink:#241a22;--plum:#4a2740;--rose:#c4677a;--teal:#1f7a74;--paper:#f6f3f5;--line:#ded5db}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 "Segoe UI",sans-serif;color:var(--ink);background:var(--paper);display:grid;grid-template-columns:230px 1fr;height:100vh}
nav{background:var(--plum);color:#fff;padding:18px 12px;overflow:auto}h1{font:600 19px/1.3 Georgia,serif;margin:0 0 18px}
button{font:inherit;border:0;border-radius:4px;padding:8px 12px;cursor:pointer;background:var(--rose);color:#fff;width:100%;margin-bottom:6px}
button:disabled{opacity:.45;cursor:default}button.tab{background:none;text-align:left}button.tab.on{background:#fff;color:var(--plum)}button.tab.ok::after{content:" ✓"}
main{overflow:auto;padding:24px 32px}section{display:none}section.on{display:block}h2{font:600 22px Georgia,serif;color:var(--plum)}
table{border-collapse:collapse;background:#fff;margin:10px 0}td,th{border:1px solid var(--line);padding:5px 12px;text-align:right}td:first-child{text-align:left}tr.best{background:#d9eeec;font-weight:600}
.bar{display:grid;grid-template-columns:190px 1fr 80px;gap:10px;margin:4px 0}.bar i{display:block;height:16px;background:var(--teal)}
img{width:128px;height:128px;image-rendering:pixelated;margin-right:8px}progress{width:100%;accent-color:var(--teal)}pre{white-space:pre-wrap;color:#a3213d}
</style></head><body>
<nav><h1>Skin-lesion classification under class imbalance</h1>
<button id="pick">Choose dataset folder</button><button id="run" disabled>Run pipeline</button><button id="cnn">Train CNN</button><p id="status">Select the folder that holds the dataset.</p><div id="tabs"></div></nav>
<main></main>
<script>
window.api={
 pick:()=>fetch('pick',{method:'POST'}).then(r=>r.json()),
 run:d=>fetch('run',{method:'POST',body:d}),
 on:f=>{let n=0;const poll=async()=>{try{for(const m of await(await fetch('events?'+n)).json()){n++;f(m)}}catch{}setTimeout(poll,700)};poll()}
};
addEventListener('pagehide',()=>navigator.sendBeacon('bye'));
</script>
<script>
const $=s=>document.querySelector(s), f=v=>Number(v).toFixed(3);
const names=['1. Data and imbalance','2. Preprocessing','3. Feature extraction','4. Feature selection','5. Classification','6. Results','7. CNN training','8. Test images'];
$('main').innerHTML='<pre id="err"></pre>'+names.map((n,i)=>`<section id="s${i}"><h2>${n}</h2><div></div></section>`).join('');
$('#tabs').innerHTML=names.map((n,i)=>`<button class="tab" data-i="${i}">${n}</button>`).join('');
const tabs=[...document.querySelectorAll('.tab')];
const show=i=>{tabs.forEach((t,j)=>t.classList.toggle('on',i==j));names.forEach((_,j)=>$('#s'+j).classList.toggle('on',i==j))};
tabs.forEach(t=>t.onclick=()=>show(+t.dataset.i));show(0);
const put=(i,h)=>{$(`#s${i} div`).innerHTML=h;tabs[i].classList.add('ok')};
const bars=(l,v,t)=>{const m=Math.max(...v);return l.map((x,i)=>`<div class="bar"><span>${x}</span><span><i style="width:${100*v[i]/m}%"></i></span><span>${t?t[i]:v[i]}</span></div>`).join('')};
const table=(h,r,best)=>`<table><tr>${h.map(x=>`<th>${x}</th>`).join('')}</tr>${r.map((c,i)=>`<tr class="${i===best?'best':''}">${c.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</table>`;
let folder,cv=[],ep=[];
$('#s7 h2').insertAdjacentHTML('afterend','<p style="display:flex;gap:8px;max-width:520px"><button id="choose">Choose images</button><button id="rand">12 random held-out images</button></p>');
$('#choose').onclick=()=>fetch('test',{method:'POST',body:'pick'});
$('#rand').onclick=()=>fetch('test',{method:'POST',body:'random:'+(folder||'')});
$('#cnn').onclick=()=>{if(!folder){$('#status').textContent='Choose a dataset folder first.';return}$('#err').textContent='';ep=[];put(6,'<p>Starting…</p>');show(6);fetch('cnn',{method:'POST',body:folder})};
const epochs=()=>table(['Epoch','Training loss','Validation macro F1','Validation accuracy'],ep.map(e=>[e.epoch,f(e.loss),f(e.f1),f(e.acc)]));
$('#pick').onclick=async()=>{folder=await api.pick();if(folder){$('#run').disabled=false;$('#status').textContent=folder}};
$('#run').onclick=()=>{cv=[];$('#err').textContent='';ep=[];names.slice(0,6).forEach((_,i)=>{put(i,'');tabs[i].classList.remove('ok')});$('#run').disabled=true;$('#status').textContent='Running…';api.run(folder)};
api.on(m=>{
 if(m.type==='data')put(0,`<p>${m.total} real dermoscopy images. Imbalance ratio ${(Math.max(...m.counts)/Math.min(...m.counts)).toFixed(1)} : 1. Split: ${m.split}.</p><p>${m.excluded} synthetic images are excluded to prevent collapsed or untraceable data from biasing the evaluation.</p>`+bars(m.classes,m.counts));
 if(m.type==='samples')put(1,'<p>Hair removal, median filtering, Shades-of-Gray colour constancy, Otsu lesion segmentation.<br>Columns: original, corrected, lesion mask.</p>'+m.items.map(s=>`<h3>${s.cls}</h3>`+['raw','clean','mask'].map(k=>`<img alt="${s.cls} ${k}" src="data:image/png;base64,${s[k]}">`).join('')).join(''));
 if(m.type==='progress'){put(2,`<p>Extracting ${m.done} of ${m.total}</p><progress value="${m.done}" max="${m.total}"></progress>`);show(2)}
 if(m.type==='features')put(2,`<p>${m.total} handcrafted features per image.</p>`+bars(m.groups,m.sizes));
 if(m.type==='selection'){put(3,'<p>Fitted on training data only (and refitted inside every fold).</p>'+bars(['Extracted','Variance filter','Correlation filter (|r| < 0.95)','ANOVA F top-k'],m.funnel)+'<h3>Selected features per group</h3>'+bars(m.groups,m.kept)+'<h3>Highest F scores</h3>'+bars(m.top.map(t=>t.name),m.top.map(t=>t.score),m.top.map(t=>t.score.toFixed(0))));show(4)}
 if(m.type==='cv'){cv.push(m);const b=cv.reduce((a,c,i)=>c.f1>cv[a].f1?i:a,0);put(4,`<p>3-fold cross-validation on the training set (${cv.length} of 9). The model with the highest macro F1 is selected.</p>`+table(['Classifier','Imbalance strategy','Macro F1','SD','Balanced acc.','Accuracy'],cv.map(c=>[c.model,c.strategy,f(c.f1),f(c.f1_sd),f(c.bacc),f(c.acc)]),b))}
 if(m.type==='log')$('#status').textContent=m.text;
 if(m.type==='epoch'){ep.push(m);put(6,epochs())}
 if(m.type==='tests'){const k=m.items.filter(x=>x.true),u=k.filter(x=>x.split==='held-out test'),acc=a=>{const c=a.filter(x=>x.true===x.pred).length;return a.length?`${c}/${a.length} correct (${(100*c/a.length).toFixed(1)}%)`:'not available'};
  put(7,`<p><b>Accuracy on unseen test images: ${acc(u)}</b>. All labelled images: ${acc(k)}.</p>`+table(['Image','File','Predicted','Confidence','Top 3','True class','Result','Source'],m.items.map(x=>[`<img style="width:80px;height:80px" src="data:image/png;base64,${x.thumb}">`,x.name,x.pred,(100*x.conf).toFixed(1)+'%',x.top.map(t=>`${t[0]} ${(100*t[1]).toFixed(1)}%`).join('<br>'),x.true||'unknown',x.true?(x.true===x.pred?'✓ correct':'✗ wrong'):'no label',x.split])));show(7)}
 if(m.type==='results'){const ci=m.ci,slot=m.slot??5;put(slot,(slot===6?epochs():'')+`<p>${m.best.model} with ${m.best.strategy.toLowerCase()}, evaluated once on ${m.n_test} held-out images.</p>`+
  table(['Metric','Value','95% bootstrap CI'],Object.entries(m.metrics).map(([k,v])=>[k,f(v),ci[k]?ci[k].map(f).join(' to '):''] ))+
  table(['Class','Precision','Recall','F1','Support'],m.per_class.map(p=>[p.cls,f(p.precision),f(p.recall),f(p.f1),p.support]))+
  '<h3>Confusion matrix (rows: true, columns: predicted)</h3><table><tr><th></th>'+m.classes.map(c=>`<th>${c}</th>`).join('')+'</tr>'+
  m.confusion.map((r,i)=>{const s=r.reduce((a,b)=>a+b,0);return `<tr><td>${m.classes[i]}</td>`+r.map(v=>`<td style="background:rgba(31,122,116,${v/s});color:${v/s>.5?'#fff':'inherit'}">${v}</td>`).join('')+'</tr>'}).join('')+'</table>');show(slot)}
 if(m.type==='done'){$('#status').textContent=`Finished in ${m.seconds} s`;$('#run').disabled=false}
 if(m.type==='error'){$('#err').textContent=m.message;$('#status').textContent='Run failed. See the message on the right.';$('#run').disabled=false}
});
</script><script>
fetch('default').then(r=>r.json()).then(d=>{if(d){folder=d;$('#run').disabled=false;$('#status').textContent=d}});
</script></body></html>
'''


# ---------- 5b. CNN: ImageNet transfer learning (ResNet18) ----------
SIZE, EPOCHS = 96, 12
WEIGHTS = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
           "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def torch_setup():
    libs, tmp = HERE / "torch_libs", HERE / "tmp"
    if (libs / "installed.ok").exists():
        sys.path.append(str(libs))
    if not (importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision")):
        tmp.mkdir(exist_ok=True)
        emit("log", text="Installing PyTorch next to this file (first time only, several minutes)...")
        subprocess.check_call([PYTHON, "-m", "pip", "install", "--no-cache-dir", "--upgrade", "--target", str(libs),
                               "torch", "torchvision"], env=dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp)))
        (libs / "installed.ok").touch()
        sys.path.append(str(libs))
        importlib.invalidate_caches()
    import torch, torchvision
    return torch, torchvision


def load_cnn(path):
    return cv2.cvtColor(cv2.resize(read(path), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


def to_tensor(torch, batch):
    return torch.from_numpy(((batch / 255.0 - MEAN) / STD).astype(np.float32)).permute(0, 3, 1, 2)


def probabilities(torch, m, X):  # test-time augmentation over the four flips
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = to_tensor(torch, X[i:i + 64])
            out.append(sum(torch.softmax(m(v), 1) for v in (x, x.flip(2), x.flip(3), x.flip(2, 3))) / 4)
    return torch.cat(out).numpy()


def train_cnn(source):
    t0 = time.time()
    torch, tv = torch_setup()
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    paths, y, groups, classes, _, _ = labelled(source)
    tr, te = split(5, y, groups)[0]                       # same hold-out as the classical models
    a, b = split(8, y[tr], None if groups is None else groups[tr])[0]
    fit, val = tr[a], tr[b]                               # validation picks the epoch, never the test set
    emit("log", text="Loading images for the CNN...")
    X = np.stack([load_cnn(p) for p in paths])
    weights = HERE / "resnet18_imagenet.pth"
    if not weights.exists():
        emit("log", text="Downloading ImageNet weights (45 MB)...")
        urllib.request.urlretrieve(WEIGHTS, str(weights) + ".part")
        os.replace(str(weights) + ".part", weights)
    torch.manual_seed(SEED)
    m = tv.models.resnet18()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    m.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")}, strict=False)
    m.fc = torch.nn.Linear(512, len(classes))
    cw = np.sqrt(len(fit) / (len(classes) * np.bincount(y[fit])))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32), label_smoothing=0.05)
    steps = len(fit) // 64
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * max(steps, 1))
    ckpt, start, best, history, kept = out / "cnn_checkpoint.pt", 0, -1.0, [], None
    key = [len(fit), len(classes), SIZE, EPOCHS]
    if ckpt.exists():
        c = torch.load(ckpt, weights_only=False)
        if c["key"] == key:
            m.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
            start, best, history, kept = c["epoch"], c["best"], c["history"], c["kept"]
    for h in history:
        emit("epoch", **h)
    for ep in range(start, EPOCHS):
        m.train()
        order, total = np.random.default_rng(SEED + ep).permutation(fit), 0.0
        for s in range(steps):
            i = order[s * 64:(s + 1) * 64]
            x = to_tensor(torch, X[i])
            for op in (lambda v: v.flip(2), lambda v: v.flip(3), lambda v: v.transpose(2, 3)):
                pick = torch.rand(len(i)) < 0.5
                x[pick] = op(x[pick])
            x = x * (1 + 0.2 * (torch.rand(len(i), 1, 1, 1) - 0.5)) + 0.3 * (torch.rand(len(i), 1, 1, 1) - 0.5)
            loss = loss_fn(m(x), torch.from_numpy(y[i]).long())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item()
            if s % 20 == 0:
                emit("log", text=f"CNN epoch {ep + 1}/{EPOCHS}, batch {s}/{steps}")
        pv = probabilities(torch, m, X[val]).argmax(1)
        score = float(f1_score(y[val], pv, average="macro"))
        if score > best:
            best, kept = score, {k: v.clone() for k, v in m.state_dict().items()}
        history.append({"epoch": ep + 1, "loss": total / max(steps, 1), "f1": score,
                        "acc": float(accuracy_score(y[val], pv))})
        emit("epoch", **history[-1])
        torch.save({"key": key, "epoch": ep + 1, "model": m.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "best": best, "history": history, "kept": kept}, ckpt)
    m.load_state_dict(kept)
    p = probabilities(torch, m, X[te])
    result = {"best": {"model": "CNN ResNet18 (ImageNet transfer)", "strategy": "class-weighted loss"},
              "n_train": len(fit), "n_test": len(te), **report(y[te], p.argmax(1), p, y[fit], classes)}
    result = json.loads(json.dumps(result, default=float))
    torch.save({"state": kept, "classes": classes, "labels": {q.stem: classes[int(c)] for q, c in zip(paths, y)},
                "test": [paths[i].stem for i in te]}, out / "cnn.pt")
    (out / "cnn_results.json").write_text(json.dumps({"history": history, "test": result}, indent=2))
    ckpt.unlink(missing_ok=True)
    emit("results", slot=6, **result)
    emit("done", seconds=round(time.time() - t0), saved=str(out / "cnn.pt"))


def predict(files):
    saved = HERE / "outputs" / "cnn.pt"
    if not saved.exists():
        raise ValueError("Train the CNN first (button: Train CNN).")
    torch, tv = torch_setup()
    c = torch.load(saved, map_location="cpu", weights_only=True)
    held = set(c["test"])
    if isinstance(files, str):  # "random:<dataset folder>"
        pool = [p for p in labelled(files[7:] or default_source())[0] if p.stem in held]
        files = [pool[i] for i in np.random.default_rng().choice(len(pool), min(12, len(pool)), replace=False)]
    if not files:
        return
    m = tv.models.resnet18(num_classes=len(c["classes"]))
    m.load_state_dict(c["state"])
    items = []
    for f, p in zip(map(Path, files), probabilities(torch, m, np.stack([load_cnn(f) for f in files]))):
        k, true = int(p.argmax()), c["labels"].get(f.stem)
        items.append({"name": f.name, "thumb": png(cv2.resize(read(f), (96, 96))), "pred": c["classes"][k],
                      "conf": float(p[k]), "true": true,
                      "top": [[c["classes"][j], float(p[j])] for j in p.argsort()[::-1][:3]],
                      "split": "held-out test" if f.stem in held else "seen in training" if true else "new image"})
    emit("tests", items=items)
    emit("log", text=f"Tested {len(items)} image(s).")


# ---------- Local application server ----------
PICK = ("import sys,tkinter as t;from tkinter import filedialog as f;sys.stdout.reconfigure(encoding='utf-8');"
        "r=t.Tk();r.withdraw();r.attributes('-topmost',1);print(f.askdirectory(title='Dataset folder'))")
TOKEN = secrets.token_urlsafe(8)
busy, closing = threading.Lock(), None


FILES = ("import sys,json,tkinter as t;from tkinter import filedialog as f;sys.stdout.reconfigure(encoding='utf-8');"
         "r=t.Tk();r.withdraw();r.attributes('-topmost',1);print(json.dumps(list(f.askopenfilenames("
         "title='Images to test',filetypes=[('Images','*.jpg *.jpeg *.png')]))))")


def work(job, arg):
    try:
        if job == "run":
            run(arg, HERE / "outputs", 150)
        elif job == "cnn":
            train_cnn(arg)
        else:
            if arg == "pick":
                p = subprocess.run([PYTHON, "-c", FILES], capture_output=True, encoding="utf-8")
                arg = json.loads(p.stdout or "[]")
            predict(arg)
    except BaseException as e:
        emit("error", message=f"{type(e).__name__}: {e}")
    finally:
        busy.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, kind="application/json"):
        data = (body if kind != "application/json" else json.dumps(body)).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def route(self):
        global closing
        prefix = f"/{TOKEN}/"
        if not self.path.startswith(prefix):
            self.send_error(404)
            return None
        route = self.path[len(prefix):]
        if closing and route != "bye":
            closing.cancel()
        return route

    def do_GET(self):
        route = self.route()
        if route == "":
            self.reply(HTML, "text/html")
        elif route == "default":
            self.reply(default_source())
        elif route and route.startswith("events?"):
            self.reply(EVENTS[int(route.split("?")[1]):])
        elif route is not None:
            self.send_error(404)

    def do_POST(self):
        global closing
        route = self.route()
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8")
        if route == "pick":
            p = subprocess.run([PYTHON, "-c", PICK], capture_output=True, encoding="utf-8")
            self.reply(p.stdout.strip())
        elif route in ("run", "cnn", "test"):
            if busy.acquire(blocking=False):
                threading.Thread(target=work, args=(route, body), daemon=True).start()
            else:
                emit("log", text="Another job is still running. Please wait.")
            self.reply(True)
        elif route == "bye":  # window closed: stop unless the page comes back (reload)
            closing = threading.Timer(4, self.server.shutdown)
            closing.start()
            self.reply(True)


def open_window(url):
    roots = [os.environ.get(v) for v in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
    for exe in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
        for root in filter(None, roots):
            if (Path(root) / exe).exists():
                subprocess.Popen([str(Path(root) / exe), f"--app={url}"])
                return
    webbrowser.open(url)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}/{TOKEN}/"
    print("Interface:", url, "(Ctrl+C here stops it)", flush=True)
    open_window(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("Closed.")
