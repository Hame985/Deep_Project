# -*- coding: utf-8 -*-
import contextlib
import html
import io
import json
import math
import sys
import threading
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")

from src.config import get_config
from src.preprocessing import clean_text

TFIDF_MODELS = {
    "tfidf_logreg": ("Logistic Regression", True),
    "tfidf_logreg_no_emoji": ("Logistic Regression (بدون إيموجي)", False),
}
DEEP_MODELS = {
    "lstm_baseline": ("LSTM", "02_baselines"),
    "bilstm_ND": ("BiLSTM (ND)", "03_paper_models"),
    "bilstm_N": ("BiLSTM (N)", "03_paper_models"),
    "bilstm_D": ("BiLSTM (D)", "03_paper_models"),
    "cnn_bilstm_ND": ("CNN-BiLSTM (ND)", "03_paper_models"),
    "cnn_bilstm_N": ("CNN-BiLSTM (N)", "03_paper_models"),
    "cnn_bilstm_D": ("CNN-BiLSTM (D)", "03_paper_models"),
}


def esc(x):
    return html.escape(str(x), quote=True)


def pad_post(seqs, maxlen):
    out = np.zeros((len(seqs), maxlen), dtype="int32")
    for i, s in enumerate(seqs):
        s = s[:maxlen]
        out[i, : len(s)] = s
    return out


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


class Engine:
    def __init__(self):
        self.cfg = get_config()
        self.lock = threading.Lock()
        self.tfidf = {}
        self.deep = {}
        self._split_cache = None
        self._tok = None

    def _split(self):
        if self._split_cache is None:
            from sklearn.model_selection import train_test_split
            from src.data_loader import detect_columns, load_dataset, prepare_binary
            from src.preprocessing import preprocess_dataframe

            cfg = self.cfg
            with contextlib.redirect_stdout(io.StringIO()):
                raw = load_dataset(cfg)
                text_col, label_col = detect_columns(raw, cfg)
                df = preprocess_dataframe(prepare_binary(raw, text_col, label_col), cfg)
            train, rest = train_test_split(df, test_size=cfg.test_size + cfg.val_size, stratify=df.y, random_state=cfg.seed)
            val, test = train_test_split(rest, test_size=cfg.test_size / (cfg.test_size + cfg.val_size), stratify=rest.y, random_state=cfg.seed)
            self._split_cache = [d.reset_index(drop=True) for d in (train, val, test)]
        return self._split_cache

    def _tfidf_ok(self, pipe):
        try:
            p = pipe.predict_proba(["اختبار 😍", "سيء 💔"])
            vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
            vec.transform(["اختبار"])
            _ = clf.coef_[0], clf.intercept_[0], vec.vocabulary_
            return p.shape == (2, 2) and bool(np.isfinite(p).all())
        except Exception:
            return False

    def load_tfidf(self, name):
        if name in self.tfidf:
            return self.tfidf[name]
        import joblib

        keep_emoji = TFIDF_MODELS[name][1]
        path = self.cfg.output_dir / "02_baselines" / name / "model.joblib"
        pipe = None
        try:
            pipe = joblib.load(path)
            if not self._tfidf_ok(pipe):
                pipe = None
        except Exception:
            pipe = None
        if pipe is None:
            from src.baselines import train_tfidf_logreg

            train = self._split()[0]
            pipe = train_tfidf_logreg(train.clean_text.tolist(), train.y.values, self.cfg, keep_emoji=keep_emoji)
        self.tfidf[name] = pipe
        return pipe

    def _tok_bundle(self):
        if self._tok is None:
            from src.preprocessing import tokenize_and_pad

            train, val, test = self._split()
            tok, _, _, x_test, _ = tokenize_and_pad(train.clean_text.tolist(), val.clean_text.tolist(), test.clean_text.tolist(), self.cfg)
            self._tok = (tok, x_test, test.y.values)
        return self._tok

    def load_deep(self, name):
        if name in self.deep:
            return self.deep[name]
        import pandas as pd
        from tensorflow.keras.models import load_model

        folder = self.cfg.output_dir / DEEP_MODELS[name][1] / name
        tok, x_test, y_test = self._tok_bundle()
        model = load_model(folder / "model.keras")
        prob = model.predict(x_test, verbose=0).reshape(-1)
        acc = float(((prob >= 0.5).astype(int) == y_test).mean())
        expected = float(pd.read_csv(folder / "metrics.csv").iloc[0]["accuracy"])
        if abs(acc - expected) > 0.02:
            raise RuntimeError(f"تعذر التحقق من النموذج ({acc:.4f} مقابل {expected:.4f})")
        self.deep[name] = {"model": model, "tok": tok}
        return self.deep[name]

    def models(self):
        items = [{"id": k, "label": v[0]} for k, v in TFIDF_MODELS.items()]
        try:
            import tensorflow  # noqa: F401

            tf_ok = True
        except Exception:
            tf_ok = False
        if tf_ok:
            for k, (label, group) in DEEP_MODELS.items():
                if (self.cfg.output_dir / group / k / "model.keras").exists():
                    items.append({"id": k, "label": label})
        return items

    def analyze(self, text, model):
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "اكتب الجملة أولًا"}
        if len(text) > 2000:
            return {"ok": False, "error": "الجملة طويلة (الحد الأقصى 2000 حرف)"}
        if model not in TFIDF_MODELS and model not in DEEP_MODELS:
            return {"ok": False, "error": "اختر النموذج"}
        clean = clean_text(text, self.cfg)
        if not clean.strip():
            return {"ok": False, "error": "لا يوجد نص صالح بعد التنظيف"}
        try:
            with self.lock:
                if model in TFIDF_MODELS:
                    return self._analyze_tfidf(text, clean, model)
                return self._analyze_deep(text, clean, model)
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}

    def _analyze_tfidf(self, text, clean, name):
        pipe = self.load_tfidf(name)
        vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
        prob = float(pipe.predict_proba([clean])[0, 1])
        pre = vec.build_preprocessor()
        tokens = vec.build_tokenizer()(pre(clean))
        terms = []
        for t in vec.build_analyzer()(clean):
            if t not in terms:
                terms.append(t)
        X = vec.transform([clean]).tocsr()
        vocab = vec.vocabulary_
        coef = clf.coef_[0]
        bias = float(clf.intercept_[0])
        alone = pipe.predict_proba(terms)[:, 1] if terms else []
        rows, total = [], 0.0
        for t, pa in zip(terms, alone):
            if t in vocab:
                j = vocab[t]
                x = float(X[0, j])
                w = float(coef[j])
                c = w * x
                total += c
                rows.append((t, "كلمتان" if " " in t else "كلمة", True, x, w, c, float(pa)))
            else:
                rows.append((t, "كلمتان" if " " in t else "كلمة", False, 0.0, 0.0, 0.0, float(pa)))
        z = bias + total
        body = []
        body.append(_sec("1", "الجملة الأصلية", f'<div class="sa-text">{esc(text)}</div>'))
        body.append(_sec("2", "بعد التنظيف", f'<div class="sa-text">{esc(clean)}</div>'))
        body.append(_sec("3", f"التقسيم إلى توكنز ({len(tokens)})", _chips(tokens)))
        trs = []
        for t, kind, inv, x, w, c, pa in rows[:80]:
            cls = "sa-pos" if c > 0 else ("sa-neg" if c < 0 else "")
            trs.append(
                f"<tr><td class='sa-ltr'>{esc(t)}</td><td>{kind}</td><td>{'داخل القاموس' if inv else 'خارج القاموس'}</td>"
                f"<td class='sa-num'>{x:.4f}</td><td class='sa-num'>{w:+.4f}</td>"
                f"<td class='sa-num {cls}'>{c:+.4f}</td><td class='sa-num'>{pa*100:.1f}%</td></tr>"
            )
        table = (
            "<div class='sa-scroll'><table class='sa-tbl'><thead><tr><th>التوكن</th><th>النوع</th><th>القاموس</th><th>TF-IDF</th>"
            "<th>معامل النموذج</th><th>المساهمة</th><th>احتمال إيجابي للتوكن وحده</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table></div>"
        )
        body.append(_sec("4", "التمثيل الرقمي لكل توكن", table))
        calc = (
            "<div class='sa-eq'>"
            f"<div>b = {bias:+.4f}</div>"
            f"<div>Σ ( w × x ) = {total:+.4f}</div>"
            f"<div>z = b + Σ ( w × x ) = <b>{z:+.4f}</b></div>"
            f"<div>p = {_frac('1', f'1 + e<sup>−({z:+.4f})</sup>')} = <b>{prob:.4f}</b></div>"
            "</div>"
        )
        body.append(_sec("5", "حساب الناتج", calc))
        return _result(prob, "".join(body))

  
def _analyze_deep(self, text, clean, name):
    from lime.lime_text import LimeTextExplainer

    d = self.load_deep(name)
    model, tok = d["model"], d["tok"]
    maxlen = self.cfg.max_sequence_length

       tokens = clean.split()
    n = len(tokens)

   
    def predict_fn(texts):
        cleaned = [clean_text(t, self.cfg) for t in texts]
        seqs = tok.texts_to_sequences(cleaned)
        x = pad_post(seqs, maxlen)

        p = model.predict(x, verbose=0).reshape(-1)
        return np.column_stack([1 - p, p])

 
    prob = float(predict_fn([text])[0, 1])

    explainer = LimeTextExplainer(
        class_names=["negative", "positive"],
        random_state=self.cfg.seed
    )

 
    exp = explainer.explain_instance(
        text,
        predict_fn,
        labels=(1,),
        num_features=12,
        num_samples=self.cfg.lime_num_samples
    )

   
    weights = exp.as_list(label=1)

    # إنشاء جدول نتائج LIME
    trs = []

    for feature, weight in weights:
        cls = "sa-pos" if weight > 0 else (
            "sa-neg" if weight < 0 else ""
        )

        direction = (
            "يدعم الإيجابي" if weight > 0
            else "يدعم السلبي" if weight < 0
            else "تأثير محايد"
        )

        trs.append(
            f"<tr>"
            f"<td class='sa-ltr'>{esc(feature)}</td>"
            f"<td class='sa-num {cls}'>{weight:+.6f}</td>"
            f"<td>{direction}</td>"
            f"</tr>"
        )

    table = (
        "<div class='sa-scroll'><table class='sa-tbl'>"
        "<thead><tr>"
        "<th>الكلمة / Feature</th>"
        "<th>وزن LIME</th>"
        "<th>اتجاه التأثير</th>"
        "</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )

    # تمثيل النص كأرقام
    seq = tok.texts_to_sequences([clean])[0]
    padded = pad_post([seq], maxlen)[0].tolist()

    shown = " ".join(str(v) for v in padded[:max(n, 1)])

    vec_html = (
        f"<div class='sa-eq sa-ltr'>"
        f"[ {esc(shown)}"
        f"{' , 0 × ' + str(maxlen - min(n, maxlen)) if maxlen > n else ''} ]"
        f"<div class='sa-sub'>الطول = {maxlen}</div>"
        f"</div>"
    )

    # عرض النتائج
    body = []

    body.append(
        _sec("1", "الجملة الأصلية",
             f'<div class="sa-text">{esc(text)}</div>')
    )

    body.append(
        _sec("2", "بعد التنظيف",
             f'<div class="sa-text">{esc(clean)}</div>')
    )

    body.append(
        _sec("3", f"التقسيم إلى توكنز ({n})", _chips(tokens))
    )

    body.append(
        _sec("4", "تفسير الكلمات باستخدام LIME", table)
    )

    body.append(
        _sec("5", "المدخل إلى الشبكة", vec_html)
    )

    body.append(
        _sec("6", "ناتج النموذج",
             f"<div class='sa-eq'><div>p = <b>{prob:.4f}</b></div></div>")
    )

    return _result(prob, "".join(body))

       


def _frac(n, d):
    return f"<span class='sa-frac'><span class='sa-n'>{n}</span><span class='sa-d'>{d}</span></span>"


def _chips(tokens):
    return "<div class='sa-chips'>" + "".join(f"<span class='sa-chip'>{esc(t)}</span>" for t in tokens) + "</div>"


def _sec(num, title, body):
    return f"<section class='sa-sec'><h3><span class='sa-no'>{num}</span>{esc(title)}</h3>{body}</section>"


def _result(prob, body):
    pos = prob >= 0.5
    label = "إيجابي" if pos else "سلبي"
    head = (
        f"<div class='sa-verdict {'sa-vpos' if pos else 'sa-vneg'}'>"
        f"<div class='sa-vlabel'>{label}</div>"
        f"<div class='sa-vsub'>احتمال إيجابي {prob*100:.1f}% · احتمال سلبي {(1-prob)*100:.1f}%</div>"
        f"<div class='sa-bar'><div class='sa-bn' style='width:{(1-prob)*100:.2f}%'></div><div class='sa-bp' style='width:{prob*100:.2f}%'></div></div>"
        "</div>"
    )
    return {"ok": True, "label": label, "prob": prob, "html": head + body}


CSS = """
.sa-root{direction:rtl;font-family:"Segoe UI",Tahoma,"Noto Naskh Arabic","Noto Sans Arabic",Arial,sans-serif;color:#1f2933;background:#f6f7f9;padding:22px;border-radius:10px;max-width:920px;margin:0 auto;line-height:1.7;box-sizing:border-box}
.sa-root *{box-sizing:border-box}
.sa-title{font-size:22px;font-weight:600;margin:0 0 16px;color:#243b53}
.sa-panel{background:#fff;border:1px solid #e1e5ea;border-radius:8px;padding:16px}
.sa-field{margin-bottom:12px}
.sa-field label{display:block;font-size:14px;color:#52606d;margin-bottom:5px}
.sa-root textarea{width:100%;min-height:96px;padding:10px 12px;font-size:17px;font-family:inherit;border:1px solid #cbd2d9;border-radius:6px;background:#fff;color:#1f2933;resize:vertical;direction:auto;text-align:start}
.sa-root select{width:100%;padding:9px 10px;font-size:15px;font-family:inherit;border:1px solid #cbd2d9;border-radius:6px;background:#fff;color:#1f2933}
.sa-root textarea:focus,.sa-root select:focus{outline:none;border-color:#6f8fb5;box-shadow:0 0 0 3px #e3ecf6}
.sa-row{display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap}
.sa-row .sa-field{flex:1;min-width:220px;margin-bottom:0}
.sa-btn{background:#3f6a9a;color:#fff;border:0;border-radius:6px;padding:10px 30px;font-size:15px;font-family:inherit;cursor:pointer}
.sa-btn:hover{background:#365d89}.sa-btn:disabled{opacity:.6;cursor:default}
.sa-out{margin-top:16px}
.sa-err{background:#fbeeee;border:1px solid #efc9c6;color:#9b2c2c;border-radius:6px;padding:10px 14px}
.sa-verdict{border-radius:8px;padding:16px 18px;margin-bottom:12px;border:1px solid}
.sa-vpos{background:#edf7f0;border-color:#c5e3cf;color:#216b3d}
.sa-vneg{background:#fbefee;border-color:#efcfcc;color:#9b2c2c}
.sa-vlabel{font-size:26px;font-weight:600}
.sa-vsub{font-size:14px;margin:2px 0 10px;color:#52606d}
.sa-bar{display:flex;height:10px;border-radius:5px;overflow:hidden;background:#e4e7eb;direction:ltr}
.sa-bn{background:#d98a85}.sa-bp{background:#7fbf95}
.sa-sec{background:#fff;border:1px solid #e1e5ea;border-radius:8px;padding:14px 16px;margin-bottom:10px}
.sa-sec h3{margin:0 0 10px;font-size:15px;font-weight:600;color:#243b53;display:flex;align-items:center;gap:8px}
.sa-no{display:inline-flex;width:22px;height:22px;border-radius:50%;background:#e8eef5;color:#3f6a9a;font-size:12px;align-items:center;justify-content:center}
.sa-text{font-size:16px;word-break:break-word}
.sa-chips{display:flex;flex-wrap:wrap;gap:6px}
.sa-chip{background:#eef2f6;border:1px solid #d9e0e7;border-radius:5px;padding:2px 10px;font-size:15px}
.sa-scroll{overflow-x:auto}
.sa-tbl{border-collapse:collapse;width:100%;font-size:14px}
.sa-tbl th{background:#f0f3f7;color:#3e4c59;font-weight:600;text-align:center;padding:7px 8px;border:1px solid #dde2e8;white-space:nowrap}
.sa-tbl td{padding:6px 8px;border:1px solid #e6e9ee;text-align:center}
.sa-tbl tr:nth-child(even) td{background:#fafbfc}
.sa-ltr{direction:ltr;unicode-bidi:isolate}
.sa-num{direction:ltr;font-variant-numeric:tabular-nums}
.sa-pos{color:#216b3d;font-weight:600}.sa-neg{color:#9b2c2c;font-weight:600}
.sa-eq{direction:ltr;text-align:center;font-family:"Cambria Math","DejaVu Serif",serif;font-size:17px;padding:6px 0;line-height:2.4}
.sa-sub{font-family:inherit;font-size:13px;color:#7b8794}
.sa-frac{display:inline-block;vertical-align:middle;text-align:center;margin:0 4px}
.sa-frac .sa-n{display:block;border-bottom:1.5px solid #1f2933;padding:0 8px}
.sa-frac .sa-d{display:block;padding:0 8px}
"""

SCRIPT = """
(function(){
  var root=document.getElementById('sa-root');
  var models=__MODELS__;
  var sel=root.querySelector('.sa-model'),txt=root.querySelector('.sa-input'),btn=root.querySelector('.sa-btn'),out=root.querySelector('.sa-out');
  models.forEach(function(m){var o=document.createElement('option');o.value=m.id;o.textContent=m.label;sel.appendChild(o);});
  function call(text,model){
    if(window.google&&google.colab&&google.colab.kernel&&google.colab.kernel.invokeFunction){
      return google.colab.kernel.invokeFunction('sa_analyze',[text,model],{}).then(function(r){return r.data['application/json'];});
    }
    return fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:text,model:model})}).then(function(r){return r.json();});
  }
  function run(){
    var text=txt.value;
    if(!text.trim()){out.innerHTML='<div class="sa-err">اكتب الجملة أولًا</div>';return;}
    btn.disabled=true;btn.textContent='جارٍ التحليل';
    call(text,sel.value).then(function(r){
      out.innerHTML=r.ok?r.html:'<div class="sa-err"></div>';
      if(!r.ok){out.firstChild.textContent=r.error;}
    }).catch(function(e){out.innerHTML='<div class="sa-err"></div>';out.firstChild.textContent=String(e);})
    .then(function(){btn.disabled=false;btn.textContent='تحليل';});
  }
  btn.addEventListener('click',run);
  txt.addEventListener('keydown',function(e){if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();run();}});
})();
"""


def widget_html(models):
    script = SCRIPT.replace("__MODELS__", json.dumps(models, ensure_ascii=False))
    return (
        f"<style>{CSS}</style>"
        "<div class='sa-root' id='sa-root'>"
        "<h1 class='sa-title'>تحليل المشاعر</h1>"
        "<div class='sa-panel'>"
        "<div class='sa-field'><label>الجملة</label><textarea class='sa-input' dir='auto'></textarea></div>"
        "<div class='sa-row'><div class='sa-field'><label>النموذج</label><select class='sa-model'></select></div>"
        "<button class='sa-btn' type='button'>تحليل</button></div></div>"
        "<div class='sa-out'></div></div>"
        f"<script>{script}</script>"
    )


def page_html(models):
    return (
        "<!doctype html><html lang='ar' dir='rtl'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'><title>تحليل المشاعر</title>"
        "<style>body{margin:0;padding:24px;background:#eceff3}</style></head><body>"
        f"{widget_html(models)}</body></html>"
    )


ENGINE = Engine()
