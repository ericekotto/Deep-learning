import os, json, base64, gzip, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Charger données Bank ──────────────────────────────────────────────────────
with open('data/bank_results.json')   as f: BANK_RESULTS  = json.load(f)
with open('data/bank_feat_imp.json')  as f: BANK_FEAT_IMP = json.load(f)
with open('data/bank_corr.json')      as f: BANK_CORR     = json.load(f)
with open('data/bank_stats.json')     as f: BANK_STATS    = json.load(f)
with open('data/bank_cat_info.json')  as f: BANK_CAT_INFO = json.load(f)
with open('data/bank_scatter.json')   as f: BANK_SCATTER  = json.load(f)
with open('data/bank_extra.json')     as f: BANK_EXTRA    = json.load(f)

BANK_MODEL    = joblib.load('models/bank_model.pkl')
BANK_SCALER   = joblib.load('models/bank_scaler.pkl')
BANK_FEATURES = joblib.load('models/bank_features.pkl')

# ── Charger données Fashion ───────────────────────────────────────────────────
with open('data/fashion_results.json')   as f: FASHION_RESULTS   = json.load(f)
with open('data/fashion_info.json')      as f: FASHION_INFO      = json.load(f)
with open('data/fashion_samples.json')   as f: FASHION_SAMPLES   = json.load(f)
with open('data/fashion_per_class.json') as f: FASHION_PER_CLASS = json.load(f)

# ── Chargement modèle Keras (lazy) ───────────────────────────────────────────
_fashion_model = None

def get_fashion_model():
    global _fashion_model
    if _fashion_model is None:
        import tensorflow as tf
        from tensorflow.keras import layers, Sequential
        # Reconstruction manuelle — compatible toutes versions TF 2.x
        model = Sequential([
            layers.Conv2D(32, (3,3), activation='relu', padding='same',
                          input_shape=(28,28,1)),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(64, (3,3), activation='relu', padding='same'),
            layers.MaxPooling2D((2,2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.4),
            layers.Dense(10, activation='softmax')
        ], name='VGGNet')
        model.load_weights('models/fashion_weights.weights.h5')
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        _fashion_model = model
    return _fashion_model

# ═══════════════════════════════════════════════════════════════════
# PAGES
# ═══════════════════════════════════════════════════════════════════
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/bank')
def bank():
    return render_template('bank.html')

@app.route('/fashion')
def fashion():
    return render_template('fashion.html')

# ═══════════════════════════════════════════════════════════════════
# API BANK MARKETING
# ═══════════════════════════════════════════════════════════════════
@app.route('/api/bank/dataset-info')
def bank_dataset_info():
    return jsonify({
        'shape': [41188, 21],
        'n_classes': 2,
        'classes': {'no': 36548, 'yes': 4640},
        'imbalance_ratio': 7.87,
        'numeric_features': ['age','duration','campaign','pdays','previous',
                              'emp.var.rate','cons.price.idx','cons.conf.idx',
                              'euribor3m','nr.employed'],
        'categorical_features': ['job','marital','education','default','housing',
                                  'loan','contact','month','day_of_week','poutcome'],
        'stats':    BANK_STATS,
        'cat_info': BANK_CAT_INFO,
        'learning_type': 'Apprentissage supervisé — Classification binaire',
        'recommended_metrics': ['AUC-ROC','F1-Score','Précision','Rappel'],
        'missing_values': 0,
    })

@app.route('/api/bank/correlation')
def bank_correlation():
    return jsonify(BANK_CORR)

@app.route('/api/bank/scatter')
def bank_scatter():
    return jsonify(BANK_SCATTER)

@app.route('/api/bank/feature-importance')
def bank_feature_importance():
    return jsonify(BANK_FEAT_IMP)

@app.route('/api/bank/results')
def bank_results():
    return jsonify(BANK_RESULTS)

@app.route('/api/bank/extra')
def bank_extra():
    return jsonify(BANK_EXTRA)

@app.route('/api/bank/predict', methods=['POST'])
def bank_predict():
    try:
        import pandas as pd
        data = request.get_json(force=True)
        row = {
            'age':            float(data.get('age', 40)),
            'duration':       float(data.get('duration', 200)),
            'campaign':       float(data.get('campaign', 2)),
            'pdays':          float(data.get('pdays', 999)),
            'previous':       float(data.get('previous', 0)),
            'emp.var.rate':   float(data.get('emp_var_rate', 1.1)),
            'cons.price.idx': float(data.get('cons_price_idx', 93.99)),
            'cons.conf.idx':  float(data.get('cons_conf_idx', -36.4)),
            'euribor3m':      float(data.get('euribor3m', 4.857)),
            'nr.employed':    float(data.get('nr_employed', 5191.0)),
            'job':         data.get('job', 'admin.'),
            'marital':     data.get('marital', 'single'),
            'education':   data.get('education', 'university.degree'),
            'default':     data.get('default', 'no'),
            'housing':     data.get('housing', 'yes'),
            'loan':        data.get('loan', 'no'),
            'contact':     data.get('contact', 'cellular'),
            'month':       data.get('month', 'may'),
            'day_of_week': data.get('day_of_week', 'mon'),
            'poutcome':    data.get('poutcome', 'nonexistent'),
        }
        df_row  = pd.DataFrame([row])
        cat_cols = df_row.select_dtypes(include='object').columns.tolist()
        df_enc  = pd.get_dummies(df_row, columns=cat_cols, drop_first=True)
        for col in BANK_FEATURES:
            if col not in df_enc.columns:
                df_enc[col] = 0
        df_enc = df_enc[BANK_FEATURES]
        X    = BANK_SCALER.transform(df_enc)
        pred = int(BANK_MODEL.predict(X)[0])
        prob = float(BANK_MODEL.predict_proba(X)[0][1])
        return jsonify({
            'prediction':      'Oui — Souscription probable' if pred == 1 else 'Non — Souscription improbable',
            'probability_yes': round(prob * 100, 2),
            'probability_no':  round((1 - prob) * 100, 2),
            'class': pred,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ═══════════════════════════════════════════════════════════════════
# API FASHION MNIST
# ═══════════════════════════════════════════════════════════════════
@app.route('/api/fashion/dataset-info')
def fashion_dataset_info():
    return jsonify({**FASHION_INFO, 'samples': FASHION_SAMPLES})

@app.route('/api/fashion/results')
def fashion_results_route():
    return jsonify(FASHION_RESULTS)

@app.route('/api/fashion/per-class')
def fashion_per_class():
    return jsonify(FASHION_PER_CLASS)

@app.route('/api/fashion/predict', methods=['POST'])
def fashion_predict():
    try:
        from PIL import Image
        from io import BytesIO
        data    = request.get_json(force=True)
        img_b64 = data.get('image', '')
        if not img_b64:
            return jsonify({'error': 'Image manquante'}), 400
        img_data = base64.b64decode(img_b64.split(',')[-1])
        img  = Image.open(BytesIO(img_data)).convert('L').resize((28, 28))
        arr  = np.array(img).astype('float32')
        if arr.mean() > 127:
            arr = 255.0 - arr
        arr = (arr / 255.0).reshape(1, 28, 28, 1)
        model    = get_fashion_model()
        probs    = model.predict(arr, verbose=0)[0]
        class_names = FASHION_INFO['class_names']
        pred_idx = int(np.argmax(probs))
        return jsonify({
            'prediction': class_names[pred_idx],
            'confidence': round(float(probs[pred_idx]) * 100, 2),
            'all_probs':  {class_names[i]: round(float(probs[i]) * 100, 2)
                           for i in range(10)},
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ═══════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
