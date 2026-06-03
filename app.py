"""
ChurnSight AI — Gaussian Naive Bayes Churn Predictor
A stunning 3D Streamlit UI for predicting customer attrition.

Run with:
    pip install streamlit scikit-learn joblib plotly
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import warnings
import os

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSight AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    import joblib
    # Place naive.joblib in the same directory as this script
    path = os.path.join(os.path.dirname(__file__), "naive.joblib")
    return joblib.load(path)

try:
    model = load_model()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    MODEL_ERROR = str(e)

# ── Global CSS + 3D Styling ────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:ital,wght@0,300;0,400;0,600;1,300&display=swap');

/* ── CSS Variables ── */
:root {
  --bg-deep:    #050a18;
  --bg-card:    rgba(10, 20, 50, 0.72);
  --cyan:       #00f5ff;
  --purple:     #bf5af2;
  --gold:       #ffd60a;
  --green:      #30d158;
  --red:        #ff453a;
  --text:       #e0eaff;
  --muted:      #7a8fc4;
  --border:     rgba(0, 245, 255, 0.18);
  --glow-cyan:  0 0 20px rgba(0,245,255,0.45);
  --glow-purple:0 0 20px rgba(191,90,242,0.45);
}

/* ── Base Reset ── */
html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg-deep) !important;
  color: var(--text) !important;
  font-family: 'Exo 2', sans-serif !important;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: rgba(5,10,24,0.95) !important; }

/* ── Streamlit element overrides ── */
div[data-testid="stMarkdownContainer"] p { color: var(--text); }

/* sliders */
[data-testid="stSlider"] > div > div > div {
  background: linear-gradient(90deg, var(--cyan), var(--purple)) !important;
}
[data-testid="stSlider"] label { color: var(--muted) !important; font-size: 0.82rem !important; }

/* selectbox */
[data-testid="stSelectbox"] label { color: var(--muted) !important; font-size: 0.82rem !important; }
[data-testid="stSelectbox"] > div > div {
  background: rgba(10,20,50,0.8) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
}

/* number input */
[data-testid="stNumberInput"] label { color: var(--muted) !important; font-size: 0.82rem !important; }
[data-testid="stNumberInput"] input {
  background: rgba(10,20,50,0.8) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
}

/* button */
[data-testid="stButton"] > button {
  width: 100%;
  padding: 0.9rem 2rem;
  font-family: 'Orbitron', monospace;
  font-weight: 700;
  font-size: 1rem;
  letter-spacing: 0.12em;
  color: var(--bg-deep);
  background: linear-gradient(135deg, var(--cyan) 0%, var(--purple) 100%);
  border: none;
  border-radius: 12px;
  box-shadow: var(--glow-cyan), var(--glow-purple);
  cursor: pointer;
  transition: transform 0.2s, box-shadow 0.2s;
}
[data-testid="stButton"] > button:hover {
  transform: translateY(-3px) scale(1.02);
  box-shadow: 0 0 40px rgba(0,245,255,0.7), 0 0 40px rgba(191,90,242,0.7);
}

/* tabs */
[data-testid="stTabs"] button {
  font-family: 'Exo 2', sans-serif !important;
  color: var(--muted) !important;
  border-radius: 8px 8px 0 0 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--cyan) !important;
  border-bottom: 2px solid var(--cyan) !important;
  background: rgba(0,245,255,0.06) !important;
}

/* metric */
[data-testid="metric-container"] {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1.4rem;
  backdrop-filter: blur(12px);
}
[data-testid="metric-container"] label {
  color: var(--muted) !important;
  font-size: 0.78rem !important;
  letter-spacing: 0.08em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
  color: var(--cyan) !important;
  font-family: 'Orbitron', monospace !important;
  font-size: 1.6rem !important;
}

/* hide Streamlit branding */
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

/* ── Custom glass card ── */
.glass-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.6rem 2rem;
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 8px 32px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.06);
  margin-bottom: 1.2rem;
  transition: transform 0.3s, box-shadow 0.3s;
}
.glass-card:hover {
  transform: translateY(-4px) rotateX(1deg);
  box-shadow: 0 16px 48px rgba(0,0,0,0.6), 0 0 24px rgba(0,245,255,0.12);
}

/* ── Section label ── */
.section-label {
  font-family: 'Orbitron', monospace;
  font-size: 0.7rem;
  letter-spacing: 0.22em;
  color: var(--cyan);
  text-transform: uppercase;
  margin-bottom: 0.5rem;
  opacity: 0.75;
}

/* ── Prediction badge ── */
.pred-badge {
  display: inline-block;
  padding: 0.4rem 1.4rem;
  border-radius: 50px;
  font-family: 'Orbitron', monospace;
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.15em;
  margin-top: 0.4rem;
}
.pred-churn  { background: rgba(255,69,58,0.15);  border: 1px solid var(--red);   color: var(--red);   box-shadow: 0 0 16px rgba(255,69,58,0.35); }
.pred-retain { background: rgba(48,209,88,0.12);  border: 1px solid var(--green); color: var(--green); box-shadow: 0 0 16px rgba(48,209,88,0.35); }

/* ── Confidence bar ── */
.conf-track {
  height: 10px;
  background: rgba(255,255,255,0.07);
  border-radius: 5px;
  overflow: hidden;
  margin: 0.5rem 0 1rem;
}
.conf-fill-churn  { height: 100%; border-radius: 5px; background: linear-gradient(90deg, #ff453a, #ff6b35); transition: width 0.8s cubic-bezier(.34,1.56,.64,1); }
.conf-fill-retain { height: 100%; border-radius: 5px; background: linear-gradient(90deg, #30d158, #00f5ff); transition: width 0.8s cubic-bezier(.34,1.56,.64,1); }
</style>
""", unsafe_allow_html=True)

# ── 3D Hero + Three.js background ─────────────────────────────────────────────
import streamlit.components.v1 as components

components.html("""
<!DOCTYPE html>
<html>
<head>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #050a18; overflow: hidden; font-family: 'Orbitron', monospace; }
  canvas { display: block; }
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=Exo+2:wght@300;600&display=swap');

  .hero-overlay {
    position: absolute; inset: 0;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    pointer-events: none;
    z-index: 10;
  }
  .title-wrap { text-align: center; animation: fadeUp 1.2s ease both; }
  .title-main {
    font-family: 'Orbitron', monospace;
    font-size: clamp(2.2rem, 6vw, 4rem);
    font-weight: 900;
    letter-spacing: 0.18em;
    background: linear-gradient(135deg, #00f5ff 0%, #bf5af2 60%, #ffd60a 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    filter: drop-shadow(0 0 20px rgba(0,245,255,0.4));
    line-height: 1.1;
  }
  .title-sub {
    font-family: 'Exo 2', sans-serif;
    font-size: clamp(0.75rem, 2vw, 1rem);
    font-weight: 300;
    letter-spacing: 0.35em;
    color: rgba(0,245,255,0.6);
    margin-top: 0.6rem;
    text-transform: uppercase;
  }
  .pill {
    margin-top: 1.4rem;
    display: flex; gap: 1rem;
  }
  .pill span {
    padding: 0.3rem 1rem;
    border-radius: 50px;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    font-family: 'Exo 2', sans-serif;
    font-weight: 600;
    color: #050a18;
  }
  .pill .p1 { background: #00f5ff; box-shadow: 0 0 14px rgba(0,245,255,0.5); }
  .pill .p2 { background: #bf5af2; box-shadow: 0 0 14px rgba(191,90,242,0.5); }
  .pill .p3 { background: #ffd60a; box-shadow: 0 0 14px rgba(255,214,10,0.4); }

  @keyframes fadeUp {
    from { opacity:0; transform: translateY(30px); }
    to   { opacity:1; transform: translateY(0); }
  }

  /* Scanline overlay */
  .scanlines {
    position: absolute; inset: 0; pointer-events: none; z-index: 5;
    background: repeating-linear-gradient(
      to bottom,
      transparent 0px, transparent 3px,
      rgba(0,245,255,0.018) 3px, rgba(0,245,255,0.018) 4px
    );
  }

  /* Corner decorations */
  .corner { position:absolute; width:40px; height:40px; border-color: rgba(0,245,255,0.4); border-style:solid; }
  .tl { top:12px; left:12px; border-width:2px 0 0 2px; }
  .tr { top:12px; right:12px; border-width:2px 2px 0 0; }
  .bl { bottom:12px; left:12px; border-width:0 0 2px 2px; }
  .br { bottom:12px; right:12px; border-width:0 2px 2px 0; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div class="scanlines"></div>
<div class="corner tl"></div>
<div class="corner tr"></div>
<div class="corner bl"></div>
<div class="corner br"></div>

<div class="hero-overlay">
  <div class="title-wrap">
    <div class="title-main">CHURNSIGHT AI</div>
    <div class="title-sub">Customer Attrition Intelligence Platform</div>
    <div class="pill">
      <span class="p1">GAUSSIAN NB</span>
      <span class="p2">35 FEATURES</span>
      <span class="p3">BINARY CLASS</span>
    </div>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setClearColor(0x050a18, 1);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
camera.position.z = 5;

/* ── Particle cloud ── */
const N = 1400;
const positions = new Float32Array(N * 3);
const colors    = new Float32Array(N * 3);
const sizes     = new Float32Array(N);

const palette = [
  new THREE.Color(0x00f5ff),
  new THREE.Color(0xbf5af2),
  new THREE.Color(0xffd60a),
  new THREE.Color(0x30d158),
];

for (let i = 0; i < N; i++) {
  const r = 4 + Math.random() * 4;
  const θ = Math.random() * Math.PI * 2;
  const φ = Math.acos(2 * Math.random() - 1);
  positions[i*3]   = r * Math.sin(φ) * Math.cos(θ);
  positions[i*3+1] = r * Math.sin(φ) * Math.sin(θ);
  positions[i*3+2] = r * Math.cos(φ);

  const c = palette[Math.floor(Math.random() * palette.length)];
  colors[i*3]   = c.r; colors[i*3+1] = c.g; colors[i*3+2] = c.b;
  sizes[i] = 0.5 + Math.random() * 2.5;
}

const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
geo.setAttribute('color',    new THREE.BufferAttribute(colors, 3));
geo.setAttribute('size',     new THREE.BufferAttribute(sizes, 1));

const mat = new THREE.PointsMaterial({
  size: 0.06, vertexColors: true,
  transparent: true, opacity: 0.85,
  sizeAttenuation: true,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const points = new THREE.Points(geo, mat);
scene.add(points);

/* ── Wireframe torus knot ── */
const torusGeo = new THREE.TorusKnotGeometry(1.6, 0.38, 180, 24, 2, 3);
const torusMat = new THREE.MeshBasicMaterial({
  color: 0x00f5ff, wireframe: true,
  transparent: true, opacity: 0.07,
});
const torus = new THREE.Mesh(torusGeo, torusMat);
scene.add(torus);

/* ── Inner glow ring ── */
const ringGeo = new THREE.TorusGeometry(1.1, 0.01, 8, 200);
const ringMat = new THREE.MeshBasicMaterial({ color: 0xbf5af2, transparent: true, opacity: 0.4 });
const ring = new THREE.Mesh(ringGeo, ringMat);
ring.rotation.x = Math.PI / 3;
scene.add(ring);

const ring2Geo = new THREE.TorusGeometry(1.55, 0.008, 8, 200);
const ring2Mat = new THREE.MeshBasicMaterial({ color: 0x00f5ff, transparent: true, opacity: 0.25 });
const ring2 = new THREE.Mesh(ring2Geo, ring2Mat);
ring2.rotation.x = -Math.PI / 5;
ring2.rotation.y = Math.PI / 4;
scene.add(ring2);

/* ── Grid floor ── */
const gridHelper = new THREE.GridHelper(30, 30, 0x00f5ff, 0x0a1428);
gridHelper.position.y = -3;
gridHelper.material.transparent = true;
gridHelper.material.opacity = 0.2;
scene.add(gridHelper);

/* ── Animation ── */
let t = 0;
function animate() {
  requestAnimationFrame(animate);
  t += 0.008;

  points.rotation.y += 0.0015;
  points.rotation.x += 0.0006;

  torus.rotation.x += 0.003;
  torus.rotation.y += 0.005;

  ring.rotation.z  += 0.008;
  ring2.rotation.z -= 0.006;

  gridHelper.position.z = (t * 0.4) % 1;

  camera.position.x = Math.sin(t * 0.15) * 0.6;
  camera.position.y = Math.cos(t * 0.1) * 0.3;
  camera.lookAt(scene.position);

  renderer.render(scene, camera);
}
animate();

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
</script>
</body>
</html>
""", height=340)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────

if not MODEL_LOADED:
    st.error(f"⚠️ Could not load model: {MODEL_ERROR}\n\nPlace `naive.joblib` in the same folder as `app.py`.")
    st.stop()

# ── Layout: two columns ───────────────────────────────────────────────────────
left, spacer, right = st.columns([1.15, 0.05, 0.9])

# ╔══════════════════════════════════════════════════════╗
# ║                   INPUT PANEL                        ║
# ╚══════════════════════════════════════════════════════╝
with left:
    st.markdown('<div class="section-label">⬡ Customer Profile Input</div>', unsafe_allow_html=True)

    tab_demo, tab_acct, tab_activity = st.tabs(
        ["👤  Demographics", "💳  Account Info", "📊  Activity Metrics"]
    )

    # ── TAB 1 – Demographics ─────────────────────────────
    with tab_demo:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            age = st.slider("Customer Age", 18, 80, 45, help="Age in years")
            gender = st.selectbox("Gender", ["Female", "Male"])
            education = st.selectbox("Education Level", [
                "Uneducated", "High School", "Graduate",
                "Post-Graduate", "Doctorate", "Unknown"
            ])

        with d_col2:
            dependents = st.slider("Dependents", 0, 5, 2, help="Number of dependents")
            marital = st.selectbox("Marital Status", ["Single", "Married", "Unknown"])
            income = st.selectbox("Income Category", [
                "Less than $40K", "$40K - $60K",
                "$60K - $80K", "$80K - $120K",
                "$120K +", "Unknown"
            ])

        st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 2 – Account Info ─────────────────────────────
    with tab_acct:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        a_col1, a_col2 = st.columns(2)
        with a_col1:
            months_on_book = st.slider("Months on Book", 13, 56, 36)
            credit_limit   = st.number_input("Credit Limit ($)", 1438, 34516, 8000, step=500)
            card_category  = st.selectbox("Card Category", ["Blue", "Silver", "Gold", "Platinum"])

        with a_col2:
            rel_count    = st.slider("Total Relationship Count", 1, 6, 4,
                                     help="Number of products held")
            revolving_bal = st.number_input("Total Revolving Balance ($)", 0, 2517, 1200, step=50)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── TAB 3 – Activity Metrics ─────────────────────────
    with tab_activity:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        ac_col1, ac_col2 = st.columns(2)
        with ac_col1:
            months_inactive  = st.slider("Months Inactive (12 mo)", 0, 6, 2)
            contacts_count   = st.slider("Contacts Count (12 mo)", 0, 6, 2)
            trans_amt        = st.number_input("Total Transaction Amount ($)", 510, 18484, 4500, step=100)

        with ac_col2:
            trans_ct         = st.slider("Total Transaction Count", 10, 139, 65)
            amt_chng         = st.number_input("Amount Change Q4/Q1", 0.0, 3.4, 0.76, step=0.01,
                                               format="%.2f")
            ct_chng          = st.number_input("Count Change Q4/Q1", 0.0, 3.7, 0.71, step=0.01,
                                               format="%.2f")

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Predict Button ────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    predict_clicked = st.button("🔮  ANALYZE CUSTOMER", use_container_width=True)

# ╔══════════════════════════════════════════════════════╗
# ║                   RESULTS PANEL                      ║
# ╚══════════════════════════════════════════════════════╝
with right:
    st.markdown('<div class="section-label">⬡ Prediction Console</div>', unsafe_allow_html=True)

    if predict_clicked:
        # ── Derive computed fields ────────────────────────
        avg_open_to_buy    = max(0.0, credit_limit - revolving_bal)
        avg_util_ratio     = revolving_bal / credit_limit if credit_limit > 0 else 0.0
        client_num         = 700000000  # placeholder

        # ── Naive Bayes pre-computed probabilities ────────
        # These are outputs of a separate NB model embedded as features.
        # We use the class means from the loaded model as defaults.
        nb1 = model.theta_[1][15]  # approx class-1 mean for feature 15
        nb2 = model.theta_[1][16]  # approx class-1 mean for feature 16

        # ── One-hot encode categoricals ───────────────────
        gender_m              = 1 if gender == "Male" else 0
        edu_doctorate         = 1 if education == "Doctorate" else 0
        edu_graduate          = 1 if education == "Graduate" else 0
        edu_highschool        = 1 if education == "High School" else 0
        edu_postgrad          = 1 if education == "Post-Graduate" else 0
        edu_uneducated        = 1 if education == "Uneducated" else 0
        edu_unknown           = 1 if education == "Unknown" else 0
        mar_married           = 1 if marital == "Married" else 0
        mar_single            = 1 if marital == "Single" else 0
        mar_unknown           = 1 if marital == "Unknown" else 0
        inc_40_60             = 1 if income == "$40K - $60K" else 0
        inc_60_80             = 1 if income == "$60K - $80K" else 0
        inc_80_120            = 1 if income == "$80K - $120K" else 0
        inc_lt40              = 1 if income == "Less than $40K" else 0
        inc_unknown           = 1 if income == "Unknown" else 0
        card_gold             = 1 if card_category == "Gold" else 0
        card_platinum         = 1 if card_category == "Platinum" else 0
        card_silver           = 1 if card_category == "Silver" else 0

        feature_vector = np.array([[
            client_num, age, dependents, months_on_book,
            rel_count, months_inactive, contacts_count,
            credit_limit, revolving_bal, avg_open_to_buy,
            amt_chng, trans_amt, trans_ct, ct_chng, avg_util_ratio,
            nb1, nb2,
            gender_m,
            edu_doctorate, edu_graduate, edu_highschool,
            edu_postgrad, edu_uneducated, edu_unknown,
            mar_married, mar_single, mar_unknown,
            inc_40_60, inc_60_80, inc_80_120, inc_lt40, inc_unknown,
            card_gold, card_platinum, card_silver,
        ]])

        proba = model.predict_proba(feature_vector)[0]
        pred  = model.predict(feature_vector)[0]

        churn_prob  = proba[0]   # class 0 = Attrited
        retain_prob = proba[1]   # class 1 = Existing

        is_churn = (pred == 0)
        label    = "ATTRITION RISK" if is_churn else "RETAINED"
        conf     = churn_prob if is_churn else retain_prob
        badge_cls = "pred-churn" if is_churn else "pred-retain"
        fill_cls  = "conf-fill-churn" if is_churn else "conf-fill-retain"
        icon      = "⚠️" if is_churn else "✅"
        conf_pct  = round(conf * 100, 1)

        # ── Render result card ────────────────────────────
        st.markdown(f"""
<div class="glass-card" style="text-align:center; padding: 2rem;">
  <div style="font-family:'Orbitron',monospace; font-size:0.65rem;
              letter-spacing:0.3em; color:var(--muted); margin-bottom:0.8rem;">
    PREDICTION RESULT
  </div>
  <div style="font-size:3.5rem; margin-bottom:0.4rem;">{icon}</div>
  <div class="pred-badge {badge_cls}">{label}</div>

  <div style="margin-top:1.6rem; text-align:left;">
    <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:var(--muted); margin-bottom:4px;">
      <span>CONFIDENCE</span>
      <span style="color:var(--cyan); font-family:'Orbitron',monospace;">{conf_pct}%</span>
    </div>
    <div class="conf-track">
      <div class="{fill_cls}" style="width:{conf_pct}%"></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

        # ── Probability breakdown ─────────────────────────
        st.markdown("""
<div class="glass-card">
  <div class="section-label">Probability Breakdown</div>
""", unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("🔴 Attrition Prob.", f"{churn_prob*100:.1f}%")
        m2.metric("🟢 Retention Prob.", f"{retain_prob*100:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Key risk signals ──────────────────────────────
        st.markdown("""<div class="glass-card">
  <div class="section-label">⬡ Key Risk Signals</div>
""", unsafe_allow_html=True)

        signals = []
        if months_inactive >= 3:
            signals.append(("🔴", f"{months_inactive} inactive months", "High inactivity"))
        if trans_ct < 40:
            signals.append(("🔴", f"Only {trans_ct} transactions", "Low engagement"))
        if contacts_count >= 4:
            signals.append(("🟡", f"{contacts_count} contacts", "Elevated contact rate"))
        if avg_util_ratio < 0.1:
            signals.append(("🟡", f"Utilization {avg_util_ratio:.0%}", "Very low utilization"))
        if trans_amt > 10000:
            signals.append(("🟢", f"${trans_amt:,.0f} total spend", "High value customer"))
        if rel_count >= 5:
            signals.append(("🟢", f"{rel_count} products held", "Strong relationship"))

        if signals:
            for emoji, value, label_s in signals:
                st.markdown(f"""
<div style="display:flex; align-items:center; gap:0.7rem; margin-bottom:0.5rem;
            padding:0.5rem 0.8rem; background:rgba(255,255,255,0.03);
            border-radius:8px; border-left:3px solid rgba(0,245,255,0.3);">
  <span style="font-size:1rem;">{emoji}</span>
  <div>
    <div style="font-size:0.82rem; color:var(--text);">{value}</div>
    <div style="font-size:0.7rem; color:var(--muted);">{label_s}</div>
  </div>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:var(--muted); font-size:0.85rem;">No strong signals detected.</p>',
                        unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # ── Feature summary radar (HTML/JS) ───────────────
        # Normalise a few key metrics to 0-1 for radar
        r_trans   = min(trans_ct / 139, 1.0)
        r_spend   = min(trans_amt / 18484, 1.0)
        r_rel     = min(rel_count / 6, 1.0)
        r_inactive = 1 - min(months_inactive / 6, 1.0)
        r_util    = avg_util_ratio
        r_cred    = min(credit_limit / 34516, 1.0)

        dims   = ["Transactions", "Spend", "Relationships", "Activeness", "Utilization", "Credit"]
        vals   = [r_trans, r_spend, r_rel, r_inactive, r_util, r_cred]
        n      = len(dims)
        angles = [i * 2 * 3.14159 / n for i in range(n)]

        def polar_to_xy(r, a, cx=150, cy=150, scale=110):
            import math
            return cx + r * scale * math.cos(a - 3.14159/2), cy + r * scale * math.sin(a - 3.14159/2)

        # Build SVG radar
        import math
        grid_lines = ""
        for g in [0.25, 0.5, 0.75, 1.0]:
            pts = " ".join(f"{polar_to_xy(g, a)[0]},{polar_to_xy(g, a)[1]}" for a in angles)
            grid_lines += f'<polygon points="{pts}" fill="none" stroke="rgba(0,245,255,0.12)" stroke-width="1"/>'

        axis_lines = ""
        for a in angles:
            x2, y2 = polar_to_xy(1.0, a)
            axis_lines += f'<line x1="150" y1="150" x2="{x2}" y2="{y2}" stroke="rgba(0,245,255,0.15)" stroke-width="1"/>'

        data_pts = " ".join(f"{polar_to_xy(v, a)[0]},{polar_to_xy(v, a)[1]}" for v, a in zip(vals, angles))
        fill_color = "rgba(255,69,58,0.25)" if is_churn else "rgba(48,209,88,0.22)"
        stroke_color = "#ff453a" if is_churn else "#30d158"

        labels_svg = ""
        for i, (d, a) in enumerate(zip(dims, angles)):
            lx, ly = polar_to_xy(1.22, a)
            labels_svg += f'<text x="{lx}" y="{ly}" text-anchor="middle" dominant-baseline="middle" font-size="9.5" font-family="Exo 2, sans-serif" fill="rgba(160,190,255,0.75)">{d}</text>'

        dots_svg = "".join(
            f'<circle cx="{polar_to_xy(v, a)[0]}" cy="{polar_to_xy(v, a)[1]}" r="3.5" fill="{stroke_color}" opacity="0.9"/>'
            for v, a in zip(vals, angles)
        )

        radar_svg = f"""
<div class="glass-card" style="text-align:center;">
  <div class="section-label" style="text-align:left;">⬡ Customer Profile Radar</div>
  <svg viewBox="0 0 300 300" xmlns="http://www.w3.org/2000/svg" width="100%" style="max-width:300px; margin:auto; display:block;">
    {grid_lines}
    {axis_lines}
    <polygon points="{data_pts}" fill="{fill_color}" stroke="{stroke_color}" stroke-width="2" opacity="0.9"/>
    {dots_svg}
    {labels_svg}
  </svg>
</div>
"""
        st.markdown(radar_svg, unsafe_allow_html=True)

    else:
        # ── Idle state ────────────────────────────────────
        st.markdown("""
<div class="glass-card" style="text-align:center; padding:3rem 2rem;">
  <div style="font-size:3rem; margin-bottom:1rem;">🔮</div>
  <div style="font-family:'Orbitron',monospace; font-size:0.9rem; color:var(--cyan);
              letter-spacing:0.15em;">AWAITING ANALYSIS</div>
  <div style="margin-top:0.8rem; font-size:0.85rem; color:var(--muted); line-height:1.7;">
    Fill in the customer profile on the left<br>and press <strong style="color:var(--cyan);">ANALYZE CUSTOMER</strong>
    <br>to run the Gaussian NB classifier.
  </div>
</div>

<div class="glass-card">
  <div class="section-label">⬡ Model Info</div>
  <div style="font-size:0.83rem; color:var(--muted); line-height:1.9;">
    <div>🧠 &nbsp;<span style="color:var(--text);">Algorithm</span> — Gaussian Naïve Bayes</div>
    <div>📐 &nbsp;<span style="color:var(--text);">Features</span> — 35 input dimensions</div>
    <div>🎯 &nbsp;<span style="color:var(--text);">Target</span> — Binary (Churn / Retain)</div>
    <div>📊 &nbsp;<span style="color:var(--text);">Prior P(Churn)</span> — 16.05 %</div>
    <div>📊 &nbsp;<span style="color:var(--text);">Prior P(Retain)</span> — 83.95 %</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-top:2rem; padding:1.2rem;
            font-size:0.72rem; letter-spacing:0.18em;
            color:rgba(122,143,196,0.5); font-family:'Exo 2',sans-serif;">
  CHURNSIGHT AI &nbsp;·&nbsp; POWERED BY GAUSSIAN NAIVE BAYES &nbsp;·&nbsp; 35-DIMENSIONAL FEATURE SPACE
</div>
""", unsafe_allow_html=True)
