import joblib, numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt

st.set_page_config(page_title="Crop Yield Outlook", page_icon="🌾", layout="wide")

# ------------------------------------------------------------------ CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(180deg, #f3f9f4 0%, #ffffff 60%); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 1150px; }

/* ---------- hero banner ---------- */
.hero {
    background: linear-gradient(120deg, #1b5e20 0%, #2e7d32 45%, #66bb6a 100%);
    border-radius: 20px; padding: 30px 36px; margin-bottom: 22px;
    box-shadow: 0 10px 28px rgba(27, 94, 32, 0.28); color: #ffffff;
}
.hero h1 { color: #ffffff; margin: 0; font-size: 2.2rem; font-weight: 700; letter-spacing: 0.3px; }
.hero p  { color: #e8f5e9; margin: 8px 0 0 0; font-size: 1.02rem; }
.badges { margin-top: 14px; }
.badge {
    display: inline-block; background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
    color: #ffffff; padding: 4px 14px; border-radius: 999px; font-size: 0.82rem; margin-right: 8px;
}

/* ---------- result cards ---------- */
.cards { display: flex; gap: 18px; flex-wrap: wrap; margin-bottom: 22px; }
.card {
    flex: 1 1 250px; background: #ffffff; border-radius: 18px; padding: 20px 24px;
    border-left: 6px solid #43a047; box-shadow: 0 6px 20px rgba(0,0,0,0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.card:hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(0,0,0,0.12); }
.card.c2 { border-left-color: #ffa726; }
.card.c3 { border-left-color: #29b6f6; }
.card .label { color: #6b7a70; font-size: 0.80rem; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }
.card .value { color: #1b3a22; font-size: 1.9rem; font-weight: 700; margin-top: 4px; line-height: 1.2; }
.card .unit  { color: #6b7a70; font-size: 0.9rem; font-weight: 500; }
.card .sub   { font-size: 0.88rem; margin-top: 6px; font-weight: 600; }
.up   { color: #2e7d32; }
.down { color: #c62828; }

/* ---------- section title ---------- */
.section-title { color: #1b3a22; font-weight: 600; font-size: 1.15rem; margin: 6px 0 8px 2px; }

/* ---------- chart image ---------- */
.stApp img { border-radius: 18px; box-shadow: 0 6px 20px rgba(0,0,0,0.08); background: #ffffff; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #e8f3ea; border-right: 1px solid #cfe5d3; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #1b3a22; }

/* ---------- footer ---------- */
.foot { text-align: center; color: #7a8a7f; font-size: 0.82rem; margin: 26px 0 8px 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ model
@st.cache_resource
def load():
    return joblib.load("model_bundle.joblib")

B = load()
final, clim, DISTS, CROPS = B["final"], B["clim"], B["DISTS"], B["CROPS"]
FIRST_YEAR, LABELS, RANGES = B["FIRST_YEAR"], B["LABELS"], B["ranges"]
hist_all = pd.read_csv("model_data.csv")

def predict_yield(district, crop, year, **override):
    f = final[crop]
    x = clim.loc[district].copy()
    for k, v in override.items():
        x[k] = v
    row = {d: float(d == district) for d in DISTS}
    row["trend"] = year - FIRST_YEAR
    row.update({k: x[k] for k in f["feats"]})
    X = np.array([[row[c] for c in f["cols"]]], float)
    mu = float(np.ravel(f["model"].predict(X))[0])
    q = f["q"]
    return dict(pred=np.exp(mu), low80=np.exp(mu + q[0]), high80=np.exp(mu + q[1]),
                low95=np.exp(mu + q[2]), high95=np.exp(mu + q[3]))

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero">
  <h1>🌾 Crop Yield Outlook</h1>
  <p>Weather-based yield forecasts for Maharashtra districts, with uncertainty ranges and what-if monsoon scenarios.</p>
  <div class="badges">
    <span class="badge">📍 Kolhapur · Sangli · Satara</span>
    <span class="badge">🛰️ NASA POWER weather</span>
    <span class="badge">📅 Data 1998-2022</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar
st.sidebar.header("🔧 Inputs")
crop = st.sidebar.selectbox("Crop", CROPS)
avail = sorted(hist_all[hist_all.crop == crop].district.unique())
district = st.sidebar.selectbox("District", avail)
year = st.sidebar.slider("Forecast year", 2023, 2030, 2026)
use_avg = st.sidebar.checkbox("Use average season (2013-22)", value=True)
override = {}
if not use_avg:
    st.sidebar.markdown("**Monsoon scenario**")
    for k, lab in LABELS.items():
        lo, hi = RANGES[k]
        default = float(min(max(round(float(clim.loc[district, k]), 1), lo), hi))
        override[k] = st.sidebar.slider(lab, float(lo), float(hi), default, key=f"{k}_{district}_{crop}")

if final[crop]["name"].startswith("Baseline"):
    st.sidebar.warning("For this crop weather did not improve forecasts, so weather sliders have no effect.")

# ------------------------------------------------------------------ predictions
r = predict_yield(district, crop, year, **override)
h = hist_all[(hist_all.district == district) & (hist_all.crop == crop)].sort_values("year")
avg = float(h.yield_kgha.mean())
delta = (r["pred"] / avg - 1) * 100
cls, arrow = ("up", "▲") if delta >= 0 else ("down", "▼")

st.markdown(f"""
<div class="cards">
  <div class="card">
    <div class="label">Predicted yield · {year}</div>
    <div class="value">{r['pred']:,.0f} <span class="unit">kg/ha</span></div>
    <div class="sub {cls}">{arrow} {abs(delta):.1f}% vs historical average</div>
  </div>
  <div class="card c2">
    <div class="label">80% likely range</div>
    <div class="value">{r['low80']:,.0f} - {r['high80']:,.0f}</div>
    <div class="sub" style="color:#6b7a70;">{crop} · {district}</div>
  </div>
  <div class="card c3">
    <div class="label">1998-2022 average</div>
    <div class="value">{avg:,.0f} <span class="unit">kg/ha</span></div>
    <div class="sub" style="color:#6b7a70;">Observed district yield</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ chart
st.markdown('<div class="section-title">📈 Yield history and forecast</div>', unsafe_allow_html=True)
fy = list(range(2023, 2031))
fcast = pd.DataFrame([predict_yield(district, crop, y, **override) for y in fy])

fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.plot(h.year, h.yield_kgha, "o-", color="#2e7d32", lw=2.2, ms=5, label="Actual")
ax.plot(fy, fcast.pred, "o--", color="#ef6c00", lw=2.2, ms=5, label="Forecast")
ax.fill_between(fy, fcast.low80, fcast.high80, color="#ffa726", alpha=0.25, label="80% interval")
ax.axvline(year, color="#9e9e9e", ls=":", lw=1.5)
ax.grid(True, color="#e6ece8", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_ylabel("Yield (kg/ha)"); ax.set_title(f"{crop} - {district}", fontsize=13, fontweight="bold", color="#1b3a22")
ax.legend(frameon=False)
fig.tight_layout()
st.pyplot(fig)

st.markdown('<div class="foot">Decision-support estimates based on historical weather and yield data, not a guarantee.</div>',
            unsafe_allow_html=True)
