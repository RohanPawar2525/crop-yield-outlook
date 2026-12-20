import joblib, numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt

st.set_page_config(page_title="Crop Yield Outlook", page_icon="🌾", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(180deg, #f3f9f4 0%, #ffffff 60%); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 1150px; }
.hero { background: linear-gradient(120deg, #1b5e20 0%, #2e7d32 45%, #66bb6a 100%); border-radius: 20px;
        padding: 30px 36px; margin-bottom: 22px; box-shadow: 0 10px 28px rgba(27,94,32,0.28); color: #fff; }
.hero h1 { color: #fff; margin: 0; font-size: 2.2rem; font-weight: 700; }
.hero p  { color: #e8f5e9; margin: 8px 0 0 0; font-size: 1.02rem; }
.badges { margin-top: 14px; }
.badge { display: inline-block; background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
         color: #fff; padding: 4px 14px; border-radius: 999px; font-size: 0.82rem; margin-right: 8px; }
.cards { display: flex; gap: 18px; flex-wrap: wrap; margin-bottom: 22px; }
.card { flex: 1 1 250px; background: #fff; border-radius: 18px; padding: 20px 24px; border-left: 6px solid #43a047;
        box-shadow: 0 6px 20px rgba(0,0,0,0.07); transition: transform .2s ease, box-shadow .2s ease; }
.card:hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(0,0,0,0.12); }
.card.main { flex: 2 1 380px; background: linear-gradient(135deg, #ffffff 0%, #f1f8f2 100%); }
.card.c2 { border-left-color: #ffa726; }
.card.c3 { border-left-color: #29b6f6; }
.card .label { color: #6b7a70; font-size: 0.80rem; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }
.card .value { color: #1b3a22; font-size: 1.9rem; font-weight: 700; margin-top: 4px; line-height: 1.2; }
.card.main .value { font-size: 2.2rem; }
.card .unit { color: #6b7a70; font-size: 0.9rem; font-weight: 500; }
.card .sub { font-size: 0.88rem; margin-top: 6px; font-weight: 600; }
.up { color: #2e7d32; } .down { color: #c62828; }
.section-title { color: #1b3a22; font-weight: 600; font-size: 1.15rem; margin: 6px 0 8px 2px; }
.note { background: #fff8e1; border-left: 5px solid #ffb300; border-radius: 12px; padding: 12px 16px;
        color: #5d4a00; font-size: 0.88rem; margin: 10px 0 0 0; }
.stApp img { border-radius: 18px; box-shadow: 0 6px 20px rgba(0,0,0,0.08); background: #fff; }
[data-testid="stSidebar"] { background: #e8f3ea; border-right: 1px solid #cfe5d3; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #1b3a22; }
.foot { text-align: center; color: #7a8a7f; font-size: 0.82rem; margin: 26px 0 8px 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ load model + data
@st.cache_resource
def load():
    return joblib.load("model_bundle (1).joblib")

B = load()
final, clim, DISTS, CROPS = B["final"], B["clim"], B["DISTS"], B["CROPS"]
FIRST_YEAR, LABELS, RANGES = B["FIRST_YEAR"], B["LABELS"], B["ranges"]
hist_all = pd.read_csv("model_data.csv")
try:
    wh = pd.read_csv("weather_history.csv")
except Exception:
    wh = None

if wh is None or any("resid" not in final[c] for c in CROPS):
    st.error("Model files are outdated. Upload the new model_bundle.joblib and weather_history.csv to GitHub.")
    st.stop()

# ------------------------------------------------------------------ prediction engine
def scenario_mus(district, crop, year, W):
    """Model prediction (log yield) for each weather scenario (row of W)."""
    f = final[crop]
    cols = f["cols"]
    X = np.zeros((len(W), len(cols)))
    for j, c in enumerate(cols):
        if c in DISTS:
            X[:, j] = float(c == district)
        elif c == "trend":
            X[:, j] = year - FIRST_YEAR
        else:
            X[:, j] = W[c].values
    return np.ravel(f["model"].predict(X))

def summarize(mus, resid):
    """Combine weather scenarios with model errors -> 90% interval and median."""
    sims = np.exp(mus[:, None] + resid[None, :]).ravel()
    p05, p50, p95 = np.percentile(sims, [5, 50, 95])
    return dict(low90=p05, pred=p50, high90=p95)

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero">
  <h1>🌾 Crop Yield Outlook</h1>
  <p>Weather-aware yield forecasts for Maharashtra districts, shown as a 90% confidence interval with what-if monsoon scenarios.</p>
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

mode = st.sidebar.radio("Weather assumption",
                        ["All past seasons (recommended)", "Average season (2013-22)", "Custom scenario"])
override = {}
if mode == "Custom scenario":
    st.sidebar.markdown("**Monsoon scenario**")
    for k, lab in LABELS.items():
        lo, hi = RANGES[k]
        default = float(min(max(round(float(clim.loc[district, k]), 1), lo), hi))
        override[k] = st.sidebar.slider(lab, float(lo), float(hi), default, key=f"{k}_{district}_{crop}")

show_sim = st.sidebar.checkbox("Show one simulated possible future", value=True)
if "seed" not in st.session_state:
    st.session_state.seed = 7
if show_sim and st.sidebar.button("🎲 Simulate again"):
    st.session_state.seed = int(np.random.randint(1_000_000_000))

if final[crop]["name"].startswith("Baseline"):
    st.sidebar.warning("For this crop weather did not improve forecasts, so weather choices have little effect.")

# ------------------------------------------------------------------ weather scenarios
f = final[crop]
resid = np.asarray(f["resid"], float)
if mode == "All past seasons (recommended)":
    W = wh[wh.district == district].reset_index(drop=True)
else:
    x = clim.loc[district].copy()
    for k, v in override.items():
        x[k] = v
    W = pd.DataFrame([x])

r = summarize(scenario_mus(district, crop, year, W), resid)
h = hist_all[(hist_all.district == district) & (hist_all.crop == crop)].sort_values("year")
avg = float(h.yield_kgha.mean())
delta = (r["pred"] / avg - 1) * 100
cls, arrow = ("up", "▲") if delta >= 0 else ("down", "▼")

if mode == "All past seasons (recommended)":
    basis = f"Includes weather variability across {len(W)} past seasons and model error"
elif mode == "Average season (2013-22)":
    basis = "Assumes an average 2013-22 season; includes model error only"
else:
    basis = "Your custom monsoon scenario; includes model error only"

st.markdown(f"""
<div class="cards">
  <div class="card main">
    <div class="label">Expected yield in {year} · 90% confidence interval</div>
    <div class="value">{r['low90']:,.0f} - {r['high90']:,.0f} <span class="unit">kg/ha</span></div>
    <div class="sub" style="color:#6b7a70;">{basis} · {crop}, {district}</div>
  </div>
  <div class="card c2">
    <div class="label">Best estimate (median)</div>
    <div class="value">{r['pred']:,.0f} <span class="unit">kg/ha</span></div>
    <div class="sub {cls}">{arrow} {abs(delta):.1f}% vs historical average</div>
  </div>
  <div class="card c3">
    <div class="label">1998-2022 average</div>
    <div class="value">{avg:,.0f} <span class="unit">kg/ha</span></div>
    <div class="sub" style="color:#6b7a70;">Observed district yield</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ chart
st.markdown('<div class="section-title">📈 Yield history and forecast with 90% confidence band</div>', unsafe_allow_html=True)
fy = list(range(2023, 2031))
rows, path = [], []
rng = np.random.default_rng(st.session_state.seed)
for y in fy:
    mus_y = scenario_mus(district, crop, y, W)
    rows.append(summarize(mus_y, resid))
    path.append(float(np.exp(mus_y[rng.integers(len(mus_y))] + resid[rng.integers(len(resid))])))
fcast = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(10, 4.2))
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.plot(h.year, h.yield_kgha, "o-", color="#2e7d32", lw=2.2, ms=5, label="Actual")
ax.fill_between(fy, fcast.low90, fcast.high90, color="#ffa726", alpha=0.25, label="90% confidence interval")
ax.plot(fy, fcast.pred, "o--", color="#ef6c00", lw=2.2, ms=5, label="Best estimate (median)")
if show_sim:
    ax.plot(fy, path, "s-", color="#5c6bc0", lw=1.6, ms=5, alpha=0.9, label="One simulated possible future")
ax.axvline(year, color="#9e9e9e", ls=":", lw=1.5)
ax.grid(True, color="#e6ece8", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_ylabel("Yield (kg/ha)")
ax.set_title(f"{crop} - {district}", fontsize=13, fontweight="bold", color="#1b3a22")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
st.pyplot(fig)

st.markdown("""
<div class="note">
The best-estimate line rises smoothly because future monsoons cannot be known in advance, so it shows the expected yield.
Year-to-year ups and downs appear in the confidence band and in the simulated possible future (press "Simulate again" for another one).
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="foot">Decision-support estimates based on historical weather and yield data, not a guarantee.</div>',
            unsafe_allow_html=True)
