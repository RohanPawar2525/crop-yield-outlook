import joblib, numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt

st.set_page_config(page_title="Crop Yield Outlook", page_icon="🌾", layout="wide")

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

st.title("🌾 Crop Yield Outlook")
st.caption("Kolhapur, Sangli, Satara | NASA POWER weather + district crop reports (1998-2022)")

st.sidebar.header("Inputs")
crop = st.sidebar.selectbox("Crop", CROPS)
avail = sorted(hist_all[hist_all.crop == crop].district.unique())
district = st.sidebar.selectbox("District", avail)
year = st.sidebar.slider("Forecast year", 2023, 2030, 2026)
use_avg = st.sidebar.checkbox("Use average season (2013-22)", value=True)
override = {}
if not use_avg:
    for k, lab in LABELS.items():
        lo, hi = RANGES[k]
        default = float(min(max(round(float(clim.loc[district, k]), 1), lo), hi))
        override[k] = st.sidebar.slider(lab, float(lo), float(hi), default, key=f"{k}_{district}_{crop}")

if final[crop]["name"].startswith("Baseline"):
    st.sidebar.warning("For this crop weather did not improve forecasts, so weather sliders have no effect.")

r = predict_yield(district, crop, year, **override)
h = hist_all[(hist_all.district == district) & (hist_all.crop == crop)].sort_values("year")

c1, c2, c3 = st.columns(3)
c1.metric(f"Predicted yield {year}", f"{r['pred']:,.0f} kg/ha")
c2.metric("80% range", f"{r['low80']:,.0f} - {r['high80']:,.0f}")
c3.metric("1998-2022 average", f"{h.yield_kgha.mean():,.0f} kg/ha")

fy = list(range(2023, 2031))
fcast = pd.DataFrame([predict_yield(district, crop, y, **override) for y in fy])
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(h.year, h.yield_kgha, "o-", color="#333", label="Actual")
ax.plot(fy, fcast.pred, "o--", color="#d9534f", label="Forecast")
ax.fill_between(fy, fcast.low80, fcast.high80, color="#d9534f", alpha=.25, label="80% interval")
ax.axvline(year, color="gray", ls=":")
ax.set_ylabel("Yield (kg/ha)"); ax.set_title(f"{crop} - {district}"); ax.legend()
st.pyplot(fig)
