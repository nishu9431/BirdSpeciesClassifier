import os, io, json, math, sqlite3, datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Bengaluru Bird Biodiversity Monitor", page_icon="🐦", layout="wide", initial_sidebar_state="expanded")

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "bird_observations.db")
MODEL_PATH = os.path.join(BASE, "bird_model_direct.keras")
CLASSES_PATH = os.path.join(BASE, "bird_classes.json")
IMAGE_SIZE, LOW_CONFIDENCE, SITE_RADIUS_KM = 160, 0.60, 2.0
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
SITES = [
    ("Hebbal Lake", 13.0450, 77.5900, "Wetland"), ("Sankey Tank", 13.0100, 77.5710, "Wetland"),
    ("Ulsoor Lake", 12.9830, 77.6200, "Wetland"), ("Bellandur Lake", 12.9370, 77.6710, "Wetland"),
    ("Varthur Lake", 12.9380, 77.7400, "Wetland"), ("Jakkur Lake", 13.0780, 77.6080, "Wetland"),
    ("Lalbagh", 12.9507, 77.5848, "Park/Garden"), ("Cubbon Park", 12.9763, 77.5929, "Park/Garden"),
    ("GKVK Campus", 13.0750, 77.5800, "Open/Agricultural"), ("Hesaraghatta", 13.1400, 77.4900, "Open/Agricultural"),
    ("Turahalli Forest", 12.8999, 77.5100, "Scrub/Forest"), ("Bannerghatta NP", 12.8000, 77.5770, "Scrub/Forest"),
]

# ------------------------------------------------------------ STYLE
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Source+Sans+3:wght@400;600&display=swap');
:root{--canopy:#10281f;--moss:#1d4a38;--mist:#f2f6f3;--ink:#17231d;--muted:#5d6f65;--bill:#f28c28;--lake:#1b9aaa;--line:#d9e3dc;}
html,body,[class*="css"],.stApp{font-family:'Source Sans 3',sans-serif;color:var(--ink);}
.stApp{background:var(--mist);}
#MainMenu,footer,.stDeployButton,[data-testid="stToolbar"]{display:none!important;}
header[data-testid="stHeader"]{background:transparent!important;}
.block-container{padding-top:2.2rem!important;max-width:1100px;}
.hero{margin:0 -4rem 1.8rem;padding:2.8rem 4rem 2.2rem;color:#fff;
 background:radial-gradient(900px 300px at 85% 0%,rgba(27,154,170,.35),transparent 60%),linear-gradient(135deg,var(--canopy),var(--moss));}
.hero h1{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2.5rem;line-height:1.1;margin:0 0 .6rem;color:#fff;}
.hero p{max-width:640px;color:#cfe3d8;font-size:1.05rem;margin:0 0 1.3rem;}
.stats{display:flex;gap:2.4rem;flex-wrap:wrap;}
.stats div{font-size:.95rem;color:#a9c7b8;} .stats b{display:block;font-family:'Bricolage Grotesque';font-size:1.7rem;color:#fff;}
h2,h3{font-family:'Bricolage Grotesque',sans-serif!important;color:var(--ink);}
.stTabs [data-baseweb="tab-list"]{gap:.4rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:46px;padding:0 1rem;font-weight:600;color:var(--muted);}
.stTabs [aria-selected="true"]{color:var(--canopy)!important;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--bill)!important;height:3px;}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:2px dashed #b7c9be;border-radius:14px;padding:2rem;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--lake);}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-radius:14px;border-color:var(--line)!important;}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:12px;padding:.8rem 1rem;}
.stButton>button,.stDownloadButton>button{border-radius:10px;padding:.55rem 1.2rem;font-weight:600;}
.stButton>button[kind="primary"]{background:var(--canopy);border:0;color:#fff;}
.stButton>button[kind="primary"]:hover{background:var(--moss);}
.species{font-family:'Bricolage Grotesque';font-size:2rem;font-weight:800;margin:.1rem 0 0;}
.conf{color:var(--muted);margin-bottom:.8rem;}
.bar{margin:.55rem 0;} .bar span{display:flex;justify-content:space-between;font-size:.95rem;margin-bottom:.2rem;}
.bar i{display:block;height:8px;border-radius:99px;background:var(--line);overflow:hidden;}
.bar i u{display:block;height:100%;background:var(--lake);border-radius:99px;}
.bar.top i u{background:var(--bill);}
.note{font-size:.9rem;color:var(--muted);}
.stApp{color-scheme:light;}
.stApp p,.stApp label,.stApp li,.stApp span,.stApp h1,.stApp h2,.stApp h3,.stApp [data-testid="stMetricValue"]{color:var(--ink);}
.stApp .hero h1{color:#fff;} .stApp .hero p{color:#cfe3d8;}
.stApp .species{color:var(--ink);} .stApp .conf,.stApp .note,.stApp [data-testid="stCaptionContainer"] *{color:var(--muted);}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],input{background:#fff!important;color:var(--ink)!important;}
[data-testid="stToolbar"]{display:none!important;}
.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:.8rem;margin-bottom:1.4rem;}
.flow div{background:#fff;border:1px solid var(--line);border-radius:12px;padding:.7rem .9rem;font-size:.88rem;color:var(--muted);}
.flow b{display:block;color:var(--ink);font-size:1rem;margin-bottom:.1rem;}
.foot{margin-top:2.5rem;padding:1.2rem 0;border-top:1px solid var(--line);text-align:center;font-size:.88rem;color:var(--muted);}
@media(max-width:800px){.flow{grid-template-columns:1fr 1fr;}.hero{margin:0 -1rem 1.4rem;padding:2rem 1rem;}.hero h1{font-size:1.8rem;}}
.stApp [data-testid="stSidebar"]{background:var(--canopy);border-right:0;}
.stApp [data-testid="stSidebar"] *{color:#dbe9e1;}
.brand{font-family:'Bricolage Grotesque';font-size:1.7rem;font-weight:800;line-height:1.05;margin:.6rem 0 .3rem;}
.stApp .brand{color:#fff;}
.brand-sub{font-size:.9rem;color:#8fb2a1;margin-bottom:1.5rem;}
.stApp [data-testid="stSidebar"] [role="radiogroup"]{gap:.2rem;}
.stApp [data-testid="stSidebar"] [role="radiogroup"] label{padding:.6rem .8rem;border-radius:10px;width:100%;cursor:pointer;}
.stApp [role="radiogroup"] label>div:first-child:not(:only-child),.stApp [role="radiogroup"] label>div>div:first-child:not([data-testid]){display:none!important;}
.stApp [data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(255,255,255,.08);}
.stApp [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:var(--bill);}
.stApp [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) *{color:#1b1204;font-weight:700;}
.glance{margin-top:1.8rem;padding-top:1rem;border-top:1px solid rgba(255,255,255,.14);}
.glance div{display:flex;justify-content:space-between;padding:.28rem 0;font-size:.93rem;color:#a9c7b8;}
.stApp .glance b{color:#fff;}
.ph h1{font-family:'Bricolage Grotesque';font-size:2.2rem;font-weight:800;margin:0 0 .25rem;}
.ph p{margin:0 0 1.5rem;font-size:1.05rem;}
.stApp .ph p{color:var(--muted);}
.stApp [data-testid="stMain"] [role="radiogroup"],.stApp section.main [role="radiogroup"]{gap:.4rem;flex-wrap:wrap;margin-bottom:.4rem;}
.stApp [data-testid="stMain"] [role="radiogroup"] label,.stApp section.main [role="radiogroup"] label{background:#fff;border:1px solid var(--line);border-radius:99px;padding:.35rem 1rem;cursor:pointer;}
.stApp [data-testid="stMain"] [role="radiogroup"] label:has(input:checked),.stApp section.main [role="radiogroup"] label:has(input:checked){background:var(--canopy);border-color:var(--canopy);}
.stApp [data-testid="stMain"] [role="radiogroup"] label:has(input:checked) *,.stApp section.main [role="radiogroup"] label:has(input:checked) *{color:#fff;font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------ HELPERS
def season_of(m):
    return "Winter" if m in (12, 1, 2) else "Summer" if m in (3, 4, 5) else "Monsoon" if m in (6, 7, 8, 9) else "Post-monsoon"

def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))

def assign_site(lat, lon):
    n = min(SITES, key=lambda s: haversine(lat, lon, s[1], s[2]))
    return (n[0], n[3]) if haversine(lat, lon, n[1], n[2]) <= SITE_RADIUS_KM else ("Other (urban/residential)", "Urban")

@st.cache_data(show_spinner=False)
def load_classes():
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource(show_spinner="Loading MobileNetV2 model...")
def load_model():
    import tensorflow as tf
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError("bird_model_direct.keras was not found. Place it next to app.py.")
    if not os.path.isfile(CLASSES_PATH):
        raise FileNotFoundError("bird_classes.json was not found. Place it next to app.py.")
    return tf.keras.models.load_model(MODEL_PATH, compile=False), load_classes()

@st.cache_data(show_spinner=False)
def predict_bytes(data: bytes):
    """Cached by image content, so changing the date or site does not re-run the model."""
    import tensorflow as tf
    model, classes = load_model()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(np.asarray(img, dtype=np.float32))
    probs = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    return [(classes[int(i)], float(probs[int(i)])) for i in np.argsort(probs)[::-1]]

def read_sql(query, params=()):
    if not os.path.isfile(DB_PATH):
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as c:
        return pd.read_sql_query(query, c, params=params)

def save_observation(species, d, lat, lon, site, habitat, conf):
    with sqlite3.connect(DB_PATH) as c:
        c.execute(
            """INSERT INTO observations (source,gbif_id,species,observed_date,year,month,season,
               lat,lon,site,habitat,confidence,dataset) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("dashboard_upload", None, species, d.isoformat(), d.year, d.month, season_of(d.month),
             float(lat), float(lon), site, habitat, float(conf), "dashboard"))

# ------------------------------------------------------------ SIDEBAR NAV
try:
    n_classes = len(load_classes())
except Exception:
    n_classes = 5
tot = read_sql("SELECT COUNT(*) AS n, COUNT(DISTINCT species) AS s, "
               "SUM(source='dashboard_upload') AS mine FROM observations")
n_rec, n_sp, n_mine = (int(tot.iloc[0].fillna(0)[k]) for k in ("n", "s", "mine")) if not tot.empty else (0, 0, 0)

PAGES = ["Identify a bird", "Species trends", "My logbook", "About"]
for _k in ("nav_side", "nav_top"):
    st.session_state.setdefault(_k, PAGES[0])

def go(key):
    st.session_state.nav_side = st.session_state.nav_top = st.session_state[key]

with st.sidebar:
    st.markdown('<div class="brand">Bengaluru<br>Bird Watch</div>'
                '<div class="brand-sub">Identify, log and track the city’s birds</div>', unsafe_allow_html=True)
    page = st.radio("Menu", PAGES, key="nav_side", on_change=go, args=("nav_side",),
                    label_visibility="collapsed")
    st.markdown(f'<div class="glance"><div>Records in database<b>{n_rec:,}</b></div>'
                f'<div>Species recorded<b>{n_sp}</b></div><div>Your sightings<b>{n_mine}</b></div></div>',
                unsafe_allow_html=True)
    st.caption("Model: MobileNetV2, 83.6% test accuracy")

st.radio("Go to", PAGES, key="nav_top", horizontal=True, on_change=go, args=("nav_top",),
         label_visibility="collapsed")

def header(title, sub):
    st.markdown(f'<div class="ph"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)

# ------------------------------------------------------------ TAB 1
if page == "Identify a bird":
    header("Identify a bird", "Upload a photo from your walk and see what the model thinks it is.")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Upload a bird photo")
        up = st.file_uploader("Bird image", type=["jpg", "jpeg", "png"], key="bird_image_upload",
                              label_visibility="collapsed")
        st.markdown('<p class="note">JPG or PNG. Best with one bird, in focus. The whole photo is classified, '
                    'with no cropping.</p>', unsafe_allow_html=True)

    if up is None:
        with right:
            st.subheader("Result")
            with st.container(border=True):
                st.markdown("**No photo yet**")
                st.markdown('<p class="note">Pick a photo on the left. The top three guesses show up here.</p>',
                            unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("**Before you upload**")
                st.markdown("- One bird per photo works best\n- Daylight helps, harsh shadows don't\n"
                            "- Crop in if the bird is tiny in the frame")
                if os.path.isfile(CLASSES_PATH):
                    st.caption("Species it can name: " + ", ".join(load_classes()) +
                               ". Any other bird gets pushed into one of these.")
    else:
        try:
            data = up.getvalue()
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            left.image(image, use_container_width=True)
            with st.spinner("Identifying..."):
                preds = predict_bytes(data)
        except Exception as e:
            st.error(f"Could not process this image: {e}")
            st.info("Check that bird_model_direct.keras and bird_classes.json are next to app.py "
                    "and that TensorFlow is installed.")
            st.stop()

        top, conf = preds[0]
        with right:
            st.subheader("Result")
            with st.container(border=True):
                st.markdown(f'<p class="species">{top}</p><p class="conf">{conf*100:.1f}% confidence</p>',
                            unsafe_allow_html=True)
                for i, (name, p) in enumerate(preds[:3]):
                    st.markdown(f'<div class="bar {"top" if i == 0 else ""}"><span><b>{name}</b>'
                                f'<span>{p*100:.1f}%</span></span><i><u style="width:{p*100:.0f}%"></u></i></div>',
                                unsafe_allow_html=True)
                if conf < LOW_CONFIDENCE:
                    st.warning(f"Not very sure about this one (under 60%). The model only knows {n_classes} species, "
                               "so double-check before saving.")

        st.subheader("Add it to your logbook")
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            classes = load_classes()
            species = c1.selectbox("Species to record", classes, index=classes.index(top),
                                   help="Defaults to the prediction. Change it if the model got it wrong.")
            obs_date = c2.date_input("Date observed", value=datetime.date.today(), max_value=datetime.date.today())
            sel = c3.selectbox("Location", [s[0] for s in SITES] + ["Other location (enter coordinates)"])

            if sel.startswith("Other"):
                a, b = st.columns(2)
                lat = a.number_input("Latitude", value=12.97000, format="%.5f")
                lon = b.number_input("Longitude", value=77.59000, format="%.5f")
                site, habitat = assign_site(lat, lon)
            else:
                site, lat, lon, habitat = next(s for s in SITES if s[0] == sel)

            st.caption(f"Season: **{season_of(obs_date.month)}**  |  Habitat: **{habitat}**  |  Site: **{site}**")

            verified = True
            if conf < LOW_CONFIDENCE and species == top:
                verified = st.checkbox("I have checked this identification myself")

            key = (up.name, len(data), species, obs_date.isoformat(), site)
            saved = st.session_state.setdefault("saved_keys", set())
            already = key in saved
            if st.button("Add to logbook", type="primary", disabled=(not verified) or already):
                try:
                    save_observation(species, obs_date, lat, lon, site, habitat, conf)
                    saved.add(key)
                    st.success("Added to your logbook.")
                except Exception as e:
                    st.error(f"Could not save observation: {e}")
            if already:
                st.caption("Already in your logbook.")

# ------------------------------------------------------------ TAB 2
if page == "Species trends":
    header("Species trends", "How often each species turns up in the records, by season, year and habitat.")
    try:
        rates = read_sql("SELECT * FROM species_rates")
        obs = read_sql("SELECT species, season, habitat, lat, lon, year FROM observations")
        if rates.empty:
            st.info("The species_rates table has no data in the database.")
        else:
            all_sp = sorted(rates["species"].dropna().unique().tolist())
            chosen = st.multiselect("Species", all_sp, default=all_sp)
            if not chosen:
                st.info("Select at least one species to view insights.")
            else:
                sr = rates[rates["species"].isin(chosen)]
                so = obs[obs["species"].isin(chosen)] if not obs.empty else obs
                st.caption("Rate means sightings of the species per 1,000 bird records. It shows how often "
                           "people record a bird, not how many birds there are.")
                k1, k2, k3 = st.columns(3)
                k1.metric("Species selected", len(chosen))
                k2.metric("Records", f"{len(so):,}")
                k3.metric("Habitat types", so["habitat"].nunique() if "habitat" in so.columns else 0)
                if "rate_per_1000" in sr.columns:
                    c1, c2 = st.columns(2, gap="large")
                    with c1.container(border=True):
                        st.markdown("**Seasonal pattern**")
                        sp = sr.groupby(["species", "season"], as_index=False)["rate_per_1000"].mean() \
                               .pivot(index="season", columns="species", values="rate_per_1000")
                        st.bar_chart(sp.reindex([s for s in SEASON_ORDER if s in sp.index]))
                    with c2.container(border=True):
                        st.markdown("**Yearly trend**")
                        st.line_chart(sr.groupby(["species", "year"], as_index=False)["rate_per_1000"].mean()
                                        .pivot(index="year", columns="species", values="rate_per_1000"))
                if not so.empty and {"species", "habitat"}.issubset(so.columns):
                    with st.container(border=True):
                        st.markdown("**Habitat share of records (%)**")
                        hc = so.groupby(["species", "habitat"]).size().unstack(fill_value=0)
                        st.bar_chart(hc.div(hc.sum(axis=1), axis=0) * 100)
                    if {"lat", "lon"}.issubset(so.columns):
                        with st.container(border=True):
                            st.markdown("**Where records come from**")
                            m1, m2 = st.columns(2)
                            msp = m1.selectbox("Species for map", chosen)
                            mse = m2.selectbox("Season", ["All"] + SEASON_ORDER)
                            md = so[so["species"] == msp]
                            if mse != "All":
                                md = md[md["season"] == mse]
                            md = md[["lat", "lon"]].dropna()
                            if md.empty:
                                st.info("No coordinates are available for this selection.")
                            else:
                                st.map(md.sample(min(2000, len(md)), random_state=0))
                for title, table in (("Distribution-shift indicators (2018–2021 vs 2022–2025)", "shift_results"),
                                     ("Spatial and habitat shift", "spatial_shift")):
                    df = read_sql(f"SELECT * FROM {table}")
                    if not df.empty:
                        st.markdown(f"**{title}**")
                        st.dataframe(df[df["species"].isin(chosen)], use_container_width=True, hide_index=True)
                st.caption("A shift flag is a reason to look closer. It doesn’t prove the birds themselves "
                           "moved.")
    except Exception as e:
        st.warning(f"Could not load biodiversity insights: {e}")

# ------------------------------------------------------------ TAB 3
if page == "My logbook":
    header("My logbook", "Every sighting you have added from this app.")
    try:
        mine = read_sql("""SELECT observed_date, species, confidence, site, habitat, season, lat, lon
                           FROM observations WHERE source='dashboard_upload' ORDER BY id DESC""")
        if mine.empty:
            st.info("Nothing here yet. Identify a bird and add it to your logbook.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Entries", len(mine))
            m2.metric("Species", mine["species"].nunique())
            m3.metric("Average confidence", f"{mine['confidence'].mean()*100:.0f}%")
            st.dataframe(mine, use_container_width=True, hide_index=True)
            st.download_button("Download as CSV", mine.to_csv(index=False).encode("utf-8"),
                               "my_bird_observations.csv", "text/csv")
    except Exception as e:
        st.error(f"Could not load saved observations: {e}")

# ------------------------------------------------------------ TAB 4
if page == "About":
    header("About this project", "What the model can do, and where it falls short.")
    st.markdown(f"""
The classifier is a MobileNetV2 network trained on 4,796 photos of {n_classes} bird species. Each upload is resized to {IMAGE_SIZE} × {IMAGE_SIZE}, run through MobileNetV2 preprocessing and classified as a whole. There is no bird detection or cropping step, so a small bird in a big scene will score badly. On the held-out test set it got 83.61% right.

**What it can’t do**
- Name a species outside its {n_classes}. Other birds get pushed into the closest one.
- Tell you how sure it really is. A high score can still be wrong.
- Handle photos that look very different from the training images.

**About the data**
- A logbook entry is a sighting, not a count of birds.
- Habitat is guessed from the nearest reference site within {SITE_RADIUS_KM:.0f} km.
- Trends depend on how much people record, and where, as much as on the birds.
""")

    st.markdown("### Model card")
    a, b, c, d = st.columns(4)
    a.metric("Architecture", "MobileNetV2")
    b.metric("Training images", "4,796")
    c.metric("Input size", f"{IMAGE_SIZE} × {IMAGE_SIZE}")
    d.metric("Test accuracy", "83.61%")