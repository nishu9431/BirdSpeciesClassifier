
import os
import json
import math
import sqlite3
import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


st.set_page_config(
    page_title="Bengaluru Bird Biodiversity Monitor",
    page_icon="🐦",
    layout="wide"
)

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "bird_observations.db")
MODEL_PATH = os.path.join(BASE, "bird_model.keras")
INFO_PATH = os.path.join(BASE, "model_info.json")

SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]

LOW_CONF = 0.60
MIN_MARGIN = 0.15
YOLO_CONF = 0.35

SITES = [
    ("Hebbal Lake", 13.0450, 77.5900, "Wetland"),
    ("Sankey Tank", 13.0100, 77.5710, "Wetland"),
    ("Ulsoor Lake", 12.9830, 77.6200, "Wetland"),
    ("Bellandur Lake", 12.9370, 77.6710, "Wetland"),
    ("Varthur Lake", 12.9380, 77.7400, "Wetland"),
    ("Jakkur Lake", 13.0780, 77.6080, "Wetland"),
    ("Lalbagh", 12.9507, 77.5848, "Park/Garden"),
    ("Cubbon Park", 12.9763, 77.5929, "Park/Garden"),
    ("GKVK Campus", 13.0750, 77.5800, "Open/Agricultural"),
    ("Hesaraghatta", 13.1400, 77.4900, "Open/Agricultural"),
    ("Turahalli Forest", 12.8999, 77.5100, "Scrub/Forest"),
    ("Bannerghatta NP", 12.8000, 77.5770, "Scrub/Forest"),
]

SITE_RADIUS_KM = 2.0


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )

    return 2 * R * math.asin(math.sqrt(a))


def assign_site(lat, lon):
    best = min(
        SITES,
        key=lambda s: haversine(lat, lon, s[1], s[2])
    )

    distance = haversine(lat, lon, best[1], best[2])

    if distance <= SITE_RADIUS_KM:
        return best[0], best[3]

    return "Other (urban/residential)", "Urban"


def season_of(month):
    if month in (12, 1, 2):
        return "Winter"
    elif month in (3, 4, 5):
        return "Summer"
    elif month in (6, 7, 8, 9):
        return "Monsoon"
    else:
        return "Post-monsoon"


@st.cache_resource
def load_model():
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(INFO_PATH, "r") as f:
        info = json.load(f)

    return model, info["classes"], info["img_size"]


@st.cache_resource
def load_detector():
    from ultralytics import YOLO

    return YOLO("yolov8n.pt")


def detect_bird(img):
    detector = load_detector()

    results = detector.predict(
        source=img.convert("RGB"),
        classes=[14],
        conf=YOLO_CONF,
        verbose=False
    )

    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            return True

    return False


def predict(img):
    import tensorflow as tf

    model, classes, size = load_model()

    x = np.array(
        img.convert("RGB").resize(
            (size, size),
            Image.BILINEAR
        ),
        dtype="float32"
    )

    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    probabilities = model.predict(
        x[None],
        verbose=0
    )[0]

    order = np.argsort(probabilities)[::-1]

    predictions = [
        (classes[i], float(probabilities[i]))
        for i in order
    ]

    return predictions


@st.cache_data(ttl=300)
def q(sql):
    con = sqlite3.connect(DB)
    df = pd.read_sql(sql, con)
    con.close()
    return df


def save_observation(species, date, lat, lon, site, habitat, conf):
    con = sqlite3.connect(DB)

    con.execute(
        """INSERT INTO observations
        (source, gbif_id, species, observed_date, year, month,
        season, lat, lon, site, habitat, confidence, dataset)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            "dashboard_upload",
            None,
            species,
            date.isoformat(),
            date.year,
            date.month,
            season_of(date.month),
            lat,
            lon,
            site,
            habitat,
            conf,
            "dashboard"
        )
    )

    con.commit()
    con.close()

    q.clear()


st.title("🐦 AI-Based Bird Biodiversity Monitoring: Bengaluru")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Identify a bird",
        "Biodiversity insights",
        "My observations",
        "About & limitations"
    ]
)


# TAB 1: BIRD IDENTIFICATION

with tab1:

    st.subheader("Upload a bird photo")

    up = st.file_uploader(
        "JPG or PNG",
        type=["jpg", "jpeg", "png"]
    )

    if up:

        try:
            img = Image.open(up).convert("RGB")

            c1, c2 = st.columns(2)

            c1.image(
                img,
                use_container_width=True
            )

            with st.spinner("Checking whether the image contains a bird..."):

                bird_found = detect_bird(img)

            if not bird_found:

                c2.error("No bird detected!")

                c2.warning(
                    "This image was not detected as a bird. "
                    "It may be a non-bird image or the bird may be "
                    "too small or unclear."
                )

            else:

                c2.success("Bird detected!")

                with st.spinner("Identifying bird species..."):

                    preds = predict(img)

                top, conf = preds[0]

                second_conf = preds[1][1] if len(preds) > 1 else 0

                margin = conf - second_conf

                c2.metric(
                    "Predicted species",
                    top
                )

                c2.progress(
                    min(max(conf, 0.0), 1.0),
                    text=f"Model confidence: {conf * 100:.1f}%"
                )

                c2.write("Other possibilities:")

                for name, probability in preds[1:3]:
                    c2.write(
                        f"- {name}: {probability * 100:.1f}%"
                    )

                uncertain = (
                    conf < LOW_CONF
                    or margin < MIN_MARGIN
                )

                if uncertain:

                    c2.warning(
                        "Species identification is uncertain. "
                        "The bird may belong to a species outside "
                        "the five classes used for training."
                    )

                else:

                    c2.success(
                        "The model predicts a supported species. "
                        "Please verify the identification."
                    )

                st.markdown("#### Record this observation")

                if uncertain:
                    verified = st.checkbox(
                        "I have manually verified this bird species"
                    )
                else:
                    verified = st.checkbox(
                        "I have checked and confirmed this identification"
                    )

                d1, d2 = st.columns(2)

                date = d1.date_input(
                    "Date observed",
                    datetime.date.today()
                )

                site_names = [
                    s[0] for s in SITES
                ] + [
                    "Other location (enter coordinates)"
                ]

                choice = d2.selectbox(
                    "Location",
                    site_names
                )

                if choice.startswith("Other"):

                    lat = d1.number_input(
                        "Latitude",
                        value=12.97,
                        format="%.5f"
                    )

                    lon = d2.number_input(
                        "Longitude",
                        value=77.59,
                        format="%.5f"
                    )

                    site, habitat = assign_site(lat, lon)

                else:

                    _, lat, lon, habitat = next(
                        s for s in SITES if s[0] == choice
                    )

                    site = choice

                st.caption(
                    f"Season: **{season_of(date.month)}** | "
                    f"Habitat: **{habitat}** | "
                    f"Site: **{site}**"
                )

                if st.button(
                    "Save observation",
                    disabled=not verified
                ):

                    save_observation(
                        top,
                        date,
                        lat,
                        lon,
                        site,
                        habitat,
                        conf
                    )

                    st.success("Observation saved successfully!")

        except Exception as e:

            st.error(f"Error processing image: {e}")


# TAB 2: BIODIVERSITY INSIGHTS

with tab2:

    rates = q("SELECT * FROM species_rates")

    obs = q(
        "SELECT species, season, habitat, lat, lon, year "
        "FROM observations"
    )

    species_all = sorted(rates.species.unique())

    chosen = st.multiselect(
        "Species",
        species_all,
        default=species_all
    )

    if not chosen:

        st.info("Select at least one species.")

    else:

        r = rates[rates.species.isin(chosen)]

        st.caption(
            "Rates are records per 1,000 bird records of any species, "
            "so changes in the number of birders do not masquerade "
            "as changes in birds."
        )

        a, b = st.columns(2)

        seas = (
            r.groupby(["species", "season"])
            .agg(
                n=("n", "sum"),
                t=("total_bird_records", "sum")
            )
            .reset_index()
        )

        seas["rate"] = seas.n / seas.t * 1000

        a.markdown("**Seasonal pattern**")

        a.bar_chart(
            seas.pivot(
                index="season",
                columns="species",
                values="rate"
            ).reindex(SEASON_ORDER)
        )

        yr = (
            r.groupby(["species", "year"])
            .agg(
                n=("n", "sum"),
                t=("total_bird_records", "sum")
            )
            .reset_index()
        )

        yr["rate"] = yr.n / yr.t * 1000

        b.markdown("**Yearly trend**")

        b.line_chart(
            yr.pivot(
                index="year",
                columns="species",
                values="rate"
            )
        )

        st.markdown("**Habitat share of records**")

        h = (
            obs[obs.species.isin(chosen)]
            .groupby(["species", "habitat"])
            .size()
            .unstack(fill_value=0)
        )

        if not h.empty:
            st.bar_chart(
                h.div(h.sum(axis=1), axis=0) * 100
            )

        st.markdown("**Where records come from**")

        m1, m2 = st.columns(2)

        sp_map = m1.selectbox(
            "Species for map",
            chosen
        )

        season_map = m2.selectbox(
            "Season",
            ["All"] + SEASON_ORDER
        )

        mm = obs[obs.species == sp_map]

        if season_map != "All":
            mm = mm[mm.season == season_map]

        map_data = mm[["lat", "lon"]].dropna()

        if len(map_data):
            st.map(
                map_data.sample(
                    min(2000, len(map_data)),
                    random_state=0
                )
            )
        else:
            st.info("No location records available.")

        st.markdown(
            "**Distribution-shift indicators "
            "(2018 to 2021 vs 2022 to 2025)**"
        )

        shift = q("SELECT * FROM shift_results")

        shift = shift[shift.species.isin(chosen)][
            [
                "species",
                "season",
                "rate_A",
                "rate_B",
                "rel_change_pct",
                "flag"
            ]
        ]

        st.dataframe(
            shift,
            hide_index=True,
            use_container_width=True
        )

        st.markdown("**Spatial and habitat shift**")

        st.dataframe(
            q("SELECT * FROM spatial_shift"),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "A flag means a change in recorded observations. "
            "It is a prompt for further investigation, not proof "
            "that the real bird population changed."
        )


# TAB 3: MY OBSERVATIONS

with tab3:

    st.subheader("Observations saved from this dashboard")

    con = sqlite3.connect(DB)

    mine = pd.read_sql(
        """SELECT observed_date, species, confidence, site,
        habitat, season, lat, lon
        FROM observations
        WHERE source='dashboard_upload'
        ORDER BY id DESC""",
        con
    )

    con.close()

    if mine.empty:

        st.info(
            "Nothing saved yet. Identify a bird in the first tab "
            "and click Save."
        )

    else:

        st.dataframe(
            mine,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download as CSV",
            mine.to_csv(index=False),
            "my_observations.csv"
        )

    st.caption(
        "On free hosting, saved observations can be reset "
        "when the app restarts, so download your CSV regularly."
    )


# TAB 4: ABOUT AND LIMITATIONS

with tab4:

    st.markdown("""
**How it works**

A YOLOv8 object detector first checks for a bird using its general
COCO bird category. A MobileNetV2-based CNN then classifies detected
birds into five Bengaluru species.

Location, date, season and habitat are stored with each observation.
Biodiversity patterns come from public GBIF occurrence records.

**Limitations**

- The detector can miss small, distant or unclear birds.
- The general YOLO bird category is not a perfect bird-versus-animal
  verification system. A detection is not proof that the image
  contains a bird.
- MobileNet knows only five species. Other birds may be confused
  with one of those five.
- Confidence and the difference between the top two scores are
  screening indicators, not guarantees of correct identification.
- Training photos come from citizen-science records and vary
  in quality.
- Records show where and when people observed birds, not true
  abundance.
- Habitat is assigned from the nearest reference site within
  2 km, which is an approximation.
- Shift flags are screening indicators, not proof of a real
  population change.
""")
