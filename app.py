"""Streamlit demo: upload a dish photo, get the dish, top-3 and a nutrition card.

Run: streamlit run app.py
"""

import streamlit as st
from PIL import Image

from src.config import load_config, resolve
from src.predict import Estimator

st.set_page_config(page_title="Nutrition Estimator", page_icon="🍽️", layout="centered")


@st.cache_resource  # load the model once per server, not on every click
def get_estimator() -> Estimator:
    return Estimator(load_config())


def nutrition_card(nutrition: dict, portion: dict) -> None:
    """Show calories and macros for one serving."""
    st.subheader(f"Nutrition for a {portion['size']} serving (~{nutrition['portion_g']} g)")
    cols = st.columns(4)
    cols[0].metric("Calories", f"{nutrition['kcal']} kcal")
    cols[1].metric("Protein", f"{nutrition['protein_g']} g")
    cols[2].metric("Carbs", f"{nutrition['carbs_g']} g")
    cols[3].metric("Fat", f"{nutrition['fat_g']} g")
    st.caption(
        f"Source: {nutrition['source']}. Values are averages for the dish, not lab measurements."
    )


st.title("🍽️ Menu Nutrition Estimator")
st.write("Upload a photo of a dish to estimate what it is and its calories and macros.")

cfg = load_config()
if not resolve(cfg["paths"]["best_weights"]).exists():
    st.error("No trained model found at models/best.pt. Run training first (see README).")
    st.stop()
estimator = get_estimator()

upload = st.file_uploader("Dish photo", type=["jpg", "jpeg", "png", "webp"])
if upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, use_container_width=True)

    override = st.radio(
        "Portion size", ["Auto (from photo)", "small", "medium", "large"], horizontal=True, index=0
    )
    result = estimator.estimate(image, None if override.startswith("Auto") else override)
    portion = result["portion"]
    if portion["source"] == "manual":
        how = "set manually"
    else:
        how = f"food fills {portion['fill_ratio']:.0%} of the photo"
    st.caption(f"Portion: **{portion['size']}** (x{portion['factor']}, {how})")

    top3 = result["top3"]
    if result["sure"]:
        st.success(
            f"**{result['dish'].replace('_', ' ').title()}**, confidence {result['confidence']:.0%}"
        )
        dish = result["dish"]
    else:
        st.warning(result["message"])
        labels = [f"{t['dish'].replace('_', ' ')} ({t['confidence']:.0%})" for t in top3]
        dish = top3[labels.index(st.radio("Which dish is it?", labels))]["dish"]

    with st.expander("Top-3 predictions", expanded=not result["sure"]):
        for t in top3:
            st.progress(
                t["confidence"], text=f"{t['dish'].replace('_', ' ')}: {t['confidence']:.1%}"
            )

    nutrition = estimator.nutrition_for(dish, portion["factor"])
    if "error" in nutrition:
        st.error(nutrition["error"])
    else:
        nutrition_card(nutrition, portion)
