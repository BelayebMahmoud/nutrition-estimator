"""Streamlit demo: upload a dish photo, get the dish, top-3 and a nutrition card.

Run: streamlit run app.py
"""

import streamlit as st
from PIL import Image, ImageOps

from src.config import load_config, resolve
from src.predict import Estimator

st.set_page_config(page_title="Nutrition Estimator", page_icon="🍽️", layout="centered")
AUTO = "Auto (from photo)"


@st.cache_resource  # load the model once per server, not on every click
def get_estimator() -> Estimator:
    return Estimator(load_config())


def pretty(dish: str) -> str:
    return dish.replace("_", " ")


def nutrition_card(nutrition: dict, portion: dict) -> None:
    """Show calories and macros for one serving."""
    st.subheader(f"Nutrition for a {portion['size']} serving (~{nutrition['portion_g']} g)")
    cols = st.columns(4)
    cols[0].metric("Calories", f"{nutrition['kcal']} kcal")
    cols[1].metric("Protein", f"{nutrition['protein_g']} g")
    cols[2].metric("Carbs", f"{nutrition['carbs_g']} g")
    cols[3].metric("Fat", f"{nutrition['fat_g']} g")
    st.caption(
        f"Medium = USDA typical serving of {nutrition['base_portion_g']} g "
        f"(for some dishes this is one piece, e.g. one falafel ball). "
        f"Source: {nutrition['source']}. Values are dish averages, not lab measurements."
    )


st.title("🍽️ Menu Nutrition Estimator")
st.write("Upload a photo of a dish to estimate what it is and its calories and macros.")

cfg = load_config()
weights = resolve(cfg["paths"]["best_weights"])
if not weights.exists():
    st.error(f"No trained model found at {weights}. Run training first (see README).")
    st.stop()
estimator = get_estimator()

upload = st.file_uploader("Dish photo", type=["jpg", "jpeg", "png", "webp"])
if upload:
    # Phone photos often store rotation in EXIF instead of in the pixels: apply it first,
    # otherwise the model and GrabCut would see the dish sideways.
    image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    st.image(image, use_container_width=True)

    sizes = list(cfg["portion"]["factors"])
    override = st.radio("Portion size", [AUTO, *sizes], horizontal=True, index=0)
    result = estimator.estimate(image, None if override == AUTO else override)
    portion = result["portion"]
    if portion["source"] == "manual":
        how = "set manually"
    else:
        how = f"food fills {portion['fill_ratio']:.0%} of the photo"
    st.caption(f"Portion: **{portion['size']}** (x{portion['factor']}, {how})")

    top3 = result["top3"]
    if result["sure"]:
        st.success(f"**{pretty(result['dish']).title()}**, confidence {result['confidence']:.0%}")
        dish = result["dish"]
    else:
        st.warning(result["message"])
        labels = [f"{pretty(t['dish'])} ({t['confidence']:.0%})" for t in top3]
        # index=None: show no nutrition until the user confirms a dish, so an uncertain
        # guess is never presented as an answer.
        choice = st.radio("Which dish is it?", labels, index=None)
        dish = top3[labels.index(choice)]["dish"] if choice else None

    with st.expander("Top-3 predictions", expanded=not result["sure"]):
        for t in top3:
            st.progress(t["confidence"], text=f"{pretty(t['dish'])}: {t['confidence']:.1%}")

    if dish:
        nutrition = estimator.nutrition_for(dish, portion["factor"])
        if "error" in nutrition:
            st.error(nutrition["error"])
        else:
            nutrition_card(nutrition, portion)
