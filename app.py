import os
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from model import NecklineModel, DISPLAY

st.set_page_config(page_title="Kurta neckline classifier", page_icon="👗")

st.markdown("""
<style>
.banner {
    background: linear-gradient(135deg, #8C1C4A 0%, #B5446E 100%);
    border-radius: 16px; padding: 26px 28px; margin-bottom: 18px; color: #FFFFFF;
}
.banner h1 {
    font-family: Georgia, 'Times New Roman', serif; font-size: 1.9rem;
    line-height: 1.25; margin: 0 0 6px 0; padding: 0; color: #FFFFFF;
}
.banner .sub { font-size: 1rem; opacity: 0.92; margin-bottom: 14px; }
.banner .people { font-size: 0.95rem; line-height: 1.7; }
.banner .meta { font-size: 0.85rem; opacity: 0.85; margin-top: 10px; }
.footer { text-align: center; color: #8A6F7B; font-size: 0.85rem; margin-top: 30px; }
[data-testid="stImage"] img { border-radius: 12px; }
</style>
<div class="banner">
  <h1>Neckline Classification of Women's Kurtas</h1>
  <div class="sub">Using Deep Learning: a detector finds the neckline, a CNN names its type</div>
  <div class="people">
    <b>Munaza Munir</b> (70146760) &nbsp;&bull;&nbsp; <b>Aima Asim</b> (70144708)
  </div>
  <div class="meta">BSCS-7A &nbsp;|&nbsp; Machine Learning &nbsp;|&nbsp; Submitted to Dr. Mubashar Siddique</div>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return NecklineModel("models")


model = load_model()
examples = pd.read_csv("examples/labels.csv")      # filename, true_label

RESULTS = pd.DataFrame({
    "Model": ["Majority baseline", "ID3 (entropy tree)", "Naive Bayes",
              "SVM (RBF, C=10, balanced)", "CNN (images)"],
    "Input": ["-", "Attributes", "Attributes", "Attributes", "Images"],
    "Test accuracy (%)": [26.07, 25.46, 32.52, 29.75, 73.01],
    "Macro F1": [0.052, 0.250, 0.250, 0.278, 0.710],
}).set_index("Model")


def show_prediction(img):
    """Run the model, draw the box, show top 3. Returns the predicted name or None."""
    res = model.predict(img)
    img = img.convert("RGB")
    if res is None:
        st.image(img)
        st.warning("No neckline was found in this photo. Try a front-facing kurta photo.")
        return None
    boxed = img.copy()
    ImageDraw.Draw(boxed).rectangle(res["box"], outline=(27, 175, 122), width=5)
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(boxed, caption="Detected neckline")
    with col2:
        name, conf = next(iter(res["scores"].items()))
        if conf >= 0.5:
            st.subheader(f"{name}")
            st.write(f"{conf * 100:.0f}% confident")
        else:
            st.subheader(f"Not sure: {name}")
            st.write(f"Only {conf * 100:.0f}% confident")
        st.write("Top 3")
        for n, p in list(res["scores"].items())[:3]:
            st.write(f"{n}: {p * 100:.0f}%")
            st.progress(min(max(p, 0.0), 1.0))
    return name


c1, c2, c3 = st.columns(3)
c1.metric("Best model", "CNN")
c2.metric("Test accuracy", "73.0%")
c3.metric("Test products", "652")

tab1, tab2, tab3 = st.tabs(["Upload a photo", "Check on test products", "Model comparison"])

with tab1:
    file = st.file_uploader("Kurta photo", type=["jpg", "jpeg", "png", "webp"])
    if file is not None:
        show_prediction(Image.open(file))

with tab2:
    st.write("These products were never seen in training, so we know their true neckline.")
    if st.button("Show a random test product"):
        st.session_state.ex = examples.sample(1).iloc[0].to_dict()
    if "ex" in st.session_state:
        ex = st.session_state.ex
        true = DISPLAY.get(ex["true_label"], ex["true_label"])
        pred = show_prediction(Image.open(f"examples/{ex['filename']}"))
        st.write(f"True label: {true}")
        if pred == true:
            st.success("Correct prediction")
        elif pred is not None:
            st.error(f"Wrong prediction (predicted {pred})")

with tab3:

        if os.path.exists("comparison_chart.png"):
        st.image("comparison_chart.png")
        st.subheader("Where does the CNN make mistakes?")
    if os.path.exists("confusion_matrix.png"):
        st.image("confusion_matrix.png", caption="CNN confusion matrix on the 652 test products")
    st.write("Mandarin/Band Collar, V-Neck and Round Neck are recognised best. "
             "Keyhole Neck is the weakest, and Boat Neck and Round Neck are often confused.")
    st.write("All models were tested on the same 652 products.")
    st.dataframe(RESULTS)
    st.bar_chart(RESULTS["Test accuracy (%)"])
    if os.path.exists("comparison_chart.png"):
        st.image("comparison_chart.png")
    st.write("The CNN is the best model by a large margin. Attributes such as colour, "
             "fabric and sleeve say very little about the neckline, but the picture does.")

st.markdown('<div class="footer">Made by Munaza Munir &amp; Aima Asim &nbsp;|&nbsp; '
            'Images from the Kouture dataset (Kaggle, MIT license)</div>',
            unsafe_allow_html=True)
