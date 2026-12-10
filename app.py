import os
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from model import NecklineModel, DISPLAY

st.set_page_config(page_title="Kurta neckline classifier", page_icon="👗")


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


st.title("Neckline classification of women's kurtas")
st.write("A detector finds the neckline, then a CNN predicts its type "
         "(8 types, 73.0% accuracy on 652 test products).")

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
    st.write("All models were tested on the same 652 products.")
    st.dataframe(RESULTS)
    st.bar_chart(RESULTS["Test accuracy (%)"])
    if os.path.exists("comparison_chart.png"):
        st.image("comparison_chart.png")
    st.write("The CNN is the best model by a large margin. Attributes such as colour, "
             "fabric and sleeve say very little about the neckline, but the picture does.")

st.caption("Images from the Kouture dataset (Kaggle, MIT license).")
