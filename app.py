
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from model import create_model


st.set_page_config(page_title="LandCover", layout="wide")

classes = [
    "AnnualCrop", "Forest", "HerbaceousVegetation",
    "Highway", "Industrial", "Pasture", "PermanentCrop",
    "Residential", "River", "SeaLake"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


@st.cache_resource
def load_model():
    model = create_model().to(device)
    model.load_state_dict(
        torch.load("models/resnet18.pth", map_location=device)
    )
    return model.eval()


page = st.sidebar.radio(
    "Navigation", ["Classification", "Performance"]
)

if page == "Classification":
    st.title("Satellite Image Classification")

    uploaded = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            probs = torch.softmax(load_model()(tensor), dim=1)[0].cpu()

        index = int(probs.argmax())
        left, right = st.columns(2)

        left.image(image, width=400)
        right.metric("Prediction", classes[index])
        right.metric("Confidence", f"{probs[index]:.2%}")

        for i in probs.argsort(descending=True).tolist():
            right.write(f"{classes[i]}: {probs[i]:.2%}")
            right.progress(float(probs[i]))

else:
    st.title("Model Performance")

    metrics = pd.read_csv("results/test_metrics.csv")

    for col, row in zip(st.columns(5), metrics.itertuples()):
        col.metric(row.Metric, f"{row.Value:.2%}")

    left, right = st.columns(2)

    left.image("results/accuracy.png")
    right.image("results/loss.png")
    left.image("results/confusion_matrix.png")
    right.image("results/roc_curves.png")

    st.dataframe(pd.read_csv("results/class_metrics.csv"), hide_index=True)
