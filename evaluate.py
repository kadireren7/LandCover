
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    recall_score,
    roc_curve,
    auc
)

from dataset import dataset, test_loader
from model import create_model


device = torch.device("cuda")

model = create_model().to(device)
model.load_state_dict(
    torch.load("models/resnet18.pth", map_location=device)
)
model.eval()

classes = dataset.classes

y_true = []
y_pred = []
y_prob = []

print("Testing model...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        y_true.extend(labels.tolist())
        y_pred.extend(outputs.argmax(1).cpu().tolist())
        y_prob.extend(probabilities.cpu().tolist())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

accuracy = accuracy_score(y_true, y_pred)
sensitivity = recall_score(y_true, y_pred, average="macro")
f1 = f1_score(y_true, y_pred, average="macro")

cm = confusion_matrix(
    y_true, y_pred, labels=range(len(classes))
)

specificities = []

for i in range(len(classes)):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    tn = cm.sum() - tp - fp - fn

    specificities.append(tn / (tn + fp))

specificity = np.mean(specificities)

plt.figure(figsize=(10, 8))

auc_scores = []

for i, name in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_true == i, y_prob[:, i])
    score = auc(fpr, tpr)
    auc_scores.append(score)

    plt.plot(fpr, tpr, label=f"{name} ({score:.4f})")

macro_auc = np.mean(auc_scores)

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - ResNet-18")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig("results/roc_curves.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(12, 10))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
).plot(ax=ax, cmap="Blues", xticks_rotation=45)

plt.title("Confusion Matrix - ResNet-18")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.close()

metrics = {
    "Accuracy": accuracy,
    "Sensitivity": sensitivity,
    "Specificity": specificity,
    "F1 Score": f1,
    "Macro AUC": macro_auc
}

for name, value in metrics.items():
    print(f"{name}: {value:.2%}")

pd.DataFrame(
    metrics.items(),
    columns=["Metric", "Value"]
).to_csv("results/test_metrics.csv", index=False)

pd.DataFrame({
    "Class": classes,
    "Sensitivity": recall_score(
        y_true, y_pred, average=None,
        labels=range(len(classes))
    ),
    "Specificity": specificities,
    "F1 Score": f1_score(
        y_true, y_pred, average=None,
        labels=range(len(classes))
    ),
    "AUC": auc_scores
}).to_csv("results/class_metrics.csv", index=False)

history = pd.read_csv("results/training_history.csv")

plt.plot(history["epoch"], history["train_accuracy"],
         label="Training")
plt.plot(history["epoch"], history["val_accuracy"],
         label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("results/accuracy.png", dpi=300)
plt.close()

plt.plot(history["epoch"], history["train_loss"],
         label="Training")
plt.plot(history["epoch"], history["val_loss"],
         label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("results/loss.png", dpi=300)
plt.close()

print("Evaluation completed.")
print("All results saved in results folder.")
