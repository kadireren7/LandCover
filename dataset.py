import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

classes = ["AnnualCrop", "Forest", "Industrial", "Residential", "SeaLake"]

dataset = datasets.ImageFolder(
    "data/Dataset",
    transform=transform
)

dataset.samples = [
    (path, classes.index(dataset.classes[label]))
    for path, label in dataset.samples
    if dataset.classes[label] in classes
]
dataset.classes = classes

train_data, val_data, test_data = random_split(
    dataset,
    [0.7, 0.15, 0.15],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=32
)

test_loader = DataLoader(
    test_data,
    batch_size=32
)
