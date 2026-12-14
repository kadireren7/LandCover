from pathlib import Path

folder = Path("data/Dataset")

for image in folder.glob("*.jpg"):
    category = image.stem.split("_")[0]

    target = folder / category
    target.mkdir(exist_ok=True)

    image.rename(target / image.name)

print("Dataset prepared successfully.")
