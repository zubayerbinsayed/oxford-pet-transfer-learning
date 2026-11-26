
from torchvision.datasets import OxfordIIITPet

print("Loading Oxford-IIIT Pet dataset...")

dataset = OxfordIIITPet(
    root="data",
    split="trainval",
    target_types="category",
    download=True
)

print("\nDataset verification:")
print("Total images:", len(dataset))
print("Has image paths:", hasattr(dataset, "_images"))
print("Has labels:", hasattr(dataset, "_labels"))
print("Has classes:", hasattr(dataset, "classes"))
print("Has breed names:", hasattr(dataset, "_breed_names"))

print("\nFirst five labels:", dataset._labels[:5])

if hasattr(dataset, "classes"):
    print("First five breeds:", dataset.classes[:5])
elif hasattr(dataset, "_breed_names"):
    print("First five breeds:", dataset._breed_names[:5])