import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.vision.xray_model import XRayModel

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load dataset
dataset = datasets.ImageFolder("data/chest_xray", transform=transform)

# Create dataloader
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# Initialize model
model = XRayModel()

# Loss + optimizer
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(5):

    for images, labels in loader:

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} Loss: {loss.item()}")

# Save model
torch.save(model.state_dict(), "model.pth")