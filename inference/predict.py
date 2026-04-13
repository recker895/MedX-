import torch
from PIL import Image
from torchvision import transforms

from models.vision.xray_model import XRayModel

# Load model
model = XRayModel()
model.load_state_dict(torch.load("model.pth"))
model.eval()

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict(image_path):

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)

    _, predicted = torch.max(output, 1)

    return predicted.item()


# Test example
print(predict("data/chest_xray/normal/IM-0001-0001.jpeg"))