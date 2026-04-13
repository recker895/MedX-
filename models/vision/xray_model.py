import torch
import torch.nn as nn
import torchvision.models as models

class XRayModel(nn.Module):

    def __init__(self):
        super(XRayModel, self).__init__()

        # Load pretrained ResNet-50
        self.model = models.resnet50(pretrained=True)

        # Change output layer to 2 classes
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)

    def forward(self, x):
        return self.model(x) 