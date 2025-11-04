import torch
import torch.nn as nn
from torchvision import models


class CSRNet(nn.Module):
	def __init__(self):
		super().__init__()
		vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
		features = list(vgg.features.children())
		# front-end: up to conv5_3 without pooling5
		self.frontend = nn.Sequential(*features[:33])
		# back-end with dilated convolutions
		self.backend = nn.Sequential(
			nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
			nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
			nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
			nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
			nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
			nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
		)
		self.output_layer = nn.Conv2d(64, 1, 1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.frontend(x)
		x = self.backend(x)
		x = self.output_layer(x)
		return torch.relu(x)


