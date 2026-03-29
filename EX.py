from my_model import my_net
from torchvision.transforms import transforms
from PIL import Image
import torch

t=torch.tensor([[2,3]])
print(t.view(-1))