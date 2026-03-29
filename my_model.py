import os
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim

class my_net(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet=models.resnet50(pretrained=True)
        self.resnet=nn.Sequential(*list(self.resnet.children())[:-1])

        for param in self.resnet.parameters():
            param.requires_grad = False


        #Age branch

        self.age_fc1=nn.Linear(2048,512)
        self.age_fc2=nn.Linear(512,512)
        self.age=nn.Linear(512,1)

        self.relu=nn.ReLU()
        self.sigmoid=nn.Sigmoid()

        #Gender branch
        self.gender_fc1=nn.Linear(2048,512)
        self.gender_fc2=nn.Linear(512,512)
        self.gender=nn.Linear(512,1)

    def forward(self,x):

        a=self.resnet(x) #The feature map will be in 2d due to the feature maps which needs to be falttened to get the weights there(Logic)
        a=torch.flatten(a,1)



        age_output=self.relu(self.age_fc1(a))
        age_output=self.relu(self.age_fc2(age_output))
        age_output=self.age(age_output)

        gender_output=self.relu(self.gender_fc1(a))
        gender_output=self.relu(self.gender_fc2(gender_output))
        gender_output=self.sigmoid(self.gender(gender_output))

        return age_output,gender_output
