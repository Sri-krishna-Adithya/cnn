import torchvision.transforms as transforms
import torch.nn as nn


class my_net(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature=nn.Sequential(

            nn.Conv2d(3,256,kernel_size=3, padding='same'),#For detecting the edges
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256,256,kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256,128,kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.sigmoid=nn.Sigmoid()
        self.age_fc=nn.Sequential(
            nn.Flatten(),
            nn.Linear(27*27*128,512),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(256,1),
        )
        self.gender_fc=nn.Sequential(
            nn.Flatten(),
            nn.Linear(27*27*128,512),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(256,1),
        )



    def forward(self,x):
        conv_features=self.feature(x)
        age_output=self.age_fc(conv_features)
        gender_output=self.gender_fc(conv_features)
        gender_output=self.sigmoid(gender_output)
        return age_output,gender_output
