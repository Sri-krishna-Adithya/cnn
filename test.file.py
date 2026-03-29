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
from my_model import my_net


age=[]
gender=[]
img_path=[]
path='/Users/srikrishnaadithyakatragadda/Desktop/UTKFace'
for file in os.listdir(path):
    if not file.endswith('.jpg'):
        continue
    age.append(int(file.split('_')[0]))
    gender.append(int(file.split('_')[1]))
    img_path.append(file)
df=pd.DataFrame({'age':age,'gender':gender,'img_path':img_path})
print(df.shape)
device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
train_df,test_df=train_test_split(df,test_size=0.2,shuffle=True,stratify=df['gender'])
test_model=my_net()
test_model.load_state_dict(torch.load('model_weights.pt'))
test_model.to(device)
class UTKFaceDataset(Dataset):
    def __init__(self,df,folder_path,transforms=None):
        self.df=df
        self.folder_path=folder_path
        self.transforms=transforms
    def __len__(self):
        return len(self.df)
    def __getitem__(self, index):

        img_name=self.df.iloc[index]['img_path']
        age=self.df.iloc[index]['age']
        gender=self.df.iloc[index]['gender']
        image_path=os.path.join(self.folder_path,img_name)
        image=Image.open(image_path).convert('RGB')
        if self.transforms is not None:
            image=self.transforms(image)

        return image,torch.tensor(age,dtype=torch.float32),torch.tensor(gender,dtype=torch.float32)


train_tranforms=transforms.Compose([
    transforms.Resize((220,220)),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
test_tranforms=transforms.Compose([
    transforms.Resize((220,220)),
    transforms.ToTensor(),
])

if torch.backends.mps.is_available():
    device=torch.device('mps')
else:
    device=torch.device('cpu')

model = my_net().to(device)

train_dataset = UTKFaceDataset(
    train_df,
    '/Users/srikrishnaadithyakatragadda/Desktop/UTKFace',
    transforms=train_tranforms
)

test_dataset = UTKFaceDataset(
    test_df,
    '/Users/srikrishnaadithyakatragadda/Desktop/UTKFace',
    transforms=test_tranforms
)

train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True)
test_loader=DataLoader(test_dataset,batch_size=32,shuffle=True)


test_tranforms=transforms.Compose([
    transforms.Resize((220,220)),
    transforms.ToTensor()
])


model.eval()
total_count=0
count=0
with torch.no_grad():
    for images,age,gender in test_loader:
        images=images.to(device)
        age=age.reshape(-1,1).to(device)
        gender=gender.reshape(-1,1).to(device)
        pred_age,pred_gender=test_model(images)
        pred_gender=(pred_gender>0.5).int()
        gender=gender.view(-1)
        pred_gender=pred_gender.view(-1)
        count+=(pred_gender==gender).sum().item()
        total_count=total_count+gender.size()[0]
print((count/total_count))




