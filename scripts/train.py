import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import f1_score

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--output',default='models/defect_resnet18.pt'); p.add_argument('--epochs',type=int,default=3); p.add_argument('--limit',type=int,default=0); args=p.parse_args()
    root=Path(args.data); tf=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    eval_tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train=datasets.ImageFolder(root/'train',transform=tf); val=datasets.ImageFolder(root/'val',transform=eval_tf)
    if args.limit: train.samples=train.samples[:args.limit]; train.targets=[x[1] for x in train.samples]
    loader=DataLoader(train,batch_size=32,shuffle=True,num_workers=0); vloader=DataLoader(val,batch_size=32,num_workers=0)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT); model.fc=nn.Linear(model.fc.in_features,len(train.classes)); model.to(device)
    for parameter in model.parameters(): parameter.requires_grad=False
    for parameter in model.fc.parameters(): parameter.requires_grad=True
    opt=torch.optim.Adam(model.parameters(),lr=1e-4); loss_fn=nn.CrossEntropyLoss(); best=0
    for epoch in range(args.epochs):
        model.train()
        for x,y in loader: opt.zero_grad(); loss_fn(model(x.to(device)),y.to(device)).backward(); opt.step()
        model.eval(); truth=[]; pred=[]
        with torch.no_grad():
            for x,y in vloader: pred.extend(model(x.to(device)).argmax(1).cpu().tolist()); truth.extend(y.tolist())
        score=f1_score(truth,pred,average='macro'); print(f'epoch={epoch+1} val_f1={score:.4f}')
        if score>best: best=score; Path(args.output).parent.mkdir(exist_ok=True); torch.save({'state_dict':model.state_dict(),'class_names':train.classes,'val_f1':score},args.output)
    print(f'Meilleur F1 macro: {best:.4f}')
if __name__=='__main__': main()
