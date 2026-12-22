import torch
from torch import nn
from torchvision import models,transforms
from PIL import ImageOps
MEAN=[.485,.456,.406]; STD=[.229,.224,.225]
def build(name,pretrained=True):
    if name=='resnet18':
        m=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None); m.fc=nn.Linear(m.fc.in_features,4)
    elif name=='densenet121':
        m=models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None); m.classifier=nn.Linear(m.classifier.in_features,4)
    elif name=='efficientnet_b3':
        m=models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,4)
    else: raise ValueError('Unsupported architecture')
    return m

def crop(im):
    im=ImageOps.exif_transpose(im).convert('RGB'); box=im.convert('L').point(lambda x:255 if x>10 else 0).getbbox()
    return im.crop(box) if box else im

def transform(augment=False, prepared=False):
    ops=[] if prepared else [transforms.Lambda(crop),transforms.Resize((224,224))]
    if augment=='robust':
        ops += [transforms.RandomAffine(8,translate=(.035,.035),scale=(.94,1.06),
                                        interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ColorJitter(brightness=.12,contrast=.15)]
    elif augment: ops += [transforms.RandomRotation(10),transforms.ColorJitter(brightness=.1,contrast=.1)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

def gradcam(model,x,name,index):
    layer=model.layer4[-1] if name=='resnet18' else model.features.denseblock4
    activations=[]
    hook=layer.register_forward_hook(lambda module,args,out:activations.append(out))
    try:
        model.zero_grad(set_to_none=True); logits=model(x.requires_grad_(True)); act=activations[0]
        grad=torch.autograd.grad(logits[0,index],act)[0]
        cam=(grad.mean((2,3),keepdim=True)*act).sum(1).relu()
        cam=torch.nn.functional.interpolate(cam.unsqueeze(1),size=(224,224),mode='bilinear',align_corners=False)[0,0]
        return ((cam-cam.min())/(cam.max()-cam.min()+1e-8)).detach().cpu().numpy()
    finally: hook.remove()
