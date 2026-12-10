"""Localize the visible depression on the calyx side of an individual apple crop."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ContactNet(nn.Module):
    def __init__(self, coco_weights):
        super().__init__()
        from ultralytics import YOLO
        self.encoder = YOLO(str(coco_weights)).model.model[:7]
        self.lateral = nn.ModuleList([nn.Conv2d(ch,32,1) for ch in (64,128,256)])
        self.head = nn.Sequential(nn.Conv2d(96,48,3,padding=1,bias=False),nn.BatchNorm2d(48),nn.SiLU(),
                                  nn.Conv2d(48,24,3,padding=1,bias=False),nn.BatchNorm2d(24),nn.SiLU(),
                                  nn.Conv2d(24,1,1))
        nn.init.constant_(self.head[-1].bias,-2.5)

    def forward(self, x):
        levels = []
        for i,layer in enumerate(self.encoder):
            x=layer(x)
            if i in (2,4,6):
                level=self.lateral[len(levels)](x)
                if levels:
                    level=F.interpolate(level,size=levels[0].shape[-2:],mode="bilinear",align_corners=False)
                levels.append(level)
        return self.head(torch.cat(levels,dim=1))[:,0]


def read_peaks(logits):
    """Read peak coordinates normalized to the RGB crop, with local sub-cell refinement."""
    p=logits.sigmoid().detach().float().cpu().numpy()
    out=[]
    for heat in p:
        h,w=heat.shape
        y,x=np.unravel_index(np.argmax(heat),heat.shape)
        top,bottom=max(0,y-1),min(h,y+2)
        left,right=max(0,x-1),min(w,x+2)
        weights=heat[top:bottom,left:right]**4
        yy,xx=np.mgrid[top:bottom,left:right]
        out.append([((xx*weights).sum()/weights.sum()+.5)/w,
                    ((yy*weights).sum()/weights.sum()+.5)/h,float(heat[y,x])])
    return np.asarray(out)


def image_tensor(images,device):
    # Disk and OpenCV use BGR. The pretrained encoder expects RGB in [0,1].
    rgb=np.stack(images)[:,:,:,::-1].copy()
    return torch.from_numpy(rgb).to(device).permute(0,3,1,2).float()/255
