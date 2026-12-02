"""Train a strided 4x4 convolution, a full-field 3x3 convolution, ReLU and classifier."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

p = argparse.ArgumentParser()
p.add_argument("data", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--stride-three", action="store_true",
               help="use a 2x2 dilated pool at stride 3 and a 64-channel hidden layer")
p.add_argument("--hidden",type=int,choices=(32,48,64),default=64,
               help="hidden channels for the stride-three pooling model")
p.add_argument("--teacher",type=Path,help="frozen 64-channel stride-three model with the same training split")
p.add_argument("--augment",action="store_true",help="use training-only affine transforms before pooling")
args = p.parse_args()
img = (args.data/"train-images-idx3-ubyte").read_bytes()
lab = (args.data/"train-labels-idx1-ubyte").read_bytes()
assert struct.unpack(">4I",img[:16])==(2051,60000,28,28) and len(img)==47040016
assert struct.unpack(">2I",lab[:8])==(2049,60000) and len(lab)==60008
raw=np.frombuffer(img,"u1",offset=16).reshape(-1,28,28)[:,2:26,2:26]
if args.stride_three:
    samples=raw.reshape(-1,8,3,8,3)
    total=(samples[:,:,0,:,0].astype("u2")+samples[:,:,2,:,0]+samples[:,:,0,:,2]+samples[:,:,2,:,2])
    pool=(total+2)//4
    spatial, channels = 2, args.hidden
else:
    pool=(raw.reshape(-1,12,2,12,2).sum((2,4),dtype="u2")+2)//4
    spatial, channels = 3, 32
positions=spatial*spatial
patches=pool.reshape(-1,spatial,4,spatial,4).transpose(0,1,3,2,4).reshape(-1,positions,16)
x=torch.from_numpy(patches.astype("f4")) / 255
y=torch.from_numpy(np.frombuffer(lab,"u1",offset=8).astype("i8"))
torch.set_num_threads(1)
torch.manual_seed(4832)
torch.use_deterministic_algorithms(True)
order=torch.randperm(len(x))
train,val=order[:55000],order[55000:]
conv1,conv2,head=nn.Linear(16,16),nn.Linear(positions*16,channels),nn.Linear(channels,10)
layers=nn.ModuleList([conv1,conv2,head])
def forward(idx,source=None):
    inputs=x if source is None else source
    hidden=F.relu(conv2(conv1(inputs[idx]).flatten(1)))
    return head(hidden),hidden
teacher_logits=None
teacher_sha=None
if args.teacher:
    assert args.stride_three
    meta=json.loads((args.teacher/"calibration.json").read_text())
    teacher_blob=(args.teacher/"weights.raw").read_bytes()
    teacher_sha=hashlib.sha256(teacher_blob).hexdigest()
    assert teacher_sha==meta["model_sha256"] and meta["architecture"]=="stride_three_pair"
    assert meta["seed"]==4832 and meta["train_image_sha256"]==hashlib.sha256(img).hexdigest()
    params=torch.from_numpy(np.frombuffer(teacher_blob,"<f4").copy())
    ta,tb,tc=nn.Linear(16,16),nn.Linear(64,64),nn.Linear(64,10)
    with torch.no_grad():
        offset=0
        for layer in (ta,tb,tc):
            for tensor in (layer.weight,layer.bias):
                tensor.copy_(params[offset:offset+tensor.numel()].reshape_as(tensor))
                offset+=tensor.numel()
        assert offset==params.numel()
        teacher_logits=torch.empty((len(x),10))
        for idx in train.split(512):
            teacher_logits[idx]=tc(F.relu(tb(ta(x[idx]).flatten(1))))
augmented=[]
if args.augment:
    assert args.stride_three
    # Generate four repeatable sets from training images only. Validation and
    # the unmodified training branch use the original byte-rounded pool.
    generator=torch.Generator().manual_seed(91071)
    originals=torch.from_numpy(np.frombuffer(img,"u1",offset=16).copy().reshape(-1,1,28,28))
    for _ in range(4):
        view=torch.empty_like(x)
        for idx in train.split(512):
            n=len(idx)
            draws=torch.rand((n,4),generator=generator)
            angle=(draws[:,0]-.5)*.35
            scale=.90+.20*draws[:,1]
            theta=torch.empty((n,2,3))
            theta[:,0,0]=scale*angle.cos()
            theta[:,0,1]=-scale*angle.sin()
            theta[:,1,0]=scale*angle.sin()
            theta[:,1,1]=scale*angle.cos()
            theta[:,:,2]=(draws[:,2:]-.5)*.19
            grid=F.affine_grid(theta,(n,1,28,28),align_corners=False)
            sampled=F.grid_sample(originals[idx].float(),grid,align_corners=False).round().reshape(n,28,28)
            data=sampled[:,2:26,2:26].reshape(n,8,3,8,3)
            avg=(data[:,:,0,:,0]+data[:,:,2,:,0]+data[:,:,0,:,2]+data[:,:,2,:,2]+2).div(4,rounding_mode="floor")
            view[idx]=avg.reshape(n,2,4,2,4).permute(0,1,3,2,4).reshape(n,4,16)/255
        augmented.append(view)
opt=torch.optim.AdamW(layers.parameters(),lr=.003,weight_decay=.002)
best=-1
args.out.mkdir(parents=True,exist_ok=True)
epochs=80 if args.augment else 48
decay=(48,67) if args.augment else (24,38)
for epoch in range(epochs):
    if epoch in decay: opt.param_groups[0]["lr"] *= .4
    for idx in train[torch.randperm(len(train))].split(256):
        opt.zero_grad(set_to_none=True)
        view=int(torch.randint(8,(1,))) if augmented else 7
        logits,_=forward(idx,augmented[view] if view<4 else None)
        loss=F.cross_entropy(logits,y[idx])
        if teacher_logits is not None and view>=4:
            temperature=3
            soft=F.kl_div(F.log_softmax(logits/temperature,dim=1),
                          F.softmax(teacher_logits[idx]/temperature,dim=1),reduction="batchmean")
            loss=.4*loss+.6*temperature*temperature*soft
        loss.backward()
        opt.step()
    with torch.no_grad():
        correct=sum(int((forward(idx)[0].argmax(1)==y[idx]).sum()) for idx in val.split(1024))
        if correct>best:
            best=correct
            weights=np.concatenate([v.detach().numpy().ravel() for v in layers.parameters()]).astype("<f4").tobytes()
            (args.out/"weights.raw").write_bytes(weights)
            metadata=dict(model_sha256=hashlib.sha256(weights).hexdigest(),parameters=len(weights)//4,
                          architecture=("stride_three_pair" if args.stride_three else "linear_conv_pair"),activation_steps=[float(forward(train[:1024])[1].max())/255],
                          hidden_channels=channels,teacher_sha256=teacher_sha,augmented=args.augment,epoch=epoch+1,validation_correct=best,training=55000,validation=5000,seed=4832,
                          train_image_sha256=hashlib.sha256(img).hexdigest())
            (args.out/"calibration.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(epoch+1,correct,flush=True)
