"""Validate spatial convolution composition and generate independent quantized logits."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
for name in ("model","meta","images","labels","output"): p.add_argument(name,type=Path)
q=p.add_mutually_exclusive_group()
q.add_argument("--input-q4",action="store_true")
q.add_argument("--pooled-q4",action="store_true")
q.add_argument("--codes-q4",action="store_true")
q.add_argument("--mean-pair8",action="store_true")
q.add_argument("--avg-q4",action="store_true")
q.add_argument("--sum-bits",type=int,choices=(1,2,3,4),help="average quantized pixels in code space; fold scale into weights")
p.add_argument("--pool-policy",choices=("full","omit-top","omit-ends","top-pair","diagonal","alternating","outer-pair","mid-all","mid-even","mid-odd","mid-edges","mid-four","trim-outer"),default="full")
p.add_argument("--validation",action="store_true",help="evaluate the last 5,000 official training images only")
a=p.parse_args()
sha=lambda data: hashlib.sha256(data).hexdigest()
raw=a.model.read_bytes()
meta=json.loads(a.meta.read_text())
assert sha(raw)==meta["model_sha256"] and meta["architecture"] in ("linear_conv_pair","stride_three_pair")
compact=meta["architecture"]=="stride_three_pair"
side=2 if compact else 3
pos_count=side*side
channels=meta.get("hidden_channels",64 if compact else 32)
assert channels in (32,48,64)
depth=pos_count*16
params=np.frombuffer(raw,"<f4")
w1,b1=params[:256].reshape(16,16),params[256:272]
offset=272+depth*channels
w2,b2=params[272:offset].reshape(channels,pos_count,16),params[offset:offset+channels]
offset+=channels
head,head_bias=params[offset:offset+10*channels].reshape(10,channels),params[offset+10*channels:]
assert len(head_bias)==10
# Use explicit reduction order for reproducible binary32 model export.
combined=np.zeros((channels,pos_count,16),np.float32)
bias=b2.copy()
for pos in range(pos_count):
    for ch in range(16):
        combined[:,pos]+=w2[:,pos,ch,None]*w1[ch,None,:]
        bias+=w2[:,pos,ch]*b1[ch]
img=a.images.read_bytes()
count=60000 if a.validation else 10000
assert struct.unpack(">4I",img[:16])==(2051,count,28,28) and len(img)==16+count*784
unpooled=np.frombuffer(img,"u1",offset=16).reshape(-1,28,28)[:,2:26,2:26]
if a.validation:
    unpooled=unpooled[55000:]
if a.sum_bits:
    assert compact
    unpooled=unpooled>>(8-a.sum_bits)
if a.input_q4:
    unpooled=(unpooled>>4)*np.uint8(17)
if compact:
    blocks=unpooled.reshape(-1,8,3,8,3)
    total=sum(blocks[:,:,r,:,c].astype("u2") for r,c in ((0,0),(0,2),(2,0),(2,2)))
    pooled=total if a.sum_bits else (total+2)//4
else:
    pooled=(unpooled.reshape(-1,12,2,12,2).sum((2,4),dtype="u2")+2)//4
if a.pool_policy!="full":
    if not compact or any((a.sum_bits,a.input_q4,a.pooled_q4,a.codes_q4,a.avg_q4)):
        p.error("pool-policy requires the compact UINT8 model")
    if a.pool_policy=="omit-top":
        pooled[:,0]=0
    elif a.pool_policy=="omit-ends":
        pooled[:,[0,7]]=0
    else:
        top=(blocks[:,:,0,:,0].astype("u2")+blocks[:,:,0,:,2]+1)//2
        bottom=(blocks[:,:,2,:,0].astype("u2")+blocks[:,:,2,:,2]+1)//2
        if a.pool_policy.startswith("mid-"):
            mid=(blocks[:,:,1,:,0].astype("u2")+blocks[:,:,1,:,2]+1)//2
            keep={"mid-all":list(range(8)),"mid-even":[0,2,4,6],"mid-odd":[1,3,5,7],
                  "mid-edges":[0,7],"mid-four":[0,1,6,7]}[a.pool_policy]
            pooled[:,keep]=mid[:,keep]
        elif a.pool_policy=="trim-outer":
            pooled[:,0]=(blocks[:,0,2,:,0].astype("u2")+blocks[:,0,2,:,2]+2)//4
            pooled[:,7]=(blocks[:,7,0,:,0].astype("u2")+blocks[:,7,0,:,2]+2)//4
        elif a.pool_policy=="top-pair": pooled=top
        elif a.pool_policy=="diagonal": pooled=(blocks[:,:,0,:,0].astype("u2")+blocks[:,:,2,:,2]+1)//2
        elif a.pool_policy=="alternating":
            pooled=top.copy()
            pooled[:,1::2]=bottom[:,1::2]
        else:
            pooled[:,0]=top[:,0]
            pooled[:,7]=bottom[:,7]
if a.mean_pair8:
    assert compact
    vertical=(blocks[:,:,0].astype("u2")+blocks[:,:,2].astype("u2")+1)//2
    pooled=(vertical[:,:,:,0]+vertical[:,:,:,2]+1)//2
elif a.avg_q4:
    assert compact
    vertical=(blocks[:,:,0].astype("u2")+blocks[:,:,2].astype("u2")+1)//2
    pooled=(vertical[:,:,:,0]+vertical[:,:,:,2]+1)//32
elif a.pooled_q4 or a.codes_q4:
    pooled=pooled//16
    if a.pooled_q4:
        pooled*=17
patch=pooled.reshape(-1,side,4,side,4).transpose(0,1,3,2,4).reshape(-1,pos_count,16)
# Check the algebra independently with the original unmerged floating model.
input_scale=1/(4*((1<<a.sum_bits)-1)) if a.sum_bits else (17 if a.codes_q4 or a.avg_q4 else 1)/255
t=patch[:64].astype("f8")*input_scale
h=((t@w1.T+b1).reshape(64,depth)@w2.reshape(channels,depth).T)+b2
h_fold=t.reshape(64,depth)@combined.reshape(channels,depth).T+bias
error=float(np.max(np.abs(h_fold-h)))
assert np.allclose(h_fold,h,atol=0.0001,rtol=0.0001)
x=patch.reshape(-1,depth).astype(np.int32)
prev=np.float32(input_scale)
for w,b,act in ((combined.reshape(channels,depth),bias,np.float32(meta["activation_steps"][0])),(head,head_bias,np.float32(1))):
    scales=np.max(np.abs(w),axis=1)/np.float32(127)
    scales[scales==0]=1
    qw=np.rint(w/scales[:,None]).astype(np.int32)
    x=(x@qw.T).astype(np.float32)*(prev*scales/act)+b/act
    if w.shape[0]==channels: x=np.rint(x).clip(0,255).astype(np.int32)
    prev=act
labels=a.labels.read_bytes()
assert struct.unpack(">II",labels[:8])==(2049,count) and len(labels)==count+8 and np.isfinite(x).all()
truth=np.frombuffer(labels,"u1",offset=8)
if a.validation: truth=truth[55000:]
pred=x.argmax(1).astype("u1")
report=dict(logits_sha256=sha(x.astype("<f4").tobytes()),classes_sha256=sha(pred.tobytes()),
            label_sha256=sha(labels),model_sha256=sha(raw),images=len(pred),correct=int(sum(pred==truth)),
            folding_max_abs_error_64=error)
a.output.write_text(json.dumps(report,indent=2)+"\n")
print(report)
