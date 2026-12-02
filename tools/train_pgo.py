"""Exercise the instrumented simulator on MNIST training examples, with independent reference checks."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

p=argparse.ArgumentParser()
p.add_argument("images",type=Path)
p.add_argument("labels",type=Path)
p.add_argument("--numpy-python",default="python3")
p.add_argument("--exe",default="./pgo-build/patch")
a=p.parse_args()
assert len(os.sched_getaffinity(0))==1
model=Path("model/stride-32-aug")
def slice_idx(src,dest,header,start):
    size=784 if len(header)==4 else 1
    with src.open("rb") as f:
        fmt=">"+len(header)*"I"
        assert f.read(struct.calcsize(fmt)) == struct.pack(fmt,*header)
        f.seek(start*size,1)
        data=f.read(10000*size)
        assert len(data)==10000*size
    dest.write_bytes(struct.pack(fmt,header[0],10000,*header[2:])+data)
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    for i in range(2):
        slice_idx(a.images,d/"images",(2051,60000,28,28),20000+i*10000)
        slice_idx(a.labels,d/"labels",(2049,60000),20000+i*10000)
        for mode in ("persist8","sum3"):
            ref=d/"reference.json"
            args=["--sum-bits","3"] if mode=="sum3" else []
            subprocess.run([a.numpy_python,"tools/linear_reference.py",model/"weights.raw",
                            model/"calibration.json",d/"images",d/"labels",ref,*args],check=True)
            for first,layout,streams in ((160,"wave32",4),(160,"wave64",4),(160,"wave128",4),(160,"quad",2),(160,"saturate",2),(160,"pipeline",2),(704,"pipeline",1),(704,None,1)):
                env=dict(os.environ,NUT_BORROW_BATCHES="7",NUT_BORROW_RESERVE="2",
                         NUT_LOCAL_CHUNK="320",NUT_READER_HEADER="1",NUT_READER_OPEN="late",
                         NUT_SLOT_SHIFT="2048",NUT_SHORT_MATRIX="1",NUT_VECTOR_PACK="1",
                         NUT_FIRST_ROWS=str(first),NUT_CENTER_LOAD="1",NUT_POOL_STREAMS=str(streams))
                if layout=="quad" or (layout and layout.startswith("wave")):
                    env["NUT_POOL_STORE"]=str({"wave32":2,"wave64":3,"wave128":4}.get(layout,1))
                    if i==1 and layout=="quad" and mode=="persist8": env["NUT_POOL_PROJECT"]="64"
                    if i==1: env.update(NUT_DRAIN_ROWS="160",NUT_DRAIN_THRESHOLD="1536",NUT_LOCAL_BUDGET="2192")
                if layout:
                    env["NUT_SCORE_LAYOUT"]=layout
                subprocess.run([a.exe,model/"weights.raw",model/"calibration.json",
                                d/"images",d/"scores","704","704",mode,"4"],
                               env=env,check=True,stdout=subprocess.DEVNULL)
                subprocess.run(["python3","tools/check_run.py",ref,d/"labels",d/"scores"],check=True)
                if first==160 and mode=="persist8":
                    timed=dict(env,NUT_FORMAL_REFERENCE=str(d/"scores"),NUT_FORMAL_SMOKE="1")
                    if layout=="quad" and i==1: timed["NUT_RESIDENT_WEIGHTS"]="1"
                    subprocess.run([a.exe,model/"weights.raw",model/"calibration.json",
                                    d/"images",d/"warm","704","704",mode,"4"],env=timed,check=True)
print("PASS two disjoint 10000-image training slices, complete profiles including both matrix schedules")
