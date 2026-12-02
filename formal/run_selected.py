"""Freeze a training-selected configuration and measure one test group."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
for arg in ("selection","executable","dataset","output"):
    parser.add_argument(arg,type=Path)
parser.add_argument("--mode",choices=("quad","waves","descriptors","feed"),default="quad")
args=parser.parse_args()
shape=json.loads(args.selection.read_text())["shape"]
b,local,borrows,first,banks,reserve,cpu,reader,first_local,shift,local_shift,short,group,streams,quad,store=shape[:16]
assert banks==0 and short==1 and quad==1 and cpu!=reader
env={k:v for k,v in os.environ.items() if not k.startswith("NUT_")}
params=dict(IO_CPU=reader,FIRST_ROWS=first,FIRST_LOCAL=first_local,POOL_STREAMS=streams,
            POOL_STORE=store,SCORE_LAYOUT="quad",BORROW_BATCHES=borrows,BORROW_RESERVE=reserve,
            LOCAL_CHUNK=local,READER_HEADER=1,READER_OPEN="late",SHORT_MATRIX=1,VECTOR_PACK=1,
            CENTER_LOAD=1,SLOT_SHIFT=shift,PRIVATE_SHIFT=local_shift)
if args.mode=="feed" and shape[16]:
    params["POOL_PROJECT"]=shape[16]
if args.mode=="waves" and shape[16]:
    params["SCORE_LAYOUT"]=f"wave{shape[16]}"
if args.mode=="descriptors":
    if shape[16]:
        params["FRONT_STREAM"]=1
    if shape[17]:
        params["LOCAL_OPEN"]=1
env.update({"NUT_"+k:str(v) for k,v in params.items()})
subprocess.run(["taskset","-c",str(cpu),"bash","formal/measure_candidate.sh",args.executable.resolve(),
                args.dataset,args.output,str(group),str(b),"4"],env=env,check=True)
