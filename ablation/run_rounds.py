import os,subprocess,json,time
from pathlib import Path
p=Path(__file__).resolve().parent
base=p.parent
data=Path(os.environ['MNIST_DIR']).resolve()
model=base/'model/stride-32-aug'
reference=Path(os.environ['NUT_ABLATION_REFERENCE']).resolve()
(p/'results').mkdir(exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('NUT_')}
params={'IO_CPU':int(os.environ.get('READER_CPU','76')),'FIRST_ROWS':47,'FIRST_LOCAL':225,'POOL_STREAMS':4,'POOL_STORE':4,'SCORE_LAYOUT':'quad','BORROW_BATCHES':6,'BORROW_RESERVE':2,'LOCAL_CHUNK':512,'READER_HEADER':1,'READER_OPEN':'late','SHORT_MATRIX':1,'VECTOR_PACK':1,'CENTER_LOAD':1,'SLOT_SHIFT':2048,'PRIVATE_SHIFT':2048}
for k,v in params.items():env['NUT_'+k]=str(v)
def run(stage,round_,warm=12,runs=48):
 name=f'{round_}-{stage}';out=p/'results'/name
 if stage in ['T5','T6']:
  e=env.copy();e['NUT_TRAINING_PILOT']='1';e['NUT_FORMAL_REFERENCE']=str(reference)
  exe=p/'build/pipeline' if stage=='T5' else Path(os.environ.get('NUT_PGO_EXECUTABLE',str(base/'build-pgo/patch'))).resolve()
  cmd=['taskset','-c',os.environ.get('COMPUTE_CPU','118'),str(exe),str(model/'weights.raw'),str(model/'calibration.json'),str(data/'t10k-images-idx3-ubyte'),str(out),'1024','2048','persist8','4']
  cwd=base
 else:
  exe={'T0':'teacher','T1':'scalar','T2':'scalar','T3':'noamx','T4':'native'}[stage]
  cmd=['taskset','-c',os.environ.get('COMPUTE_CPU','118'),str(p/'build'/exe),str(model/'weights.raw'),str(data/'t10k-images-idx3-ubyte'),str(data/'t10k-labels-idx1-ubyte'),str(reference)+'.f32',str(out)+'.csv',str(warm),str(runs),stage]
  e={k:v for k,v in env.items() if not k.startswith('NUT_')};cwd=p
 with (p/'results'/f'{name}.log').open('w') as f:subprocess.run(cmd,cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',name,flush=True)
# Preflight each new variant before any reported round.
for stage in ['T1','T2','T3','T4']:run(stage,'preflight',0,1)
for r in range(3):
 stages=['T0','T1','T2','T3','T4','T5','T6'];order=stages[r:]+stages[:r]
 for stage in order:run(stage,r+1)
(p/'results/COMPLETE').write_text('All stages and rounds completed with exact output checks.\n')
