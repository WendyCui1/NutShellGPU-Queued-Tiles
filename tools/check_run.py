"""Validate the real output files after the timed process returns."""
import hashlib
import json
from pathlib import Path
import sys
import struct
ref,labels,prefix=map(Path,sys.argv[1:])
expected=json.loads(ref.read_text())
pred=Path(str(prefix)+'.classes').read_bytes()
logits=Path(str(prefix)+'.f32').read_bytes()
lab=labels.read_bytes()
assert len(pred)==10000 and len(logits)==10000*10*4 and len(lab)==10008
assert struct.unpack('>II',lab[:8])==(2049,10000)
assert hashlib.sha256(lab).hexdigest()==expected['label_sha256']
assert hashlib.sha256(logits).hexdigest()==expected['logits_sha256'], 'quantized reference logits differ'
assert hashlib.sha256(pred).hexdigest()==expected['classes_sha256']
assert all(i==max(range(10),key=row.__getitem__) for i,row in zip(pred,struct.iter_unpack('<10f',logits)))
correct=sum(a==b for a,b in zip(pred,lab[8:]))
assert correct==expected['correct'] and correct>9600
print(json.dumps(dict(status='PASS',images=len(pred),correct=correct,matching_logits=100000)))
