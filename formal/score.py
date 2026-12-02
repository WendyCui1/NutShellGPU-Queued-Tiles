import csv
import json
from pathlib import Path
from statistics import median
import sys

out=Path(sys.argv[1])
process=json.loads((out/"process.json").read_text())
assert process["warmup"]==100 and process["measured"]==10000
assert process["verified"]==process["launches"]==10100 and process["contexts"]==1
check=json.loads((out/"correctness.json").read_text())
assert check==dict(status="PASS", images=10000, correct=9652, matching_logits=100000)
with (out/"official.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==10000
times=[]
for n,row in enumerate(rows,1):
    r={k:int(v) for k,v in row.items()}
    assert r["request"]==n and r["elapsed_ns"]>0
    assert r["compute_read_bytes"]+r["reader_read_bytes"]==r["pixel_bytes"]==7840000
    assert r["matching_classes"]==10000 and r["matching_logits"]==100000
    times.append(r["elapsed_ns"])
times.sort()
result=dict(backend=process["backend"],images_per_request=10000,correct=9652,accuracy_percent=96.52,
            formal_requests=len(times),selected=1000,fastest_1000_sum_ns=sum(times[:1000]),
            score_ms=sum(times[:1000])/1000/1e6,median_ms=median(times)/1e6,
            minimum_ms=times[0]/1e6,maximum_ms=times[-1]/1e6)
(out/"score.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
