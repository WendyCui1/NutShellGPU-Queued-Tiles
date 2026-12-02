"""Check image order, actual pixel dependence and strict IDX size."""
import json, pathlib,subprocess,sys,tempfile
exe,model,meta,image=map(pathlib.Path,sys.argv[1:5])
img=image.read_bytes()
stride=392 if any(arg in ('offline4','queuepacked4') for arg in sys.argv[5:]) else 784
assert len(img)==16+10000*stride
with tempfile.TemporaryDirectory() as temp:
    d=pathlib.Path(temp)
    def infer(name,path,ok=True):
        prefix=d/name
        p=subprocess.run([exe.resolve(),model,meta,path,prefix,*sys.argv[5:]],capture_output=True)
        assert (p.returncode==0)==ok,(p.stderr,p.returncode)
        return prefix
    def read(p,s): return pathlib.Path(str(p)+s).read_bytes()
    ref=infer('normal',image)
    reverse=d/'reverse.idx'
    reverse.write_bytes(img[:16]+b''.join(img[16+i*stride:16+(i+1)*stride] for i in reversed(range(10000))))
    r=infer('rev',reverse)
    assert read(r,'.classes')==read(ref,'.classes')[::-1]
    logits=read(ref,'.f32')
    assert read(r,'.f32')==b''.join(logits[i*40:i*40+40] for i in reversed(range(10000)))
    altered=d/'altered.idx'
    altered.write_bytes(img[:16]+bytes(32*stride)+img[16+32*stride:])
    changed=infer('zero32',altered)
    new_logits=read(changed,'.f32')
    assert new_logits[:32*40]==new_logits[:40]*32 and new_logits[:32*40]!=logits[:32*40]
    assert new_logits[32*40:]==logits[32*40:] and read(changed,'.classes')[32:]==read(ref,'.classes')[32:]
    for name,content in [('short',img[:-1]),('trailing',img+b'x'),('wrong-header',bytes(16)+img[16:])]:
        path=d/(name+'.idx');path.write_bytes(content);infer(name,path,False)
    print(json.dumps(dict(status='PASS',reversed_images=10000,reversed_logits=100000,rejected_invalid=3,altered_images=32)))
