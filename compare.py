"""Run the PHercParis4 comparison on CPU. No writes or credentials."""
import requests
import numpy as np
import xml.etree.ElementTree as ET
import cv2
from restore import length, restore, valid
from checks import must_reject, tests

if not __debug__:
    raise RuntimeError("Enable Python assertions for this experiment")

tests()
base='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
segments=['20260623143441-w038-045','20260701183126-w038-045']
def inventory(segment):
    folder='PHercParis4/segments/'+segment+'/mesh/'
    reply=requests.get(base,params={'list-type':2,'prefix':folder,'max-keys':250},timeout=20)
    reply.raise_for_status()
    page=ET.fromstring(reply.content)
    assert page.findtext('{*}IsTruncated')=='false'
    return {e.findtext('{*}Key')[len(folder):]:int(e.findtext('{*}Size')) for e in page.findall('{*}Contents')}

norm='intermediate/tifxyz_normalized/'
flat='intermediate/tifxyz_flattened/'
def mesh(sid, sub):
    folder='PHercParis4/segments/'+sid+'/mesh/'+sub
    files=inventory(sid)
    assert sub+'mask.tif' not in files, 'Mask present. Skip instead of guessing.'
    if sub+'meta.json' in files:
        info=requests.get(base+folder+'meta.json', timeout=20).json()
        print(sid,sub,{k:info.get(k) for k in ['scale','width','height','volume']})
    a=[]
    for dim in 'xyz':
        key=sub+dim+'.tif'
        assert files[key]<100_000_000
        r=requests.get(base+folder+dim+'.tif',timeout=50)
        r.raise_for_status()
        assert len(r.content)==files[key]
        im=cv2.imdecode(np.frombuffer(r.content,np.uint8),cv2.IMREAD_UNCHANGED)
        assert im is not None and im.dtype==np.float32 and im.ndim==2
        a.append(im)
    return np.stack(a,axis=-1)

J=mesh(segments[0],norm)
F=mesh(segments[0],flat)
Y=mesh(segments[1],norm)

src=F[-2:0:-1,-2:0:-1]
good=valid(J)
both=good&valid(src)
print('overlap',both.sum(),good.sum(),np.percentile(length(J[both]-src[both]),[50,95,99,100]))
miss=(~good)&valid(src)
interior=miss.copy()
interior[:,[0,-1]]=False
interior[:,1:-1]&=good[:,:-2]&good[:,2:]
print('missing, single, columns',miss.sum(),interior.sum(),(interior.sum(0)>=100).sum(),interior.sum(0).max())
print('total on frequent columns',interior[:,interior.sum(0)>=100].sum())

def score(original, ref, output, take):
    rr, cc = np.where(take)
    assert len(rr) and np.array_equal(original[~take].view(np.uint32),output[~take].view(np.uint32))
    linear=(original[rr,cc-1]+original[rr,cc+1])/2
    truth=ref[take]
    print('changed, columns, existing modified', take.sum(),take.any(0).sum(),(valid(original)&take).sum())
    for label, method in [('midpoint',linear), ('source',output[take])]:
        d=length(method-truth)
        print(label,'mean, median, p95, max',float(d.mean()),np.percentile(d,[50,95,100]))

def support4(v):
    # valid output of an interior four-corner resampler, before outer-edge handling
    return v[1:,1:]&v[1:,:-1]&v[:-1,1:]&v[:-1,:-1]

fixed, added = restore(J,F)
print('June interior missing, rejected',interior.sum(),interior.sum()-added.sum())
print('June vs source only (not ground truth)')
score(J,src,fixed,added)
print('new interior quads, implied 4x pixels',(support4(valid(fixed))&~support4(good)).sum(),(support4(valid(fixed))&~support4(good)).sum()*16)
print('July isolated horizontal gaps per column, max',((~valid(Y)[:,1:-1])&valid(Y)[:,:-2]&valid(Y)[:,2:]).sum(0).max())
held=J.copy()
cols=np.flatnonzero(added.any(0))-7
held[:,cols]=-1
hfix,hset=restore(held,F)
print('June offset-column holdout against original normalized data')
assert np.array_equal(held[~hset],hfix[~hset])
held_eval=held.copy()
held_eval[hset&good]=hfix[hset&good]
score(held,J,held_eval,hset & good)
print('requested holdout, abstentions',good[:,cols].sum(),good[:,cols].sum()-(hset&good).sum())

public_grid=mesh(segments[0],'20260623143441-on-20260411134726-2.4um.tifxyz/')
published=valid(public_grid)
del public_grid

must_reject(J,F[::-1])
must_reject(Y,F)
assert not restore(fixed,F)[1].any()
assert np.array_equal(J[good].view('u4'),fixed[good].view('u4'))
print('real wrong-orientation, wrong-generation, idempotence, unchanged checks passed')

def clamp4(v):
    q = support4(np.pad(v, 1, mode='edge'))
    return q.repeat(4,0).repeat(4,1)[2:-2,2:-2]

before_c, after_c = clamp4(good),clamp4(valid(fixed))
print('edge-clamped mask mismatches',np.count_nonzero(before_c != published))
print('counts baseline, proposed, recovered, lost',before_c.sum(),after_c.sum(),(after_c&~published).sum(),(published&~after_c).sum())
print('raw valid bytes identical', np.array_equal(J[good].view('u4'),fixed[good].view('u4')))
print('Versions',np.__version__,cv2.__version__,requests.__version__)
assert np.array_equal(before_c,published)
assert not (before_c & ~after_c).any()
assert (added.sum(),(hset & good).sum(), (after_c & ~published).sum()) == (17527,20475,578144)
print('PHercParis4 baseline and recovery counts verified')
