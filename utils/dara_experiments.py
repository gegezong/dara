"""Controls for diagnostics; no use of semantic labels during threshold matching."""
import math

def match_count(evaluate, target, max_steps=24, tolerance=.001):
    """Monotone absolute threshold; closest count, ties prefer lower threshold.

    Target is scene-pooled association COUNT before support filtering. A scalar
    cutoff cannot split equal weights, so always report residual mismatch.
    """
    if target<0: raise ValueError('Negative target count')
    history=[]
    def probe(t):
        count=int(evaluate(t));history.append(dict(threshold=t,count=count));return count
    lo,hi=0.,1.;nlo,nhi=probe(lo),probe(hi)
    if not nhi<=target<=nlo: raise ValueError('Unreachable target count')
    for _ in range(max_steps):
        best=min(history,key=lambda r:(abs(r['count']-target),r['threshold']))
        if abs(best['count']-target)<=tolerance*max(target,1): break
        mid=(lo+hi)/2;count=probe(mid)
        if count>target:lo=mid
        else:hi=mid
    best=min(history,key=lambda r:(abs(r['count']-target),r['threshold']))
    return dict(**best,target=target,relative_mismatch=abs(best['count']-target)/max(target,1),
                tolerance=tolerance,history=history,unit='scene-pooled associations before support filtering',
                used_semantic_labels=False)

def evaluation_names(available, requested=None, smoke_views=None):
    if requested and smoke_views: raise ValueError('Specify explicit views OR smoke count')
    names=list(requested) if requested else sorted(available)[:smoke_views] if smoke_views else list(available)
    if not names or len(set(names))!=len(names) or any(n not in available for n in names):
        raise ValueError('Empty, duplicate or unknown evaluation views')
    return names
