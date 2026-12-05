import math
from collections import defaultdict

import numpy as np


def _index_grounds(per_grounds):
    return {vid: sorted(([int(g[0]), int(g[1]), int(g[2])] for g in grounds),
                        key=lambda g: g[1])
            for vid, grounds in per_grounds.items()}


def _find_segment(sorted_grounds, idx):
    hit = None
    for lab, s, e in sorted_grounds:
        if s > idx:
            break
        if s <= idx <= e:
            hit = [lab, s, e]
    return hit


def sl_score(pred_labels, true_labels, idxs, vids, pred_dists, gt_dists, per_grounds):
    indexed = _index_grounds(per_grounds)
    inst = defaultdict(list)                      
    for lp, lt, idx, vid, sh, sg in zip(pred_labels, true_labels, idxs, vids,
                                        pred_dists, gt_dists):
        if int(lt) == 0:
            continue
        seg = _find_segment(indexed.get(vid, []), int(idx))
        if seg is None:
            continue
        _, s, e = seg
        d = e - s + 1
        if d <= 0:
            continue
        score = 0.0 if int(lp) != int(lt) else math.exp(-abs(float(sh) - float(sg)) / d)
        inst[(vid, s, e)].append(score)

    pooled_sum = pooled_n = 0.0
    for scores in inst.values():
        pooled_sum += sum(scores)
        pooled_n += len(scores)
    return pooled_sum / pooled_n if pooled_n else 0.0


def el_score(per_props, per_grounds):
    scores = []                             
    for vid, grounds in per_grounds.items():
        props = per_props.get(vid, [])
        for g in grounds:
            if int(g[0]) < 1:                    
                continue
        
            best, best_inter = None, 0
            for p in sorted(props, key=lambda q: int(q[1])):
                if int(p[0]) != int(g[0]):
                    continue
                inter = min(int(p[2]), int(g[2])) - max(int(p[1]), int(g[1])) + 1
                if inter > 0 and inter >= best_inter:
                    best, best_inter = p, inter
            d = max(int(g[2]) - int(g[1]) + 1, 1)
            if best is None:
                scores.append((0.0, d))
            else:
                scores.append((math.exp(-abs(int(best[2]) - int(g[2])) / d), d))
    w_sum = sum(d for _, d in scores)
    return sum(sc * d for sc, d in scores) / w_sum if w_sum else 0.0


def weighted_f1(pred_labels, true_labels):
    y = np.asarray(true_labels, dtype=np.int64)
    yhat = np.asarray(pred_labels, dtype=np.int64)
    if y.size == 0:
        return 0.0
    labels = np.union1d(y, yhat)
    tp = np.array([np.sum((y == c) & (yhat == c)) for c in labels], dtype=np.float64)
    true_sum = np.array([np.sum(y == c) for c in labels], dtype=np.float64)
    pred_sum = np.array([np.sum(yhat == c) for c in labels], dtype=np.float64)
    denom = true_sum + pred_sum
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.average(f1, weights=true_sum)) if true_sum.sum() > 0 else 0.0


def frame_accuracy(pred_labels, true_labels):
    y = np.asarray(true_labels)
    return float((np.asarray(pred_labels) == y).mean()) if y.size else 0.0


def oad_metrics(pred_labels, true_labels, idxs, vids, pred_dists, gt_dists,
                per_props, per_grounds):
    return {
        'sl': sl_score(pred_labels, true_labels, idxs, vids, pred_dists, gt_dists,
                       per_grounds),
        'el': el_score(per_props, per_grounds),
        'wf1': weighted_f1(pred_labels, true_labels),
        'acc': frame_accuracy(pred_labels, true_labels),
        'n_frames': len(true_labels),
    }


def format_oad_metrics(res, title='OAD metrics'):
    return '\n'.join([
        f'=== {title} ===',
        f"  SL-Score   pooled (paper reading):            {res['sl']:.3f}",
        f"  EL-Score   length-weighted:                   {res['el']:.3f}",
        f"  F1         wF1:                               {res['wf1']:.3f}",
        f"  Accuracy   all frames (incl. background):     {res['acc']:.4f}",        f"  (scored frames: {res['n_frames']}; SL-Score from the regression head)",
    ])
