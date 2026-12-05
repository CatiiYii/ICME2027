import utils
from utils import ap, f1, aggregate_mapa

IOU_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
NUM_2DAP = 20                  
POOL_OFFSET = 10 ** 8          


def pool_videos(per_video):
    out = []
    for vid in sorted(per_video):
        base = int(vid) * POOL_OFFSET
        for seg in per_video[vid]:
            seg = list(seg)
            seg[1] = seg[1] + base
            seg[2] = seg[2] + base
            out.append(seg)
    return out


def detection_metrics(proposals, grounds, num_class, thresholds=IOU_THRESHOLDS):
    num_class = int(num_class)
    utils.number_label = max(int(utils.number_label), num_class)

    lst = [list(p) for p in proposals]          
    ground = [list(g) for g in grounds]
    lst_a = aggregate_mapa(lst, num_class)
    ground_a = aggregate_mapa(ground, num_class)
    have = len(lst) > 0 and len(ground) > 0

    f1_list, ap_list, mapa_list = [], [], []
    for th in thresholds:
        ap_list.append(ap(lst, th, ground) if have else 0.0)
        mapa_list.append(sum(ap(lst_a[c], th, ground_a[c])
                             for c in range(1, num_class)) / (num_class - 1))
        f1_list.append(f1(lst, th, ground)[0])

    dap = (sum(ap(lst, (r + 1) * 0.05, ground) for r in range(NUM_2DAP)) / NUM_2DAP
           if have else 0.0)
    return {'thresholds': list(thresholds), 'f1': f1_list, 'ap': ap_list,
            'mapa': mapa_list, '2dap': dap,
            'n_proposals': len(lst), 'n_grounds': len(ground)}


def format_detection_metrics(res, title='PKU-MMD metrics'):
    lines = [f'=== {title} ===',
             f"  proposals: {res['n_proposals']}   ground-truth actions: {res['n_grounds']}",
             '   IoU       F1       AP     mAPa']
    for th, f, a, m in zip(res['thresholds'], res['f1'], res['ap'], res['mapa']):
        lines.append(f'   {th:.1f}    {f:.3f}    {a:.3f}    {m:.3f}')
    lines.append(f"  2D-AP:  {res['2dap']:.3f}   "
                 f"(mean AP over IoU 0.05, 0.10, ..., 1.00; {NUM_2DAP} values)")
    return '\n'.join(lines)
