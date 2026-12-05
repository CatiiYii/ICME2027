import argparse
import ast
import copy
import json
import os
import re
import sys
from collections import deque

import numpy as np

from earliness_pku import IOU_THRESHOLDS, detection_metrics


DEFAULTS = {
    'step2': {'min_len': 5, 'input_conf': 0.5},
    'step3': {'max_gap': 20},
    'step4a': {'interruption_len': 60, 'adj_gap': 40, 'margin': 0.0},
    'step4b': {'max_segments': 2, 'interruption_len': 70, 'adj_gap': 30, 'margin': 0.5},
}


def make_params(overrides=None):
    params = copy.deepcopy(DEFAULTS)
    for step, values in (overrides or {}).items():
        params[step].update(values)
    return params


def _read_named_list(content, name):
    match = re.search(rf"{re.escape(name)}:\s*(\[\[.*?\]\])", content, re.DOTALL)
    if match is None:
        return []
    text = match.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


def _normalize_proposals(proposals):
    out = []
    for p in proposals:
        if len(p) < 4:
            continue
        label, start, end, conf = p[:4]
        if int(end) < int(start):
            continue
        out.append([int(label), int(start), int(end), float(conf)])
    return sorted(out, key=lambda s: (s[1], s[2]))


def _normalize_grounds(grounds):
    out = []
    for g in grounds:
        if len(g) < 3:
            continue
        label, start, end = g[:3]
        if int(end) < int(start):
            continue
        out.append([int(label), int(start), int(end)])
    return sorted(out, key=lambda s: (s[1], s[2]))


def read_eval_file(path):
    with open(path, 'r', encoding='utf-8') as fh:
        content = fh.read()
    return (_normalize_proposals(_read_named_list(content, 'proposals')),
            _normalize_grounds(_read_named_list(content, 'grounds')))


def read_per_video(path):
    with open(path, 'r', encoding='utf-8') as fh:
        content = fh.read()
    match = re.search(r"per_video_start\s*(\{.*\})\s*per_video_end", content, re.DOTALL)
    if match is None:
        return None
    try:
        data = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        return None
    return {int(vid): {'proposals': _normalize_proposals((blk or {}).get('proposals', [])),
                       'grounds': _normalize_grounds((blk or {}).get('grounds', []))}
            for vid, blk in data.items()}


def read_run_config(eval_path):
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(eval_path)), 'config.yaml')
    if not os.path.isfile(cfg_path):
        return None
    import yaml
    with open(cfg_path, 'r', encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def segment_length(seg):
    return int(seg[2]) - int(seg[1]) + 1


def temporal_gap(left, right):
    return int(right[1]) - int(left[2]) - 1


def remove_background(proposals, background=0):
    return [list(p) for p in proposals if int(p[0]) != background]


def filter_segments(proposals, min_len, input_conf):
    return [list(p) for p in proposals
            if segment_length(p) >= min_len and float(p[3]) >= input_conf]


def merge_adjacent(proposals, max_gap, max_reach=None):
    if not proposals:
        return []
    ordered = sorted([list(p) for p in proposals], key=lambda x: x[1])
    cur = ordered[0]
    out = []
    for nxt in ordered[1:]:
        gap = nxt[1] - cur[2]
        reach_ok = max_reach is None or gap <= max_reach
        if cur[0] == nxt[0] and gap <= max_gap and reach_ok:
            cur[2] = max(cur[2], nxt[2])
            cur[3] = max(cur[3], nxt[3])
        else:
            out.append(cur)
            cur = nxt
    out.append(cur)
    return out


def merge_one_interruption(proposals, interruption_len, adj_gap, margin, max_reach=None):
    if not proposals:
        return []
    data = sorted([list(p) for p in proposals], key=lambda x: (x[1], x[2]))
    changed = True
    while changed and len(data) >= 3:
        changed = False
        out = []
        i = 0
        while i < len(data):
            if i + 2 >= len(data):
                out.extend(data[i:])
                break
            l, m, r = data[i], data[i + 1], data[i + 2]
            lg = temporal_gap(l, m)
            rg = temporal_gap(m, r)
            conf_lr = max(float(l[3]), float(r[3]))
            ok_reach = max_reach is None or (r[1] - l[2]) <= max_reach
            can = (l[0] == r[0]
                   and m[0] != l[0]
                   and segment_length(m) <= interruption_len
                   and 0 <= lg <= adj_gap
                   and 0 <= rg <= adj_gap
                   and float(m[3]) <= conf_lr + margin
                   and ok_reach)
            if can:
                out.append([l[0], l[1], r[2], conf_lr])
                i += 3
                changed = True
            else:
                out.append(l)
                i += 1
        data = out
    return data


def merge_short_interruptions(proposals, max_segments, interruption_len, adj_gap, margin,
                              max_reach=None):
    if not proposals:
        return []
    data = sorted([list(p) for p in proposals], key=lambda x: (x[1], x[2]))
    changed = True
    while changed and len(data) >= 3:
        changed = False
        out = []
        i = 0
        while i < len(data):
            left = data[i]
            chosen = None
            limit = min(len(data) - 1, i + max_segments + 1)
            for j in range(i + 2, limit + 1):
                right = data[j]
                if left[0] != right[0]:
                    continue
                if max_reach is not None and (right[1] - left[2]) > max_reach:
                    continue
                middle = data[i + 1:j]
                if any(s[0] == left[0] for s in middle):
                    continue
                chain = [left] + middle + [right]
                if any(temporal_gap(a, b) < 0 or temporal_gap(a, b) > adj_gap
                       for a, b in zip(chain, chain[1:])):
                    continue
                if middle[-1][2] - middle[0][1] + 1 > interruption_len:
                    continue
                if max(s[3] for s in middle) > max(float(left[3]), float(right[3])) + margin:
                    continue
                chosen = j
                break
            if chosen is None:
                out.append(left)
                i += 1
            else:
                right = data[chosen]
                out.append([left[0], left[1], right[2], max(float(left[3]), float(right[3]))])
                i = chosen + 1
                changed = True
        data = out
    return data


def refine(proposals, params=None, max_reach=None, return_stages=False):
    p = params or DEFAULTS
    s1 = remove_background(proposals)
    s2 = filter_segments(s1, p['step2']['min_len'], p['step2']['input_conf'])
    s3 = merge_adjacent(s2, p['step3']['max_gap'], max_reach=max_reach)
    a, b = p['step4a'], p['step4b']
    s4a = merge_one_interruption(s3, a['interruption_len'], a['adj_gap'], a['margin'],
                                 max_reach=max_reach)
    s4b = merge_short_interruptions(s4a, b['max_segments'], b['interruption_len'],
                                    b['adj_gap'], b['margin'], max_reach=max_reach)
    return [s1, s2, s3, s4a, s4b] if return_stages else s4b


KEEP_BACK = 160


def runs_to_segments(frames, background=0):
    frames = list(frames)
    segs = []
    i, n = 0, len(frames)
    while i < n:
        t, lab, conf = frames[i]
        if lab == background:
            i += 1
            continue
        j, confs = i + 1, [conf]
        while j < n and frames[j][1] == lab and frames[j][0] == frames[j - 1][0] + 1:
            confs.append(frames[j][2])
            j += 1
        segs.append([int(lab), int(t), int(frames[j - 1][0]), float(np.mean(confs))])
        i = j
    return segs


def proposals_to_frames(proposals, n):
    lab = np.zeros(n, dtype=np.int64)
    conf = np.zeros(n, dtype=np.float64)
    for p in sorted(proposals, key=lambda s: float(s[3])):
        a, b = int(p[1]), min(int(p[2]), n - 1)
        if b >= a:
            lab[a:b + 1] = int(p[0])
            conf[a:b + 1] = float(p[3])
    return [(t, int(lab[t]), float(conf[t])) for t in range(n)]


class OnlineCorrector:

    def __init__(self, X, params=None, background=0):
        self.X = int(X)
        self.params = copy.deepcopy(params or DEFAULTS)
        self._refine_params = copy.deepcopy(self.params)
        self._refine_params['step2'] = {'min_len': 1, 'input_conf': 0.0}
        self.background = background
        self.buf = deque()
        self.final = {}
        self.t = -1
        self.ended = False

    def _label_at(self, f):
        segs = runs_to_segments(self.buf, self.background)
        s2 = self.params['step2']
        segs = [s for s in segs
                if s[3] >= s2['input_conf']
                and ((s[2] == self.t and not self.ended) or segment_length(s) >= s2['min_len'])]
        for s in refine(segs, self._refine_params, max_reach=self.X):
            if s[1] <= f <= s[2]:
                return int(s[0]), float(s[3])
        return self.background, 0.0

    def push(self, t, pred, conf):
        self.t = t
        if self.X == 0:
            self.final[t] = (int(pred), float(conf))
            return (t,) + self.final[t]
        self.buf.append((int(t), int(pred), float(conf)))
        while self.buf and self.buf[0][0] < t - self.X - KEEP_BACK:
            self.buf.popleft()
        f = t - self.X
        if f < 0:
            return None
        self.final[f] = self._label_at(f)
        return (f,) + self.final[f]

    def flush(self):
        self.ended = True
        out = []
        for f in range(max(0, self.t - self.X + 1), self.t + 1):
            self.final[f] = self._label_at(f)
            out.append((f,) + self.final[f])
        return out

    def segments(self):
        frames = [(f,) + self.final[f] for f in sorted(self.final)]
        return runs_to_segments(frames, self.background)


def correct_video(proposals, X, params=None):
    n = max(int(p[2]) for p in proposals) + 1 if proposals else 0
    if X is None:
        segs = refine(proposals, params)
        labels = {}
        for lab, s, e, c in segs:
            for f in range(int(s), int(e) + 1):
                labels[f] = (int(lab), float(c))
        return segs, labels
    frames = proposals_to_frames(proposals, n)
    if int(X) == 0:
        return [list(p) for p in proposals], {t: (lab, c) for t, lab, c in frames}
    corr = OnlineCorrector(X, params)
    for t, lab, c in frames:
        corr.push(t, lab, c)
    corr.flush()
    return corr.segments(), corr.final


STEP_NAMES = [
    '0 · Remove background',
    '1 · Filter',
    '2 · Merge adjacent',
    '3 · Merge 1 interruptions',
    '4 · Merge 1-2 interruptions',
]

STEP_TITLES = {
    'step4a': 'Step 4a. Merge adjacent segments of the same action class separated by 1 interruption',
    'step4b': 'Step 4b. Merge adjacent segments of the same action class separated 1 - 2 interruptions',
}

SWEEPS = [
    ('step4a', 'interruption_len', 'interruption_length', 'len',
     [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]),
    ('step4a', 'adj_gap', 'adj_gap', 'gap', [10, 20, 30, 40, 50, 60, 70, 80]),
    ('step4a', 'margin', 'margin', 'mrg', [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]),
    ('step4b', 'max_segments', 'max_segments', 'seg', [1, 2, 3, 4, 5]),
    ('step4b', 'interruption_len', 'interruption_len', 'len',
     [10, 20, 30, 40, 50, 60, 70, 80, 90]),
    ('step4b', 'adj_gap', 'adj_gap', 'gap', [5, 10, 15, 20, 25, 30, 35, 40]),
    ('step4b', 'margin', 'margin', 'mrg', [0.0, 0.25, 0.5, 0.75, 1.0]),
]
METRIC_HEADERS = ['#prop', 'F1_per_threshold', 'APs_per_threshold', 'mAPs_per_threshold', '2D-AP']


def _fmt_list(values):
    return ', '.join(f'{v:.3f}' for v in values)


def metric_cells(proposals, grounds, num_class):
    res = detection_metrics(proposals, grounds, num_class)
    i05 = min(range(len(res['thresholds'])), key=lambda i: abs(res['thresholds'][i] - 0.5))
    return {
        '#prop': str(len(proposals)),
        'mAP@0.5': f"{res['mapa'][i05]:.3f}",
        'mean_F1': f"{sum(res['f1']) / len(res['f1']):.3f}",
        'F1_per_threshold': _fmt_list(res['f1']),
        'APs_per_threshold': _fmt_list(res['ap']),
        'mAPs_per_threshold': _fmt_list(res['mapa']),
        '2D-AP': f"{res['2dap']:.3f}",
    }


def print_table(title, headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = ' | '.join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(f'\n{title}\n')
    print(line)
    print('-' * len(line))
    for row in rows:
        print(' | '.join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def print_box_table(caption, headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def rule(left, mid, right):
        return left + mid.join('─' * (w + 2) for w in widths) + right

    def cells(values):
        return '│ ' + ' │ '.join(v.ljust(widths[i]) for i, v in enumerate(values)) + ' │'

    print(f'\n{caption}')
    print(rule('┌', '┬', '┐'))
    print(cells(headers))
    print(rule('├', '┼', '┤'))
    for k, row in enumerate(rows):
        print(cells(row))
        print(rule('├', '┼', '┤') if k != len(rows) - 1 else rule('└', '┴', '┘'))


def print_step_table(proposals, grounds, num_class, params):
    stages = refine(proposals, params, return_stages=True)
    headers = ['Step', '#prop', 'mAP@0.5', 'mean_F1', 'F1_per_threshold',
               'APs_per_threshold', 'mAPs_per_threshold', '2D-AP']
    rows = []
    for name, props in zip(STEP_NAMES, stages):
        m = metric_cells(props, grounds, num_class)
        rows.append([name] + [m[h] for h in headers[1:]])
    thr = ', '.join(f'{t:g}' for t in IOU_THRESHOLDS)
    print_table(f'Per-step metrics  [IoU = {thr}; 2D-AP over IoU 0.05:0.05:1.00]',
                headers, rows)
    return stages[-1]


def print_sweeps(proposals, grounds, num_class, params):
    current = None
    for step, key, name, _short, values in SWEEPS:
        if step != current:
            current = step
            print(f'\n{STEP_TITLES[step]}')
        others = [(k, s) for st, k, _n, s, _v in SWEEPS if st == step and k != key]
        headers = ['value'] + [s for _k, s in others] + METRIC_HEADERS
        fixed = [str(params[step][k]) for k, _s in others]
        rows = []
        for v in values:
            trial = make_params(params)
            trial[step][key] = v
            m = metric_cells(refine(proposals, trial), grounds, num_class)
            rows.append([str(v)] + fixed + [m[h] for h in METRIC_HEADERS])
        caption = f'{name}  (fixed: ' + ', '.join(
            f'{s}={params[step][k]}' for k, s in others) + ')'
        print_box_table(caption, headers, rows)
        sys.stdout.flush()


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def resolve_num_class(eval_path, cli_value, proposals, grounds):
    if cli_value:
        return int(cli_value)
    cfg = read_run_config(eval_path)
    if cfg and (cfg.get('model_args') or {}).get('num_class'):
        return int(cfg['model_args']['num_class'])
    labels = [int(s[0]) for s in proposals] + [int(s[0]) for s in grounds]
    return max(labels) + 1 if labels else 1


def params_line(p):
    a, b = p['step4a'], p['step4b']
    return (f"min_len={p['step2']['min_len']}, input_conf={p['step2']['input_conf']}, "
            f"max_gap={p['step3']['max_gap']} | "
            f"4a: interruption_len={a['interruption_len']}, adj_gap={a['adj_gap']}, "
            f"margin={a['margin']} | "
            f"4b: max_segments={b['max_segments']}, interruption_len={b['interruption_len']}, "
            f"adj_gap={b['adj_gap']}, margin={b['margin']}")


def main():
    ap = argparse.ArgumentParser(
        description='Post-processing: per-step table and parameter sweeps of the refinement.')
    ap.add_argument('eval_file', help='eval_AP_epoch<N>.txt written by main_pku.py / main_oad.py')
    ap.add_argument('--num-class', type=int, default=None,
                    help='classes incl. background (default: from config.yaml next to the file)')
    ap.add_argument('--sweep', action='store_true',
                    help='also print the parameter sweeps of steps 4a and 4b')
    ap.add_argument('--save', default=None, help='also write everything printed to this file')
    ap.add_argument('--output', default=None,
                    help='write the final proposals + grounds to this file')
    ap.add_argument('--min-len', type=int, default=DEFAULTS['step2']['min_len'])
    ap.add_argument('--input-conf', type=float, default=DEFAULTS['step2']['input_conf'])
    ap.add_argument('--max-gap', type=int, default=DEFAULTS['step3']['max_gap'])
    ap.add_argument('--step4a-interruption-len', type=int,
                    default=DEFAULTS['step4a']['interruption_len'])
    ap.add_argument('--step4a-adj-gap', type=int, default=DEFAULTS['step4a']['adj_gap'])
    ap.add_argument('--step4a-margin', type=float, default=DEFAULTS['step4a']['margin'])
    ap.add_argument('--step4b-max-segments', type=int, default=DEFAULTS['step4b']['max_segments'])
    ap.add_argument('--step4b-interruption-len', type=int,
                    default=DEFAULTS['step4b']['interruption_len'])
    ap.add_argument('--step4b-adj-gap', type=int, default=DEFAULTS['step4b']['adj_gap'])
    ap.add_argument('--step4b-margin', type=float, default=DEFAULTS['step4b']['margin'])
    args = ap.parse_args()

    params = make_params({
        'step2': {'min_len': args.min_len, 'input_conf': args.input_conf},
        'step3': {'max_gap': args.max_gap},
        'step4a': {'interruption_len': args.step4a_interruption_len,
                   'adj_gap': args.step4a_adj_gap, 'margin': args.step4a_margin},
        'step4b': {'max_segments': args.step4b_max_segments,
                   'interruption_len': args.step4b_interruption_len,
                   'adj_gap': args.step4b_adj_gap, 'margin': args.step4b_margin},
    })

    save_fh = None
    if args.save:
        save_fh = open(args.save, 'w', encoding='utf-8')
        sys.stdout = _Tee(sys.__stdout__, save_fh)
    try:
        proposals, grounds = read_eval_file(args.eval_file)
        num_class = resolve_num_class(args.eval_file, args.num_class, proposals, grounds)
        print(f'Eval file: {args.eval_file}')
        print(f'Raw proposals: {len(proposals)}   ground-truth actions: {len(grounds)}   '
              f'num_class: {num_class}')
        print(f'Parameters: {params_line(params)}')

        final = print_step_table(proposals, grounds, num_class, params)
        if args.sweep:
            print_sweeps(proposals, grounds, num_class, params)
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as fh:
                fh.write('proposals: ' + json.dumps(final) + '\n')
                fh.write('grounds: ' + json.dumps(grounds) + '\n')
            print(f'\nFinal proposals + grounds written to {args.output}')
    finally:
        if save_fh is not None:
            sys.stdout = sys.__stdout__
            save_fh.close()
            print(f'Saved: {args.save}')


if __name__ == '__main__':
    main()
