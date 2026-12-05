import argparse
import os
import re
import sys
import time

from earliness_oad import oad_metrics
from postprocess import DEFAULTS, correct_video, params_line, read_per_video, read_run_config


_FRAME_LOG_RE = re.compile(
    r"(?:Video (\d+), )?Sample (-?\d+), s_pred: [-\d.eE+]+, s_pred_dnorm: (-?[\d.]+),.*?"
    r"s_gts: (-?[\d.]+),.*?class_pred: (\d+), class_gts: (\d+)")


def read_frame_log(path, vids):
    rows, blocks, cur, prev = {}, [], [], None
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            m = _FRAME_LOG_RE.search(line)
            if not m:
                continue
            row = (int(m.group(2)), float(m.group(3)), float(m.group(4)),
                   int(m.group(5)), int(m.group(6)))
            if m.group(1) is not None:
                rows.setdefault(int(m.group(1)), []).append(row)
                continue
            if prev is not None and row[0] <= prev:
                blocks.append(cur)
                cur = []
            cur.append(row)
            prev = row[0]
    if cur:
        blocks.append(cur)
    if not rows:                       
        if len(blocks) != len(vids):
            raise ValueError(f'{path}: {len(blocks)} videos in the frame log but '
                             f'{len(vids)} in the eval file -- not the same evaluation?')
        rows = dict(zip(sorted(vids), blocks))
    missing = set(vids) - set(rows)
    if missing:
        raise ValueError(f'{path}: no frames for video(s) {sorted(missing)[:5]}')
    return {v: sorted(r) for v, r in rows.items()}


def evaluate_row(per_video, frame_log, X, params):
    pv_final, pv_gt = {}, {}
    pred, true, idx, vid_l, s_hat, s_gt = [], [], [], [], [], []
    for vid in sorted(per_video):
        segs, labels = correct_video(per_video[vid]['proposals'], X, params)
        pv_final[vid], pv_gt[vid] = segs, per_video[vid]['grounds']
        for f, sh, sg, _raw, lt in frame_log[vid]:
            pred.append(labels.get(f, (0, 0.0))[0])
            true.append(lt)
            idx.append(f)
            vid_l.append(vid)
            s_hat.append(sh)
            s_gt.append(sg)
    res = oad_metrics(pred, true, idx, vid_l, s_hat, s_gt, pv_final, pv_gt)
    res['n_seg'] = sum(len(s) for s in pv_final.values())
    return res


def main():
    ap = argparse.ArgumentParser(description='Online correction on OAD: SL / EL / wF1 / Acc per X.')
    ap.add_argument('eval_file', help='eval_AP_epoch<N>.txt written by main_oad.py')
    ap.add_argument('--frame-log', default=None,
                    help='eval_epoch<N>.txt of the SAME evaluation (default: next to eval_file)')
    ap.add_argument('--window', type=int, default=None,
                    help='input window size (default: test_feeder_args.window_size of config.yaml)')
    ap.add_argument('--fps', type=float, default=8.0, help='frame rate (OAD: 8)')
    ap.add_argument('--x-pct', default='0,10,20,30,40,50,60,70,80,90,100',
                    help='waiting times X as a percentage of the window')
    ap.add_argument('--x-list', default=None,
                    help='waiting times X in frames (replaces --x-pct)')
    ap.add_argument('--no-offline', action='store_true', help='skip the OFFLINE (after PP) row')
    ap.add_argument('--csv', default=None, help='also write the table to this CSV file')
    ap.add_argument('--log', default=None, help='also write everything printed to this file')
    args = ap.parse_args()

    log_fh = open(args.log, 'a', encoding='utf-8') if args.log else None

    def out(msg=''):
        print(msg)
        sys.stdout.flush()
        if log_fh:
            log_fh.write(msg + '\n')
            log_fh.flush()

    frame_log_path = args.frame_log or os.path.join(
        os.path.dirname(os.path.abspath(args.eval_file)),
        os.path.basename(args.eval_file).replace('eval_AP_epoch', 'eval_epoch'))
    per_video = read_per_video(args.eval_file)
    if per_video is None:
        sys.exit(f'{args.eval_file}: no per_video block (write it with main_oad.py).')
    if not os.path.isfile(frame_log_path):
        sys.exit(f'Frame log not found: {frame_log_path} (pass --frame-log).')
    frame_log = read_frame_log(frame_log_path, list(per_video))

    window = args.window
    if window is None:
        cfg = read_run_config(args.eval_file) or {}
        window = (cfg.get('test_feeder_args') or {}).get('window_size')
        if window is None:
            sys.exit('Window size unknown: pass --window (no config.yaml next to the eval file).')
    window = int(window)

    if args.x_list:
        rows = [(int(x), None) for x in args.x_list.split(',') if x.strip()]
    else:
        rows = [(int(round(float(p) / 100.0 * window)), float(p))
                for p in args.x_pct.split(',') if p.strip()]
    if not args.no_offline:
        rows.append((None, None))

    out(f'Correction on OAD: {args.eval_file}')
    out(f'Frame log: {frame_log_path}   videos: {len(per_video)}   window: {window}   '
        f'fps: {args.fps:g}')
    out(f'Refinement parameters: {params_line(DEFAULTS)}')

    table = []
    for X, pct in rows:
        t0 = time.time()
        res = evaluate_row(per_video, frame_log, X, DEFAULTS)
        if X is None:
            name, delay = 'OFFLINE (after PP)', 'inf'
        else:
            name = f'X={X}' + (f' ({pct:g}%)' if pct is not None else '')
            delay = f'{X / args.fps:.2f}s'
        table.append((name, delay, res))
        out(f'  {name:<20} done in {time.time() - t0:.1f}s')

    head = (f"{'Row':<20}{'delay':>8}{'#seg':>7}{'SL-Score':>11}{'EL-Score':>11}"
            f"{'F1 (wF1)':>11}{'Accuracy':>11}")
    out('')
    out('=== OAD: correction with waiting time X (rows) ===')
    out(head)
    out('-' * len(head))
    for name, delay, r in table:
        out(f"{name:<20}{delay:>8}{r['n_seg']:>7}{r['sl']:>11.3f}{r['el']:>11.3f}"
            f"{r['wf1']:>11.3f}{r['acc']:>11.4f}")
    out('X = 0: raw model output (nothing filtered or merged). delay = X / fps; the label '
        'of frame t is fixed at t + X and never revised.')
    out('SL-Score = pooled (paper reading), regression head | EL-Score = length-weighted | '
        'F1 = wF1 | Accuracy = all frames (incl. background)')
    out('#seg = number of segment proposals after correction '
        f"(ground-truth actions: {sum(len(b['grounds']) for b in per_video.values())})")
    if args.csv:
        with open(args.csv, 'w', encoding='utf-8') as fh:
            fh.write('Row,delay,#seg,SL-Score,EL-Score,F1 (wF1),Accuracy\n')
            for name, delay, r in table:
                fh.write(f"{name},{delay},{r['n_seg']},{r['sl']:.4f},{r['el']:.4f},"
                         f"{r['wf1']:.4f},{r['acc']:.4f}\n")
        out(f'CSV: {args.csv}')
    if log_fh:
        log_fh.close()


if __name__ == '__main__':
    main()
