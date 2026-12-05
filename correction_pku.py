import argparse
import sys
import time

from earliness_pku import IOU_THRESHOLDS, detection_metrics, pool_videos
from postprocess import (DEFAULTS, correct_video, params_line, read_eval_file, read_per_video,
                         read_run_config)


def evaluate_row(per_video, X, params, num_class):
    pv_final = {}
    for vid in sorted(per_video):
        pv_final[vid], _ = correct_video(per_video[vid]['proposals'], X, params)
    pv_gt = {vid: blk['grounds'] for vid, blk in per_video.items()}
    res = detection_metrics(pool_videos(pv_final), pool_videos(pv_gt), num_class)
    res['n_seg'] = sum(len(s) for s in pv_final.values())
    return res


def main():
    ap = argparse.ArgumentParser(description='Online correction on PKU-MMD: F1 / AP / mAPa / 2D-AP per X.')
    ap.add_argument('eval_file', help='eval_AP_epoch<N>.txt written by main_pku.py')
    ap.add_argument('--window', type=int, default=None,
                    help='input window size (default: test_feeder_args.window_size of config.yaml)')
    ap.add_argument('--num-class', type=int, default=None,
                    help='classes incl. background (default: model_args.num_class of config.yaml, else 52)')
    ap.add_argument('--fps', type=float, default=30.0, help='frame rate (PKU-MMD: 30)')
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

    per_video = read_per_video(args.eval_file)
    if per_video is None:
        props, grounds = read_eval_file(args.eval_file)
        last = max([p[2] for p in props] + [g[2] for g in grounds] + [0])
        if last > 5 * 10 ** 7:
            sys.exit(f'{args.eval_file}: no per_video block and pooled frame indices '
                     'are offset per video; re-evaluate with main_pku.py.')
        per_video = {0: {'proposals': props, 'grounds': grounds}}
        out('WARNING: no per_video block -> the whole file is replayed as ONE stream.')
    cfg = read_run_config(args.eval_file) or {}

    window = args.window or (cfg.get('test_feeder_args') or {}).get('window_size')
    if window is None:
        sys.exit('Window size unknown: pass --window (no config.yaml next to the eval file).')
    window = int(window)
    num_class = int(args.num_class or (cfg.get('model_args') or {}).get('num_class') or 52)

    if args.x_list:
        rows = [(int(x), None) for x in args.x_list.split(',') if x.strip()]
    else:
        rows = [(int(round(float(p) / 100.0 * window)), float(p))
                for p in args.x_pct.split(',') if p.strip()]
    if not args.no_offline:
        rows.append((None, None))

    out(f'Correction on PKU-MMD: {args.eval_file}')
    out(f'videos: {len(per_video)}   window: {window}   fps: {args.fps:g}   num_class: {num_class}')
    out(f'Refinement parameters: {params_line(DEFAULTS)}')

    table = []
    for X, pct in rows:
        t0 = time.time()
        res = evaluate_row(per_video, X, DEFAULTS, num_class)
        if X is None:
            name, delay = 'OFFLINE (after PP)', 'inf'
        else:
            name = f'X={X}' + (f' ({pct:g}%)' if pct is not None else '')
            delay = f'{X / args.fps:.2f}s'
        table.append((name, delay, res))
        out(f'  {name:<20} done in {time.time() - t0:.1f}s')

    ths = list(IOU_THRESHOLDS)
    groups = [('F1', 'f1'), ('AP', 'ap'), ('mAPa', 'mapa')]
    head = (f"{'Row':<20}{'delay':>8}{'#seg':>7}"
            + ''.join(f'{g}@{t:g}'.rjust(10) for g, _ in groups for t in ths)
            + '2D-AP'.rjust(8))
    out('')
    out('=== PKU-MMD: correction with waiting time X (rows) ===')
    out(head)
    out('-' * len(head))
    for name, delay, r in table:
        out(f"{name:<20}{delay:>8}{r['n_seg']:>7}"
            + ''.join(f'{v:.3f}'.rjust(10) for _, k in groups for v in r[k])
            + f"{r['2dap']:.3f}".rjust(8))
    out('X = 0: raw model output (nothing filtered or merged). delay = X / fps; the label '
        'of frame t is fixed at t + X and never revised.')
    out('F1 / AP / mAPa at temporal IoU ' + ', '.join(f'{t:g}' for t in ths)
        + '; 2D-AP = mean AP over IoU 0.05, 0.10, ..., 1.00 (20 values)')
    out('#seg = number of segment proposals after correction '
        f"(ground-truth actions: {sum(len(b['grounds']) for b in per_video.values())})")

    if args.csv:
        with open(args.csv, 'w', encoding='utf-8') as fh:
            fh.write('Row,delay,#seg,' + ','.join(f'{g}@{t:g}' for g, _ in groups for t in ths)
                     + ',2D-AP\n')
            for name, delay, r in table:
                fh.write(f"{name},{delay},{r['n_seg']},"
                         + ','.join(f'{v:.4f}' for _, k in groups for v in r[k])
                         + f",{r['2dap']:.4f}\n")
        out(f'CSV: {args.csv}')
    if log_fh:
        log_fh.close()


if __name__ == '__main__':
    main()
