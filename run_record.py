"""Keep a complete, self-contained record of every train / test run.

Layout written by main_pku.py / main_oad.py:

    <work_dir>/
        log.txt, config.yaml, weights/, checkpoints/, eval_*.txt   (as before)
        run_record/<phase>_<YYYYmmdd-HHMMSS>/
            command.txt          command line, cwd, Python / PyTorch / CUDA / GPU versions
            config_input.yaml    the --config file exactly as given
            config_resolved.yaml every argument after merging config file and command line
            config_previous_run.yaml  work_dir/config.yaml of the previous run (on resume)
            previous_run_files/  work_dir/*.py of the previous run (on resume)
            code/                main script, utils, metrics, model/, feeders/, graph/
            sha256.txt           hash of every copied code file
            log.txt              the log of this run only
            summary.txt          written at the end: best epoch, accuracy, eval file, times

A new training run (no --checkpoint) never mixes with an older one: if <work_dir> already
holds files, it is renamed to <work_dir>__prev_<timestamp> first. Nothing is deleted;
if the rename fails the run stops and the old folder is left as it was.
"""
import hashlib
import os
import platform
import shutil
import sys
import time

import yaml

CODE_FILES = ('utils.py', 'earliness_pku.py', 'earliness_oad.py', 'postprocess.py',
              'correction_pku.py', 'correction_oad.py', 'run_record.py')
CODE_DIRS = ('model', 'feeders', 'graph')


def _stamp():
    return time.strftime('%Y%m%d-%H%M%S')


def archive_old_work_dir(arg):
    """Before a fresh training run, move a non-empty work_dir aside (never delete it)."""
    if arg.phase != 'train' or arg.checkpoint is not None:
        return None
    wd = os.path.normpath(arg.work_dir)
    if wd in ('.', ''):
        raise ValueError('work_dir must be a sub-folder, not the current directory.')
    wd_abs = os.path.normcase(os.path.abspath(wd))
    for name, path in (('the current directory', os.getcwd()),
                       ('the code directory', os.path.dirname(os.path.abspath(__file__)))):
        path = os.path.normcase(os.path.abspath(path))
        try:
            inside = os.path.commonpath([path, wd_abs]) == wd_abs
        except ValueError:                # different drives on Windows
            inside = False
        if inside:
            raise ValueError(f'work_dir {wd} contains {name}; refusing to move it.')
    if not os.path.isdir(wd) or not os.listdir(wd):
        return None
    base = f'{wd}__prev_{_stamp()}'
    dst, n = base, 1
    while os.path.exists(dst):            # two archives in the same second
        dst = f'{base}_{n}'
        n += 1
    try:
        # a plain rename: unlike shutil.move it never falls back to copy-then-delete,
        # so a failure leaves the old run untouched
        os.rename(wd, dst)
    except OSError as e:
        raise RuntimeError(f'Could not move the older run {wd} aside ({e}). Nothing was changed: '
                           f'move or rename it yourself, or resume it with --checkpoint.') from e
    print(f'[run_record] {wd} already held an older run: moved to {dst}')
    return dst


def _env_lines():
    lines = [f'python: {sys.version.split()[0]}', f'platform: {platform.platform()}']
    try:
        import torch
        lines.append(f'torch: {torch.__version__}, cuda: {torch.version.cuda}, '
                     f'cudnn: {torch.backends.cudnn.version()}')
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                lines.append(f'gpu {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB')
    except Exception as e:  # the record must never stop a run
        lines.append(f'torch info unavailable: {e}')
    return lines


def _copy_code(entry_file, code_dir):
    root = os.path.dirname(os.path.abspath(entry_file))
    copied = []
    for name in (os.path.basename(entry_file),) + CODE_FILES:
        src = os.path.join(root, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(code_dir, name))
            copied.append(name)
    for d in CODE_DIRS:
        src_dir = os.path.join(root, d)
        if not os.path.isdir(src_dir):
            continue
        os.makedirs(os.path.join(code_dir, d), exist_ok=True)
        for name in sorted(os.listdir(src_dir)):
            if name.endswith('.py'):
                shutil.copy2(os.path.join(src_dir, name), os.path.join(code_dir, d, name))
                copied.append(f'{d}/{name}')
    return copied


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot_run(arg, entry_file):
    """Create run_record/<phase>_<timestamp>/ and return its path."""
    run_dir = os.path.join(arg.work_dir, 'run_record', f'{arg.phase}_{_stamp()}')
    code_dir = os.path.join(run_dir, 'code')
    os.makedirs(code_dir, exist_ok=True)

    with open(os.path.join(run_dir, 'command.txt'), 'w', encoding='utf-8') as f:
        f.write(f'started: {time.asctime()}\n')
        f.write(f'cwd: {os.getcwd()}\n')
        f.write('command: ' + ' '.join([sys.executable] + sys.argv) + '\n')
        if arg.checkpoint is not None:
            f.write(f'resumed from checkpoint: {arg.checkpoint}\n')
        if arg.weights:
            f.write(f'weights: {arg.weights}\n')
        f.write('\n'.join(_env_lines()) + '\n')

    if arg.config and os.path.isfile(arg.config):
        shutil.copy2(arg.config, os.path.join(run_dir, 'config_input.yaml'))
    prev_cfg = os.path.join(arg.work_dir, 'config.yaml')
    if os.path.isfile(prev_cfg):
        # written by the previous run in this work_dir (e.g. the run being resumed);
        # main_*.py overwrites it right after this snapshot
        shutil.copy2(prev_cfg, os.path.join(run_dir, 'config_previous_run.yaml'))
    with open(os.path.join(run_dir, 'config_resolved.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(vars(arg), f)

    old_py = sorted(n for n in os.listdir(arg.work_dir)
                    if n.endswith('.py') and os.path.isfile(os.path.join(arg.work_dir, n)))
    if old_py:
        # main_*.py and the model file that the previous run copied into work_dir:
        # load_model() overwrites them with the current ones right after this snapshot
        prev_dir = os.path.join(run_dir, 'previous_run_files')
        os.makedirs(prev_dir, exist_ok=True)
        for n in old_py:
            shutil.copy2(os.path.join(arg.work_dir, n), os.path.join(prev_dir, n))

    copied = _copy_code(entry_file, code_dir)
    with open(os.path.join(run_dir, 'sha256.txt'), 'w', encoding='utf-8') as f:
        for rel in copied:
            f.write(f'{_sha256(os.path.join(code_dir, rel))}  {rel}\n')
    return run_dir


def write_summary(run_dir, lines):
    if not run_dir:
        return
    with open(os.path.join(run_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f'finished: {time.asctime()}\n')
        f.write('\n'.join(str(x) for x in lines) + '\n')
