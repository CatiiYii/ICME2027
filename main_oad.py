from __future__ import print_function

import argparse
import glob
import inspect
import os
import pickle
import pprint
import random
import shutil
import time
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from earliness_oad import format_oad_metrics, oad_metrics
from earliness_pku import pool_videos
from model.ssnet_tools import SSNetLoss
from run_record import archive_old_work_dir, snapshot_run, write_summary
from utils import count_params, import_class


def frames_to_segments(l_p, i_p, c_p, last_idx, skip_label=0, conf_mode='mean'):
    if len(l_p) != len(i_p):
        raise ValueError('l_p and i_p must have same length')
    if c_p is not None and len(c_p) != len(l_p):
        raise ValueError('c_p must be same length as l_p when provided')

    labels = np.array(l_p, dtype=np.int64)
    idxs = np.array(i_p, dtype=np.int64)
    confs = np.array(c_p, dtype=float) if c_p is not None else None
    if labels.size == 0:
        return []

    order = np.argsort(idxs)
    labels, idxs = labels[order], idxs[order]
    if confs is not None:
        confs = confs[order]

    segments = []
    t, n = 0, len(labels)
    while t < n:
        lab = int(labels[t])
        if lab == skip_label:
            t += 1
            continue
        start_idx = int(idxs[t])
        run_conf = [float(confs[t])] if confs is not None else None
        m = t + 1
        while m < n and labels[m] == lab:
            if confs is not None:
                run_conf.append(float(confs[m]))
            m += 1
        end_idx = int(idxs[m]) - 1 if m < n else int(last_idx)
        if end_idx < start_idx:
            end_idx = start_idx
        if confs is not None:
            if conf_mode == 'mean':
                seg_conf = float(np.mean(run_conf))
            elif conf_mode == 'max':
                seg_conf = float(np.max(run_conf))
            else:
                raise ValueError("conf_mode must be 'mean' or 'max'")
            segments.append([lab, start_idx, end_idx, seg_conf])
        else:
            segments.append([lab, start_idx, end_idx])
        t = m
    return segments


def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def format_duration(seconds):
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def check_num_layers(arg):
    module = inspect.getmodule(import_class(arg.model))
    if not hasattr(module, 'expected_num_layers'):
        return
    windows = {int(a['window_size']) for a in (arg.train_feeder_args, arg.test_feeder_args)
               if a and 'window_size' in a}
    if len(windows) != 1:
        raise ValueError(f'train and test window_size differ: {sorted(windows)}')
    window = windows.pop()
    strides = (module.resolve_temporal_stride(arg.model_args.get('temporal_stride'))
               if hasattr(module, 'resolve_temporal_stride') else module.TEMPORAL_STRIDE)
    need = module.expected_num_layers(window, strides)
    have = arg.model_args.get('num_layers')
    if have is None or int(have) != need:
        raise ValueError(
            f'model_args.num_layers = {have}, but window_size = {window} with temporal '
            f'stride {strides} needs num_layers = log2({window}/'
            f'{module.temporal_downsample(strides)}) = {need}. Window size, temporal stride and '
            'num_layers must be changed together (see README.md).')


def check_ablation(arg):
    """Reject ablation settings (config/ablation/) that would silently not do what they say."""
    if (arg.test_feeder_args or {}).get('label_agg', 'last') != 'last':
        raise ValueError("test_feeder_args.label_agg must be 'last': every window is scored at "
                         'its last frame, so its GT label must be the label of that frame.')
    ma = arg.model_args or {}
    noise = float(ma.get('gt_noise', 0.0) or 0.0)
    dual = int(arg.dual) == 1
    lam, beta = float(arg.dual_lambda), float(arg.dual_beta)
    if noise > 0.0 and not dual:
        raise ValueError('model_args.gt_noise acts on the GT branch of the dual training only: '
                         'set dual: 1, with dual_lambda: 0 and dual_beta: 0 for one GT branch.')
    if noise > 0.0 and (lam > 0.0 or beta > 0.0):
        print('[WARN] gt_noise > 0 while the estimate branch is also trained '
              f'(dual_lambda={lam:g}, dual_beta={beta:g}): this is none of the ablation variants.')
    if ma.get('select_mode', 'attn_gate') == 'attn' and dual:
        print('[INFO] select_mode attn ignores the distance s: the GT and estimate branches '
              'are identical, so the KL term is 0.')


def get_parser():
    parser = argparse.ArgumentParser(description='MS-G3D + SSNetV2 on OAD')
    parser.add_argument('--work-dir', default='./work_dir/oad',
                        help='folder for logs, weights and eval files')
    parser.add_argument('--config', default='./config/oad.yaml',
                        help='path to the configuration file')
    parser.add_argument('--assume-yes', action='store_true',
                        help='say yes to every prompt')
    parser.add_argument('--phase', default='train', help='train or test')
    parser.add_argument('--seed', type=int, default=random.randrange(200), help='random seed')
    parser.add_argument('--save-interval', type=int, default=1,
                        help='save weights + checkpoint every N epochs')
    parser.add_argument('--keep-checkpoints', type=int, default=2,
                        help='keep only the newest N checkpoints written by this run (0 = keep all); '
                             'a resume needs only the latest one. Older runs\' files are never deleted')
    parser.add_argument('--keep-all-weights', type=str2bool, default=False,
                        help='save weights-<epoch>-<step>.pt for every epoch; by default only for '
                             'evaluated epochs and the last one (the best epoch is always among them)')
    parser.add_argument('--eval-interval', type=int, default=1,
                        help='evaluate every N epochs')
    parser.add_argument('--eval-start', type=int, default=1,
                        help='first epoch that is evaluated')
    parser.add_argument('--print-log', type=str2bool, default=True,
                        help='also write the log to work_dir/log.txt')

    parser.add_argument('--feeder', default='feeders.oad_feeder.Feeder',
                        help='data loader class')
    parser.add_argument('--num-worker', type=int, default=os.cpu_count(),
                        help='number of data loader workers')
    parser.add_argument('--train-feeder-args', default=dict(),
                        help='arguments of the training data loader')
    parser.add_argument('--test-feeder-args', default=dict(),
                        help='arguments of the test data loader')

    parser.add_argument('--model', default=None, help='model class')
    parser.add_argument('--model-args', type=dict, default=dict(),
                        help='arguments of the model (num_layers must match the window size)')
    parser.add_argument('--weights', default=None, help='weights for initialization / test')
    parser.add_argument('--ignore-weights', type=str, default=[], nargs='+',
                        help='weight names (or module prefixes) not loaded from --weights')
    parser.add_argument('--half', action='store_true',
                        help='half-precision (FP16) training with NVIDIA Apex')
    parser.add_argument('--amp-opt-level', type=int, default=1,
                        help='NVIDIA Apex AMP optimization level')

    parser.add_argument('--base-lr', type=float, default=0.01, help='initial learning rate')
    parser.add_argument('--step', type=int, default=[20, 40, 60], nargs='+',
                        help='epochs where the learning rate is divided by 10')
    parser.add_argument('--device', type=int, default=0, nargs='+',
                        help='GPU indexes for training or testing')
    parser.add_argument('--optimizer', default='SGD', help='SGD or Adam')
    parser.add_argument('--nesterov', type=str2bool, default=False, help='use nesterov or not')
    parser.add_argument('--weight-decay', type=float, default=0.0005, help='weight decay')
    parser.add_argument('--grad_clip', type=float, default=0.0,
                        help='clip the global gradient norm to this value (0 = off)')
    parser.add_argument('--batch-size', type=int, default=32, help='training batch size')
    parser.add_argument('--test-batch-size', type=int, default=256, help='test batch size')
    parser.add_argument('--forward-batch-size', type=int, default=16,
                        help='batch size of one forward pass; must divide --batch-size')
    parser.add_argument('--start-epoch', type=int, default=0, help='first training epoch')
    parser.add_argument('--num-epoch', type=int, default=80, help='last training epoch')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='training checkpoint to resume from')
    parser.add_argument('--debug', type=str2bool, default=False, help='debug mode')

    parser.add_argument('--select_by', type=str, default='window_acc',
                        choices=['window_acc', 'action_acc'],
                        help="validation metric that picks best_weights.pt: 'window_acc' = "
                             "top-1 over all windows, 'action_acc' = top-1 over action windows")
    parser.add_argument('--st_prev_lag', type=int, default=1,
                        help='lag 1: training gates with the GT distance minus one frame, (d-1)/T, '
                             'to imitate the online evaluation, which gates with the distance '
                             'predicted for the previous window (about (d-2)/T, one frame behind '
                             'training: a known, documented offset); 0 = current window')
    parser.add_argument('--dual', type=int, default=0,
                        help='1 = dual-branch training: each window is classified twice '
                             '(gated by the true start distance and by the model own '
                             'estimate) with a KL consistency term and a log2-space '
                             'regression. 0 = single-branch. Inference is unchanged.')
    parser.add_argument('--dual_lambda', type=float, default=1.0,
                        help='weight of the self-conditioned CE branch')
    parser.add_argument('--dual_beta', type=float, default=1.0,
                        help='weight of the KL consistency term')
    parser.add_argument('--dual_warm', type=float, default=0.15,
                        help='fraction of the epochs over which lambda and beta ramp 0 -> set value')
    return parser


class Processor():

    def __init__(self, arg):
        self.arg = arg
        self.run_dir = None
        # snapshot first: on resume it keeps a copy of the previous run's config.yaml
        # (compared in check_resume), which save_arg() below then overwrites
        self.run_dir = snapshot_run(arg, __file__)
        if arg.phase == 'train':
            debug = bool(arg.train_feeder_args.get('debug', False) or arg.debug)
            arg.train_feeder_args['debug'] = debug
            logdir = os.path.join(arg.work_dir, 'trainlogs')
            # resuming (--checkpoint) keeps the TensorBoard logs of the run it continues
            if not debug and arg.checkpoint is None and os.path.isdir(logdir):
                print(f'log_dir {logdir} already exists')
                answer = 'y' if arg.assume_yes else input('delete it? [y]/n:')
                if answer.lower() in ('y', ''):
                    shutil.rmtree(logdir)
                    print('Dir removed:', logdir)
                else:
                    print('Dir not removed:', logdir)
            if debug:
                logdir = os.path.join(logdir, 'debug')
            self.train_writer = SummaryWriter(os.path.join(logdir, 'train'), 'train')
            self.val_writer = SummaryWriter(os.path.join(logdir, 'val'), 'val')

        self.global_step = 0
        self.load_model()
        self.load_optimizer()
        self.load_lr_scheduler()
        self.load_data()

        self.lr = self.arg.base_lr
        self.best_acc = float('-inf')
        self.best_acc_epoch = 0
        self.full_eval_ok = set()   # epochs whose full-metrics eval files exist (kept on resume)
        self.ckpt_written = []      # checkpoints saved by this process, oldest first (for pruning)
        self.ckpt_format = 2
        self.resume_checkpoint()
        # written only now: a refused resume leaves the config.yaml and the code copies of the run
        # it continues. A test run keeps its settings in run_record/ and leaves config.yaml (the
        # reference of a later resume) alone.
        if arg.phase == 'train':
            self.save_arg()
        shutil.copy2(self.model_file, self.arg.work_dir)
        shutil.copy2(os.path.join('.', __file__), self.arg.work_dir)
        self.total_train_time = 0.0
        self.total_eval_time = 0.0

        self.max_distance = float(self.arg.train_feeder_args.get('window_size', 300))

        self.amp = None
        if self.arg.half:
            import apex
            self.amp = apex.amp
            self.print_log('*** Using Half Precision Training (Apex AMP) ***')
            self.model, self.optimizer = self.amp.initialize(
                self.model, self.optimizer, opt_level=f'O{self.arg.amp_opt_level}')
            if self.arg.amp_opt_level != 1:
                self.print_log('[WARN] nn.DataParallel is not yet supported by amp_opt_level != "O1"')

        if type(self.arg.device) is list and len(self.arg.device) > 1:
            self.print_log(f'{len(self.arg.device)} GPUs available, using DataParallel')
            self.model = nn.DataParallel(self.model, device_ids=self.arg.device,
                                         output_device=self.output_device)

    def load_model(self):
        output_device = self.arg.device[0] if type(self.arg.device) is list else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)
        module = inspect.getmodule(Model)
        if hasattr(module, 'TEMPORAL_STRIDE'):
            ma = self.arg.model_args
            strides = (module.resolve_temporal_stride(ma.get('temporal_stride'))
                       if hasattr(module, 'resolve_temporal_stride') else module.TEMPORAL_STRIDE)
            self.print_log(f"window_size {self.arg.test_feeder_args.get('window_size')}, "
                           f'temporal stride {strides}, '
                           f"SSNetV2 num_layers {ma.get('num_layers')}, "
                           f"select_mode {ma.get('select_mode', 'attn_gate')}, "
                           f"gt_noise {ma.get('gt_noise', 0.0)}")


        self.model_file = inspect.getfile(Model)   # copied into work_dir once the run is accepted

        self.model = Model(**self.arg.model_args).cuda(output_device)

        self.loss = SSNetLoss(alpha=1.0, delta=0.2).cuda(output_device)
        self.print_log(f'Model total number of params: {count_params(self.model)}')

        if self.arg.weights:
            if not os.path.isfile(self.arg.weights):
                raise FileNotFoundError(f'weights file not found: {self.arg.weights}')
            self.print_log(f'Loading weights from {os.path.abspath(self.arg.weights)}')
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'rb') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights, weights_only=False)
            weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)]
                                   for k, v in weights.items()])

            for w in self.arg.ignore_weights:
                doomed = [k for k in weights
                          if k == w or k.startswith(w if w.endswith('.') else w + '.')]
                for k in doomed:
                    weights.pop(k)
                self.print_log(f'Removed weights: {w} ({len(doomed)} tensors)' if doomed
                               else f'Can not remove weights: {w}')

            try:
                self.model.load_state_dict(weights)
            except RuntimeError:
                state = self.model.state_dict()
                missing = sorted(set(state) - set(weights))
                unexpected = sorted(set(weights) - set(state))
                mismatched = sorted(k for k in weights
                                    if k in state and state[k].shape != weights[k].shape)
                for title, keys in (('Can not find these weights:', missing),
                                    ('Ignore unexpected weights:', unexpected),
                                    ('Ignore shape-mismatched weights:', mismatched)):
                    if keys:
                        self.print_log(title)
                        for k in keys:
                            self.print_log('  ' + k)
                state.update(OrderedDict((k, v) for k, v in weights.items()
                                         if k in state and k not in mismatched))
                self.model.load_state_dict(state)

    def load_optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(params, lr=self.arg.base_lr, momentum=0.9,
                                       nesterov=self.arg.nesterov,
                                       weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(params, lr=self.arg.base_lr,
                                        weight_decay=self.arg.weight_decay)
        else:
            raise ValueError(f'Unsupported optimizer: {self.arg.optimizer}')
        if self.arg.checkpoint is not None:
            self.print_log(f'Loading optimizer states from: {self.arg.checkpoint}')
            self.optimizer.load_state_dict(
                torch.load(self.arg.checkpoint, map_location='cpu',
                           weights_only=False)['optimizer_states'])

    def load_lr_scheduler(self):
        self.lr_scheduler = MultiStepLR(self.optimizer, milestones=self.arg.step, gamma=0.1)
        if self.arg.checkpoint is not None:
            states = torch.load(self.arg.checkpoint, map_location='cpu',
                                weights_only=False)['lr_scheduler_states']
            self.lr_scheduler.load_state_dict(states)
            self.print_log(f'Loaded LR scheduler states, last epoch {states["last_epoch"]}')

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()

        def worker_seed_fn(worker_id):
            return init_seed(self.arg.seed + worker_id + 1)

        if self.arg.phase == 'train':
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker,
                drop_last=True,
                worker_init_fn=worker_seed_fn)
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=Feeder(**self.arg.test_feeder_args),
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=worker_seed_fn)

    def save_arg(self):
        os.makedirs(self.arg.work_dir, exist_ok=True)
        with open(os.path.join(self.arg.work_dir, 'config.yaml'), 'w') as f:
            yaml.dump(vars(self.arg), f)

    def print_log(self, s, print_time=True):
        if print_time:
            s = f'[ {time.asctime(time.localtime(time.time()))} ] {s}'
        print(s)
        if self.arg.print_log:
            with open(os.path.join(self.arg.work_dir, 'log.txt'), 'a', encoding='utf-8') as f:
                print(s, file=f)
            if self.run_dir:
                with open(os.path.join(self.run_dir, 'log.txt'), 'a', encoding='utf-8') as f:
                    print(s, file=f)

    def synchronize_cuda(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.output_device)

    def save_states(self, states, out_folder, out_name):
        out_folder_path = os.path.join(self.arg.work_dir, out_folder)
        os.makedirs(out_folder_path, exist_ok=True)
        path = os.path.join(out_folder_path, out_name)
        # write a temporary file, then rename it: a run killed while saving never leaves a
        # truncated checkpoint or best_weights.pt behind
        torch.save(states, path + '.tmp')
        os.replace(path + '.tmp', path)
        return path

    def resume_checkpoint(self):
        if self.arg.checkpoint is None:
            return
        ck = torch.load(self.arg.checkpoint, map_location='cpu', weights_only=False)
        if self.arg.phase == 'train':
            self.check_resume(ck)
        if 'model_states' in ck:
            if self.arg.weights is not None:
                self.print_log("[resume] --weights given: the checkpoint's weights are ignored.")
            else:
                tgt = getattr(self.model, 'module', self.model)
                missing, unexpected = tgt.load_state_dict(ck['model_states'], strict=False)
                missing = [k for k in missing if 'log_windows' not in k]
                if missing or unexpected:
                    raise RuntimeError(f'[resume] model/checkpoint mismatch: missing={missing[:6]} '
                                       f'unexpected={list(unexpected)[:6]}')
                self.print_log('[resume] model weights restored from checkpoint.')
        if 'next_epoch' in ck and int(self.arg.start_epoch) == 0:
            self.arg.start_epoch = int(ck['next_epoch'])
            self.print_log(f'[resume] start_epoch -> {self.arg.start_epoch}')
        if 'global_step' in ck:
            self.global_step = int(ck['global_step'])
        if 'best_acc' in ck:
            self.best_acc = float(ck['best_acc'])
            self.best_acc_epoch = int(ck.get('best_acc_epoch', 0))
        # format 2 = saved after the eval of its epoch; older checkpoints were saved before it
        self.ckpt_format = int(ck.get('format', 1))
        wd = self.arg.work_dir
        self.full_eval_ok = {int(e) for e in ck.get('full_eval_ok', [])
                             if all(os.path.isfile(os.path.join(wd, n))
                                    for n in self.eval_file_names(int(e)))}
        if self.arg.phase == 'train' and self.best_acc_epoch > 0:
            # weights-<best epoch>-*.pt holds the same state as best_weights.pt of that epoch: restore
            # it, in case best_weights.pt was overwritten after this checkpoint was saved (a run killed
            # between the eval and the checkpoint, or a resume from an older checkpoint)
            found = glob.glob(os.path.join(wd, 'weights', f'weights-{self.best_acc_epoch}-*.pt'))
            if len(found) == 1:
                shutil.copy2(found[0], os.path.join(wd, 'weights', 'best_weights.pt'))
        if self.best_acc_epoch > 0 and \
                not os.path.isfile(os.path.join(wd, 'weights', 'best_weights.pt')):
            raise FileNotFoundError(
                f'[resume] the checkpoint says the best epoch is {self.best_acc_epoch}, but '
                f'{wd}/weights/best_weights.pt is missing: copy the whole work_dir, not only '
                'the checkpoints.')
        rng = ck.get('rng_states')
        if rng:
            steps = [('torch', lambda: torch.set_rng_state(rng['torch'].cpu())),
                     ('numpy', lambda: np.random.set_state(rng['numpy'])),
                     ('python', lambda: random.setstate(rng['python']))]
            if rng.get('cuda') is not None and torch.cuda.is_available():
                n_gpu = torch.cuda.device_count()
                steps.append(('cuda', lambda: [torch.cuda.set_rng_state(s, i)
                                               for i, s in enumerate(rng['cuda'][:n_gpu])]))
            for name, restore in steps:
                try:
                    restore()
                except Exception as e:
                    self.print_log(f'[resume] WARNING: {name} RNG state not restored ({e!r}): '
                                   'the run will not follow the uninterrupted one exactly.')

    # arguments that shape the training trajectory: a resumed run must use the values of the
    # run it continues (data paths may differ between machines and are not compared)
    RESUME_KEYS = ('model', 'model_args', 'feeder', 'train_feeder_args', 'batch_size',
                   'forward_batch_size', 'optimizer', 'base_lr', 'step', 'weight_decay',
                   'nesterov', 'num_epoch', 'seed', 'dual', 'dual_lambda', 'dual_beta',
                   'dual_warm', 'st_prev_lag', 'grad_clip', 'half', 'select_by')

    @staticmethod
    def _comparable(value):
        if isinstance(value, dict):
            return {k: v for k, v in value.items()
                    if k != 'debug' and not str(k).endswith(('_dir', '_path'))}
        if isinstance(value, tuple):
            return list(value)
        return value

    def check_resume(self, ck):
        """Refuse a resume that would not continue the same run (wrong --config, other data)."""
        steps = len(self.data_loader['train'])
        next_epoch = int(ck.get('next_epoch', 0))
        if 'global_step' in ck and int(ck['global_step']) != next_epoch * steps:
            raise RuntimeError(
                f'[resume] the checkpoint has global_step {ck["global_step"]} after {next_epoch} '
                f'epochs, but this data gives {steps} steps per epoch (= {next_epoch * steps}): '
                'different dataset, split, stride or batch size.')
        if int(self.arg.start_epoch) not in (0, next_epoch):
            raise ValueError(f'[resume] --start-epoch {self.arg.start_epoch} differs from the '
                             f"checkpoint's next epoch {next_epoch}.")
        prev = os.path.join(self.run_dir, 'config_previous_run.yaml')
        if not os.path.isfile(prev):
            self.print_log('[resume] WARNING: work_dir has no config.yaml of the run being '
                           'resumed: its settings could not be compared.')
            return
        with open(prev, encoding='utf-8') as f:
            ref = yaml.load(f, Loader=yaml.FullLoader) or {}
        diff = {k: (ref[k], getattr(self.arg, k)) for k in self.RESUME_KEYS
                if k in ref and self._comparable(ref[k]) != self._comparable(getattr(self.arg, k))}
        if diff:
            lines = '\n'.join(f'  {k}: run being resumed = {a!r}, now = {b!r}'
                              for k, (a, b) in diff.items())
            raise RuntimeError('[resume] these settings differ from the run being resumed '
                               f'(wrong --config or work_dir?):\n{lines}')
        self.print_log('[resume] settings match the run being resumed.')

    def save_checkpoint(self, epoch, out_folder='checkpoints'):
        model_sd = OrderedDict([k.split('module.')[-1], v.cpu()]
                               for k, v in self.model.state_dict().items())
        rng = {'torch': torch.get_rng_state(),
               'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
               'numpy': np.random.get_state(),
               'python': random.getstate()}
        state = {'epoch': epoch,
                 'next_epoch': epoch,
                 'format': 2,   # saved AFTER the eval of this epoch
                 'full_eval_ok': sorted(self.full_eval_ok),
                 'global_step': int(self.global_step),
                 'best_acc': float(self.best_acc),
                 'best_acc_epoch': int(self.best_acc_epoch),
                 'model_states': model_sd,
                 'rng_states': rng,
                 'optimizer_states': self.optimizer.state_dict(),
                 'lr_scheduler_states': self.lr_scheduler.state_dict()}
        name = f'checkpoint-{epoch}-fwbz{self.arg.forward_batch_size}-{int(self.global_step)}.pt'
        self.ckpt_written.append(self.save_states(state, out_folder, name))
        self.prune_checkpoints()

    def prune_checkpoints(self):
        """Delete all but the newest --keep-checkpoints checkpoints written by THIS process (files
        of earlier runs, e.g. the checkpoint a run was resumed from, are never touched)."""
        keep = int(self.arg.keep_checkpoints)
        while keep > 0 and len(self.ckpt_written) > keep:
            old = self.ckpt_written.pop(0)
            try:
                os.remove(old)
            except OSError as e:
                self.print_log(f'\t[warning] could not delete old checkpoint {old}: {e!r}')

    def save_weights(self, epoch, out_folder='weights', weights_name=None):
        weights = OrderedDict([[k.split('module.')[-1], v.cpu()]
                               for k, v in self.model.state_dict().items()])
        if weights_name is None:
            weights_name = f'weights-{epoch}-{int(self.global_step)}.pt'
        self.save_states(weights, out_folder, weights_name)


    def _train_st_prev(self, batch_distance_norm):
       
        st = batch_distance_norm.reshape(-1, 1)
        lag = int(self.arg.st_prev_lag or 0)
        if lag:
            st = (st - lag / self.max_distance).clamp(min=0.0)
        return st.clamp(0.0, 1.0)

    def train(self, epoch):
        self.synchronize_cuda()
        epoch_start_time = time.perf_counter()
        self.model.train()
        loader = self.data_loader['train']
        loss_values, cls_values, reg_values = [], [], []
        self.train_writer.add_scalar('epoch', epoch + 1, self.global_step)

        current_lr = self.optimizer.param_groups[0]['lr']
        self.print_log(f'Training epoch: {epoch + 1}, LR: {current_lr:.6g}')
        use_dual = int(self.arg.dual) == 1
        if epoch == 0 and use_dual:
            warm_ep = max(1.0, self.arg.num_epoch * float(self.arg.dual_warm))
            self.print_log(f'\tdual training: CE_gt + lambda*CE_r + beta*KL + reg(log-space), '
                           f'lambda={self.arg.dual_lambda:g}, beta={self.arg.dual_beta:g} '
                           f'ramping over ~{warm_ep:.0f} epoch(s)')
            if float(self.arg.dual_lambda) == 0.0 and float(self.arg.dual_beta) == 0.0:
                self.print_log('\tlambda = beta = 0: only the GT branch is trained (one branch)')

        process = tqdm(loader, desc=f'Epoch {epoch + 1}', dynamic_ncols=False, ncols=110,
                       mininterval=1.0, leave=True)
        for batch in process:
            data, label, distance = batch[0], batch[1], batch[2]
            self.global_step += 1
            with torch.no_grad():
                data = data.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                distance = distance.float().cuda(self.output_device)

            self.optimizer.zero_grad()
            distance_norm = distance.float() / self.max_distance

    
            real_batch_size = self.arg.forward_batch_size
            splits = len(data) // real_batch_size
            assert len(data) % real_batch_size == 0, \
                'forward-batch-size must be a factor of batch-size!'

            for split_id in range(splits):
                left = split_id * real_batch_size
                right = left + real_batch_size
                batch_data = data[left:right]
                batch_label = label[left:right]
                batch_distance_norm = distance_norm[left:right]
                st_prev_in = self._train_st_prev(batch_distance_norm)
                mask = (batch_label != 0)

                if use_dual:
                  
                    warm = max(1.0, self.arg.num_epoch * float(self.arg.dual_warm))
                    r = min(1.0, epoch / warm)
                    logits_gt, logits_r, s_pred, lp_pred, lp_gt = self.model(
                        batch_data, st_prev_in, dual=True)
                    output = logits_r
                    loss, ce_gt, ce_r, kl, reg = self.loss.dual(
                        logits_gt, logits_r, lp_pred, lp_gt, batch_label,
                        mask=(mask if mask.sum() > 0 else None),
                        lam=float(self.arg.dual_lambda) * r,
                        beta=float(self.arg.dual_beta) * r)
                    cls_loss, reg_loss = ce_gt, reg
                else:
                    output, s_pred = self.model(batch_data, st_prev_in)
                    loss, cls_loss, reg_loss = self.loss(
                        output, s_pred, batch_label, batch_distance_norm,
                        mask=(mask if mask.sum() > 0 else None))

                loss = loss / splits
                if self.amp is not None:
                    with self.amp.scale_loss(loss, self.optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss.backward()

                loss_values.append(loss.item())
                cls_values.append(cls_loss.item())
                reg_values.append(reg_loss.item())
                process.set_postfix(bs=real_batch_size, loss=f'{loss.item():.4f}')
                acc = torch.mean((output.argmax(1) == batch_label).float())
                self.train_writer.add_scalar('acc', acc.item(), self.global_step)
                self.train_writer.add_scalar('loss', loss.item() * splits, self.global_step)

            if float(self.arg.grad_clip or 0.0) > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.arg.grad_clip))
            self.optimizer.step()
            self.lr = self.optimizer.param_groups[0]['lr']
            self.train_writer.add_scalar('lr', float(self.lr), self.global_step)
            del output, s_pred, loss

        num_splits = self.arg.batch_size // self.arg.forward_batch_size
        mean_loss = np.mean(loss_values)
        self.print_log(f'\tMean training loss: {mean_loss:.4f} '
                       f'(BS {self.arg.batch_size}: {mean_loss * num_splits:.4f}).')
        self.print_log(f'\tClass loss: {np.mean(cls_values):.4f}, Reg loss: {np.mean(reg_values):.4f}.')

        self.lr_scheduler.step()

        self.synchronize_cuda()
        elapsed = time.perf_counter() - epoch_start_time
        self.total_train_time += elapsed
        self.print_log(f'\tTraining epoch time: {format_duration(elapsed)} ({elapsed:.2f}s)')

    def _online_prev(self, s_pred, vids_b, st_carry, prev_vid):
        """Distance fed to each window of the batch: the prediction of the previous window,
        carried over from the previous batch; 1/T at the first window of every video."""
        sp = s_pred.detach().reshape(-1)
        prev = torch.empty_like(sp)
        prev[1:] = sp[:-1]
        prev[0] = 0.0 if st_carry is None else st_carry
        v = torch.as_tensor(vids_b, device=sp.device)
        new_vid = torch.ones_like(v, dtype=torch.bool)
        new_vid[1:] = v[1:] != v[:-1]
        new_vid[0] = (prev_vid is None) or (int(v[0]) != prev_vid)
        prev = torch.where(new_vid, torch.full_like(prev, 1.0 / self.max_distance), prev)
        return prev.reshape(-1, 1)

    def eval(self, epoch, full_metrics=True, force=False):
        """force=True: the final evaluation; it always runs and any error in it is raised."""
        if not force and self.arg.phase == 'train' and epoch + 1 < self.arg.eval_start:
            return
        self.synchronize_cuda()
        eval_start_time = time.perf_counter()
        loader = self.data_loader['test']
        dataset = loader.dataset

        with torch.no_grad():
            self.model = self.model.cuda(self.output_device)
            self.model.eval()
            net = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            self.print_log(f'Eval epoch: {epoch + 1}')

            loss_values, score_batches = [], []
            st_carry, prev_vid = None, None     
            l_p, i_p, c_p, v_p = [], [], [], []   
            l_t, i_t, v_t = [], [], []         
            s_p, s_t = [], []                    
            endpoint_map = getattr(dataset, 'window_endpoints', None)

            process = tqdm(loader, desc='Eval test', dynamic_ncols=False, ncols=110,
                           mininterval=1.0, leave=True)
            for batch in process:
                data, label, distance, index = batch[0], batch[1], batch[2], batch[4]
                data = data.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
                distance = distance.float().cuda(self.output_device)
                distance_norm = distance / self.max_distance
                vids_b = dataset.window_to_video_idx[index.cpu().numpy()]

                # online gating: window i uses the distance predicted for window i-1 of the same
                # video (1/T at a video start). One backbone pass gives both s_pred and the
                # gated output: identical to calling the model twice, at half the cost.
                output, s_pred = net.forward_online(
                    data, lambda s: self._online_prev(s, vids_b, st_carry, prev_vid))
                st_carry = s_pred.reshape(-1)[-1].clone()
                prev_vid = int(vids_b[-1])

                if full_metrics:
                    conf, class_pred = torch.softmax(output, dim=1).max(dim=1)
                    # one device->host copy per batch instead of one per window
                    idx_l = index.reshape(-1).cpu().tolist()
                    pred_l = class_pred.cpu().tolist()
                    conf_l = conf.cpu().tolist()
                    gt_l = label.reshape(-1).cpu().tolist()
                    sp_l = s_pred.reshape(-1).cpu().tolist()
                    dist_l = distance.reshape(-1).cpu().tolist()
                    for i in range(data.size(0)):
                        window_idx = int(idx_l[i])
                        frame = (int(endpoint_map[window_idx]) if endpoint_map is not None
                                 else window_idx + int(self.max_distance) - 1)
                        vid = int(dataset.window_to_video_idx[window_idx])
                        l_p.append(int(pred_l[i]))
                        i_p.append(frame)
                        c_p.append(float(conf_l[i]))
                        v_p.append(vid)
                        l_t.append(int(gt_l[i]))
                        i_t.append(frame)
                        v_t.append(vid)
                        s_p.append(float(sp_l[i]) * self.max_distance)
                        s_t.append(float(dist_l[i]))

                mask = (label != 0)
                loss, _, _ = self.loss(output, s_pred, label, distance_norm,
                                       mask=(mask if mask.sum() > 0 else None))
                score_batches.append(output.data.cpu().numpy())
                loss_values.append(loss.item())

            score = np.concatenate(score_batches)
            loss = np.mean(loss_values)
            accuracy = dataset.top_k(score, 1)

            labels = np.asarray(dataset.window_labels)
            action_acc = float('nan')
            if labels.ndim == 1 and len(labels) == len(score) and (labels != 0).any():
                fg = labels != 0
                action_acc = float((score[fg].argmax(axis=1) == labels[fg]).mean())
            if self.arg.select_by == 'action_acc' and action_acc == action_acc:
                sel_metric, sel_name = action_acc, 'action-only acc'
            else:
                sel_metric, sel_name = accuracy, 'window acc'
            self.print_log(f'\tValidation loss: {loss:.4f} | {sel_name}: {sel_metric:.4f}')
            if self.arg.phase == 'train' and sel_metric > self.best_acc:
                self.best_acc = sel_metric
                self.best_acc_epoch = epoch + 1
                self.save_weights(epoch + 1, weights_name='best_weights.pt')
                self.print_log(f'Saved best weights at epoch {epoch + 1}, '
                               f'{sel_name}: {sel_metric:.4f}')
            if self.arg.phase == 'train' and not force:
                self.val_writer.add_scalar('loss', loss, self.global_step)
                self.val_writer.add_scalar('acc', accuracy, self.global_step)

            if full_metrics:
                try:
                    self.report_metrics(epoch, l_p, i_p, c_p, v_p, l_t, i_t, v_t, s_p, s_t)
                    self.full_eval_ok.add(epoch + 1)
                except Exception as e:
                    # during training a failure here must not kill the run:
                    # the final evaluation (force=True) retries and raises
                    if force or self.arg.phase != 'train':
                        raise
                    self.print_log(f'\t[warning] full metrics of epoch {epoch + 1} failed: {e!r}. '
                                   f'Training continues; the final evaluation will retry.')

        self.synchronize_cuda()
        elapsed = time.perf_counter() - eval_start_time
        self.total_eval_time += elapsed
        self.print_log(f'\tEvaluation time: {format_duration(elapsed)} ({elapsed:.2f}s)')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def eval_file_names(epoch_1based):
        """Files written by a full-metrics eval of that epoch (1-based)."""
        return (f'eval_AP_epoch{epoch_1based}.txt', f'eval_epoch{epoch_1based}.txt')

    def report_metrics(self, epoch, l_p, i_p, c_p, v_p, l_t, i_t, v_t, s_p, s_t):
        # per-window predictions first, so they are kept even if the metric code fails
        log_path = os.path.join(self.arg.work_dir, self.eval_file_names(epoch + 1)[1])
        with open(log_path, 'w', encoding='utf-8') as f_log:
            for lp, ix, cf, vid, lt, sp, st in zip(l_p, i_p, c_p, v_p, l_t, s_p, s_t):
                f_log.write(f'Video {vid}, Sample {ix}, s_pred: {sp / self.max_distance:.4f}, '
                            f's_pred_dnorm: {sp:.4f}, s_gts: {st:.0f}, '
                            f'class_pred: {lp}, class_gts: {lt}, conf: {cf:.4f}\n')

        pred_by_vid = defaultdict(lambda: ([], [], []))
        gt_by_vid = defaultdict(lambda: ([], []))
        for lab, ix, cf, vid in zip(l_p, i_p, c_p, v_p):
            pred_by_vid[vid][0].append(lab)
            pred_by_vid[vid][1].append(ix)
            pred_by_vid[vid][2].append(cf)
        for lab, ix, vid in zip(l_t, i_t, v_t):
            gt_by_vid[vid][0].append(lab)
            gt_by_vid[vid][1].append(ix)

        per_props, per_grounds = {}, {}
        for vid in sorted(set(pred_by_vid) | set(gt_by_vid)):
            pl, pi, pc = pred_by_vid.get(vid, ([], [], []))
            gl, gi = gt_by_vid.get(vid, ([], []))
            last_idx_v = max(pi + gi) if (pi or gi) else 0
            per_props[vid] = frames_to_segments(pl, pi, pc, last_idx_v, skip_label=0)
            per_grounds[vid] = frames_to_segments(gl, gi, None, last_idx_v, skip_label=0)

        res = oad_metrics(l_p, l_t, i_p, v_p, s_p, s_t, per_props, per_grounds)
        report = format_oad_metrics(res, 'OAD metrics (raw model output, no post-processing)')
        self.print_log('\n' + report)

        lst, ground = pool_videos(per_props), pool_videos(per_grounds)
        path = os.path.join(self.arg.work_dir, self.eval_file_names(epoch + 1)[0])
        with open(path, 'w', encoding='utf-8') as f_ap:
            f_ap.write(f'Evaluation of {self.arg.work_dir}, epoch {epoch + 1}\n')
            f_ap.write(f'Total proposals: {len(lst)}, Total ground: {len(ground)}\n\n')
            f_ap.write(report + '\n\n')
            f_ap.write(f'proposals: \n{lst}\n\n')
            f_ap.write(f'grounds: \n{ground}\n')
            per_video_dump = {int(vid): {'proposals': per_props[vid],
                                         'grounds': per_grounds[vid]}
                              for vid in sorted(per_props)}
            f_ap.write('\n\nper_video_start\n')
            f_ap.write(repr(per_video_dump))
            f_ap.write('\nper_video_end\n')
        self.print_log(f'\tEval files: {path}, {log_path}')

    def start(self):
        if self.arg.phase == 'train':
            self.print_log(f'Parameters:\n{pprint.pformat(vars(self.arg))}\n')
            if not (self.arg.checkpoint is not None and self.global_step):
                self.global_step = int(self.arg.start_epoch * len(self.data_loader['train']))

            e = int(self.arg.start_epoch)
            if self.arg.checkpoint is not None and self.ckpt_format < 2 and e > 0 and \
                    all(os.path.isfile(os.path.join(self.arg.work_dir, n))
                        for n in self.eval_file_names(e)):
                # the eval files of that epoch exist: it was evaluated before this checkpoint was saved
                self.full_eval_ok.add(e)
            elif self.arg.checkpoint is not None and self.ckpt_format < 2 and e > 0 and \
                    e >= self.arg.eval_start and \
                    (e % self.arg.eval_interval == 0 or e == self.arg.num_epoch):
                # an older version saved the checkpoint BEFORE this epoch's eval
                self.print_log(f'[resume] checkpoint of an older version, saved before the '
                               f'evaluation of epoch {e}: running that evaluation now.')
                self.eval(e - 1, full_metrics=True)

            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                last = (epoch + 1 == self.arg.num_epoch)
                save_model = ((epoch + 1) % self.arg.save_interval == 0) or last
                self.train(epoch)
                evaluated = (epoch + 1) >= self.arg.eval_start and \
                    ((epoch + 1) % self.arg.eval_interval == 0 or last)
                if evaluated:
                    # full metrics at every scheduled eval: the eval files of the best epoch then
                    # exist already and the final re-evaluation is skipped
                    self.eval(epoch, full_metrics=True)
                # saved AFTER this epoch's eval, so a resumed run keeps the best epoch found so far
                if save_model:
                    # per-epoch weights only where they can matter (disk space on the training
                    # machines): evaluated epochs, which include the best one, and the last epoch
                    if evaluated or last or self.arg.keep_all_weights:
                        self.save_weights(epoch + 1)
                    self.save_checkpoint(epoch + 1)

            if self.best_acc_epoch <= 0:
                raise RuntimeError('No evaluation chose a best epoch: check eval_start, '
                                   'eval_interval and num_epoch.')
            best_path = os.path.join(self.arg.work_dir, 'weights', 'best_weights.pt')
            if self.best_acc_epoch in self.full_eval_ok:
                self.print_log(f'Best epoch {self.best_acc_epoch} was already evaluated with full '
                               f'metrics in this run: no final re-evaluation needed.')
            else:
                # e.g. the best epoch was evaluated before a resume, or its full metrics failed
                best_weights = torch.load(best_path, map_location=f'cuda:{self.output_device}',
                                          weights_only=False)
                if isinstance(self.model, nn.DataParallel):
                    best_weights = OrderedDict((f'module.{k}', v) for k, v in best_weights.items())
                self.model.load_state_dict(best_weights)
                self.print_log(f'Running final evaluation using best epoch: {self.best_acc_epoch}')
                self.eval(self.best_acc_epoch - 1, full_metrics=True, force=True)

            sel = ('val action-only top-1' if self.arg.select_by == 'action_acc'
                   else 'val window top-1')
            self.print_log(f'Best accuracy: {self.best_acc}  (selected by {sel})')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(f'Model total number of params: {count_params(self.model)}')
            total = self.total_train_time + self.total_eval_time
            self.print_log(f'Total training time: {format_duration(self.total_train_time)}, '
                           f'evaluation time: {format_duration(self.total_eval_time)}, '
                           f'total: {format_duration(total)}')
            write_summary(self.run_dir, [
                f'best epoch: {self.best_acc_epoch}',
                f'best accuracy: {self.best_acc} (selected by {sel})',
                f'best weights: {best_path}',
                f'eval files: eval_AP_epoch{self.best_acc_epoch}.txt, '
                f'eval_epoch{self.best_acc_epoch}.txt',
                f'train time: {format_duration(self.total_train_time)}',
                f'eval time: {format_duration(self.total_eval_time)}'])

        elif self.arg.phase == 'test':
            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')
            self.print_log(f'Model:   {self.arg.model}')
            self.print_log(f'Weights: {self.arg.weights}')
            self.eval(epoch=0, full_metrics=True)
            self.print_log(f'Done. Evaluation time: {format_duration(self.total_eval_time)}')
            write_summary(self.run_dir, [
                f'weights: {self.arg.weights}',
                'eval files: eval_AP_epoch1.txt, eval_epoch1.txt',
                f'eval time: {format_duration(self.total_eval_time)}'])


def main():
    parser = get_parser()
    p = parser.parse_args()
    if p.config is not None:
        with open(p.config, 'r', encoding='utf-8-sig') as f:   # -sig: also a file saved with a BOM
            default_arg = yaml.load(f, Loader=yaml.SafeLoader)
        key = vars(p).keys()
        for k in default_arg.keys():
            if k not in key:
                print('WRONG ARG:', k)
                assert (k in key)
        parser.set_defaults(**default_arg)
    arg = parser.parse_args()
    check_num_layers(arg)
    check_ablation(arg)
    if arg.phase == 'train':
        if int(arg.eval_interval) < 1 or int(arg.save_interval) < 1:
            raise ValueError('eval_interval and save_interval must be >= 1.')
        if int(arg.eval_start) > int(arg.num_epoch):
            raise ValueError(f'eval_start = {arg.eval_start} > num_epoch = {arg.num_epoch}: '
                             'no epoch would be evaluated.')
    if arg.half and int(arg.amp_opt_level) != 1:
        raise ValueError('--half needs amp_opt_level 1: the evaluation (forward_online) bypasses the '
                         'input casts that apex adds to forward() at levels 2 and 3.')
    init_seed(arg.seed)
    archive_old_work_dir(arg)
    processor = Processor(arg)
    processor.start()


if __name__ == '__main__':
    main()
