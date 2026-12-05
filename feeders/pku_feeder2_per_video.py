import os
import re
import pickle

import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm


def load_split_ids(split_path):
    with open(split_path, 'r') as f:
        lines = f.read().splitlines()

    train_ids, val_ids = [], []
    current = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if "Training" in line:
            current = train_ids
        elif "Validation" in line:
            current = val_ids
        elif current is not None:
            items = [item.strip().rstrip(',')
                     for item in line.split(',') if item.strip()]
            current.extend(items)

    return set(train_ids), set(val_ids)


def _angle_deg(v, name):
    if v is None or v == "":
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(v))
        val = float(m.group(1)) if m else 0.0
        print(f"[pku_feeder2_per_video] WARNING: non-numeric {name}={v!r}; "
              f"using {val}. Fix this in your config.")
        return val


def get_rotation_matrix(yaw=0, pitch=0, roll=0):
    yaw = np.radians(_angle_deg(yaw, "yaw"))
    pitch = np.radians(_angle_deg(pitch, "pitch"))
    roll = np.radians(_angle_deg(roll, "roll"))

    R_yaw = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])

    R_pitch = np.array([
        [1, 0, 0],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch), np.cos(pitch)]
    ])

    R_roll = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1]
    ])

    return R_yaw @ R_pitch @ R_roll


def parse_filename(filename):
    base = os.path.basename(filename)
    m = re.match(r"(\d+)-([A-Za-z])(?:\.txt)?$", base)
    if m:
        file_id_str, view_char = m.groups()
        return int(file_id_str), view_char.upper()
    base_no_ext = os.path.splitext(base)[0]
    m2 = re.match(r"(\d+)", base_no_ext)
    if m2:
        return int(m2.group(1)), "X"
    return 0, "X"


class Feeder(Dataset):
    def __init__(self, data_dir, label_dir, length_dir, split_path,
                 window_size=255, stride=50, mode='train',
                 yaw=0, pitch=0, roll=0,
                 label_agg='last',
                 pad_start=False, pad_mode='edge',
                 return_fwd_distance=False, max_stride=None,
                 seed=None, random_choose=False, random_shift=False, random_move=False,
                 normalization=False, debug=False, use_mmap=True):

        self.debug = debug

        assert mode in ['train', 'val'], "Mode must be 'train' or 'val'"

        assert label_agg in ('none', 'mode', 'majority', 'center', 'first', 'last')
        self.label_agg = 'mode' if label_agg == 'majority' else label_agg

        self.data_dir = data_dir
        self.label_dir = label_dir
        self.length_dir = length_dir
        self.window_size = window_size
        self.stride = stride
        self.mode = mode

        assert pad_mode in ('edge', 'zero'), "pad_mode must be 'edge' or 'zero'"
        self.pad_start = bool(pad_start)
        self.pad_mode = pad_mode

        self.return_fwd_distance = return_fwd_distance
        self.max_stride = max_stride if max_stride is not None else window_size

        train_ids, val_ids = load_split_ids(split_path)
        self.allowed_ids = train_ids if mode == 'train' else val_ids

        self.data = None
        self.label = None
        self.windows = []
        self.rotation_matrix = get_rotation_matrix(
            yaw=yaw, pitch=pitch, roll=roll)

        self.load_data()

    def load_data(self):
        self.video_data = []
        self.video_label = []
        self.video_length = []
        self.video_names = []
        file_frame_counts = []

        file_list = sorted([f for f in os.listdir(
            self.data_dir) if f.endswith('.txt')])

        n_too_short = 0

        for fname in tqdm(file_list, desc=f"Loading {self.mode} samples"):
            video_name = fname.replace('.txt', '')
            file_id_num, view_char = parse_filename(fname)

            allowed = False
            if self.allowed_ids is None:
                allowed = True
            else:
                try:
                    if (int(file_id_num) in self.allowed_ids) or (video_name in self.allowed_ids):
                        allowed = True
                except Exception:
                    if video_name in self.allowed_ids:
                        allowed = True

            if not allowed:
                continue

            data_path = os.path.join(self.data_dir, fname)
            label_path = os.path.join(self.label_dir, f"{video_name}.pkl")
            length_path = os.path.join(self.length_dir, f"{video_name}.pkl")

            data = np.loadtxt(data_path)

            try:
                with open(label_path) as f:
                    _sample_name, label = pickle.load(f)
            except:
                with open(label_path, 'rb') as f:
                    _sample_name, label = pickle.load(
                        f, encoding='latin1')

            try:
                with open(length_path) as f:
                    length = pickle.load(f)
            except:
                with open(length_path, 'rb') as f:
                    length = pickle.load(f, encoding='latin1')

            label = np.asarray(label, dtype=np.int64).reshape(-1)
            length = np.asarray(length).reshape(-1)

            if data.shape[0] != label.shape[0]:
                raise ValueError(
                    f"Frame count mismatch for {fname}: data frames = {data.shape[0]}, label frames = {label.shape[0]}"
                )
            if length.shape[0] != data.shape[0]:
                raise ValueError(
                    f"Length count mismatch for {fname}: data frames = {data.shape[0]}, length frames = {length.shape[0]}"
                )

            if data.shape[0] < self.window_size:
                n_too_short += 1
                continue

            self.video_data.append(data)
            self.video_label.append(label)
            self.video_length.append(length)
            self.video_names.append(video_name)
            file_frame_counts.append(data.shape[0])

        if len(self.video_data) == 0:
            raise RuntimeError(
                "No files loaded — check data_dir, label_dir and split ids "
                f"(window_size={self.window_size} dropped {n_too_short} short videos).")

        if n_too_short:
            print(f"[pku_feeder2_per_video] {n_too_short} video(s) shorter than "
                  f"window_size={self.window_size} were dropped.")

        self.file_frame_counts = np.array(file_frame_counts, dtype=np.int64)

        if self.debug:
            keep, total = 0, 0
            for count in self.file_frame_counts:
                keep += 1
                total += int(count)
                if total >= 1000:
                    break
            self.video_data = self.video_data[:keep]
            self.video_label = self.video_label[:keep]
            self.video_length = self.video_length[:keep]
            self.video_names = self.video_names[:keep]
            self.file_frame_counts = self.file_frame_counts[:keep]

        self.windows = []
        self.window_to_video_idx = []
        first_start = 0
        if self.pad_start:
            n_back = (self.window_size - 1) // self.stride
            first_start = -n_back * self.stride
        for video_idx, num_frames in enumerate(self.file_frame_counts):
            for start in range(first_start,
                               int(num_frames) - self.window_size + 1, self.stride):
                self.windows.append(start)
                self.window_to_video_idx.append(video_idx)

        self.windows = np.array(self.windows, dtype=np.int64)
        self.window_to_video_idx = np.array(self.window_to_video_idx, dtype=np.int64)

        self.window_starts = self.windows
        self.window_endpoints = self.windows + self.window_size - 1
        self.window_real_lengths = np.minimum(
            self.window_endpoints + 1, self.window_size).astype(np.int64)
        self.sample_name = [
            f"{self.video_names[int(v)]}_{int(s):06d}"
            for v, s in zip(self.window_to_video_idx, self.windows)
        ]


        self.window_labels = []
        for window_idx, start in enumerate(self.windows):
            video_idx = int(self.window_to_video_idx[window_idx])
            _, label_window, _ = self.window_arrays(video_idx, int(start))
            if self.label_agg == 'none':
                out_label = label_window.astype(np.int64)
            elif self.label_agg == 'first':
                out_label = np.int64(label_window[0])
            elif self.label_agg == 'center':
                out_label = np.int64(label_window[len(label_window) // 2])
            elif self.label_agg == 'last':
                out_label = np.int64(label_window[-1])
            elif self.label_agg == 'mode':
                if label_window.size == 0:
                    out_label = np.int64(0)
                else:
                    counts = np.bincount(label_window.astype(np.int64))
                    out_label = np.int64(np.argmax(counts))
            else:
                out_label = label_window.astype(np.int64)

            self.window_labels.append(out_label)

        self.window_labels = np.array(self.window_labels)

    def window_arrays(self, video_idx, start):
        video_data = self.video_data[video_idx]
        video_label = self.video_label[video_idx]
        end = start + self.window_size
        lo = max(start, 0)
        n_pad = lo - start
        n_real = self.window_size - n_pad
        if not 0 <= n_pad < self.window_size:
            raise ValueError(
                f"window start {start} would pad {n_pad} of {self.window_size} frames "
                f"(endpoint {start + self.window_size - 1} < 0). The window "
                "enumeration must never produce a negative endpoint.")

        data_window = video_data[lo:end]
        label_window = video_label[lo:end]
        if n_pad > 0:
            if self.pad_mode == 'edge':
                head = np.repeat(video_data[:1], n_pad, axis=0)
            else:
                head = np.zeros((n_pad,) + video_data.shape[1:], dtype=video_data.dtype)
            data_window = np.concatenate([head, data_window], axis=0)
            label_window = np.concatenate(
                [np.repeat(video_label[:1], n_pad), label_window], axis=0)
        return data_window, label_window, n_real

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        video_idx = int(self.window_to_video_idx[idx])
        start = int(self.windows[idx])
        end = start + self.window_size

        video_label = self.video_label[video_idx]

        data_window, label_window, n_real = self.window_arrays(video_idx, start)
        total_len = self.video_length[video_idx][start + self.window_size - 1]

        out_label = self.window_labels[idx]

        last_class = label_window[-1]
        distance = 1
        for i in range(len(label_window) - 2, -1, -1):
            if label_window[i] == last_class:
                distance += 1
            else:
                break
        distance = min(distance, n_real)

        data_window = data_window.reshape(-1, 2, 25, 3)
        data_window = data_window @ self.rotation_matrix
        data_window = np.transpose(data_window, (3, 0, 2, 1))
        data_window = np.ascontiguousarray(data_window, dtype=np.float32)

        if not self.return_fwd_distance:
            return data_window, out_label, distance, total_len, idx

        scan_limit = min(len(video_label), end + self.max_stride)

        fwd_distance = 0
        i = end
        while i < scan_limit and video_label[i] == last_class:
            fwd_distance += 1
            i += 1

        return (
            data_window,
            out_label,
            distance,
            total_len,
            idx,
            fwd_distance,
        )

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:]
                     for i, l in enumerate(self.window_labels)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)
