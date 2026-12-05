"""
Chạy thử MS-G3D + SSNetV2 trên CPU (laptop không có GPU NVIDIA).

Cách chạy (VS Code: Terminal > New Terminal, đứng ở thư mục CD\\CD):
    python demo_cpu.py                         # model PKU-MMD p1 S122_L5, video 0002-L, 300 frame
    python demo_cpu.py --video 0291-M --frames 500
    python demo_cpu.py --weights pkummd-p2/S111_L7
    python demo_cpu.py --batch 1 --frames 30   # đo tốc độ kiểu online (mỗi frame 1 cửa sổ)
    python demo_cpu.py --check-all             # nạp thử toàn bộ 20 file best_weights.pt

Script chỉ ĐỌC file (skeleton + weights), không ghi gì ra thư mục.
Cách cắt cửa sổ và cách gọi model 2 lần (lần 1 lấy s_pred, lần 2 dự đoán hành động)
giống main_pku.py (hàm eval). Kết quả là dự đoán thô từng frame, CHƯA qua bước hiệu chỉnh
(postprocess.py), và thư mục này không có nhãn PKU-MMD nên không tính được F1/mAP.
"""
import argparse
import os
import re
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
CK_ROOT = os.path.join(ROOT, 'checkpoints&weights', 'checkpoints&weights')
SKEL_DIR = os.path.join(ROOT, 'Skeleton', 'PKU_Skeleton_Renew')
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import model.msg3d_ssnetv2 as msg3d  # noqa: E402


def read_config(name):
    with open(os.path.join(ROOT, 'config', name), encoding='utf-8') as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def parse_weight_dir(rel):
    """'pkummd-p1/S122_L5' hoặc 'oad/oad_64/W64_S122_L4' -> (bộ dữ liệu, cửa sổ, stride, số tầng SSNet)."""
    rel = rel.replace('\\', '/').strip('/')
    m = re.fullmatch(r'(?:W(\d+)_)?S(\d)(\d)(\d)_L(\d+)', rel.split('/')[-1])
    if m is None:
        raise ValueError(f'Không đọc được tên thư mục weights: {rel}')
    kind = 'oad' if rel.startswith('oad') else 'pku'
    window = int(m.group(1)) if m.group(1) else 128  # PKU-MMD dùng cửa sổ 128 frame
    stride = tuple(int(m.group(i)) for i in (2, 3, 4))
    return rel, kind, window, stride, int(m.group(5))


def build_model(rel):
    rel, kind, window, stride, layers = parse_weight_dir(rel)
    cfg = read_config('oad.yaml' if kind == 'oad' else 'pku_p1.yaml')
    msg3d.TEMPORAL_STRIDE = stride  # S122 -> (1, 2, 2); phải khớp với lúc train
    if msg3d.expected_num_layers(window, stride) != layers:
        raise ValueError(f'{rel}: W={window}, stride={stride} không khớp L={layers}')
    args = dict(cfg['model_args'], num_layers=layers)
    net = msg3d.Model(**args)
    path = os.path.join(CK_ROOT, *rel.split('/'), 'weights', 'best_weights.pt')
    state = torch.load(path, map_location='cpu', weights_only=False)
    state = OrderedDict((k.split('module.')[-1], v) for k, v in state.items())
    net.load_state_dict(state, strict=True)
    return net.eval(), kind, window, args['num_person']


def all_weight_dirs():
    rels = []
    for ds in ('pkummd-p1', 'pkummd-p2'):
        rels += [f'{ds}/{d}' for d in sorted(os.listdir(os.path.join(CK_ROOT, ds)))]
    for w in ('oad_32', 'oad_64', 'oad_128'):
        rels += [f'oad/{w}/{d}' for d in sorted(os.listdir(os.path.join(CK_ROOT, 'oad', w)))]
    return rels


def check_all():
    rels, ok = all_weight_dirs(), 0
    for rel in rels:
        try:
            net, _, window, persons = build_model(rel)
            logits, s = net(torch.randn(1, 3, window, 25, persons), None)
            print(f'  OK   {rel:<24} W={window:<3} -> logits {tuple(logits.shape)}, s {tuple(s.shape)}')
            ok += 1
        except Exception as e:  # in ra lỗi rồi kiểm tra bộ tiếp theo
            print(f'  LỖI  {rel}: {type(e).__name__}: {e}')
    print(f'=> {ok}/{len(rels)} bộ weights nạp được và chạy được trên CPU')


def run_video(rel, video, n_frames, batch):
    net, kind, window, _ = build_model(rel)
    if kind != 'pku':
        sys.exit('Thư mục này chỉ có skeleton PKU-MMD; weights OAD chỉ kiểm tra được bằng --check-all.')
    t0 = time.perf_counter()
    data = np.loadtxt(os.path.join(SKEL_DIR, f'{video}.txt'))  # (T, 150) = 2 người x 25 khớp x (x, y, z)
    print(f'Video {video}: {len(data)} frame (đọc file {time.perf_counter() - t0:.1f} s) | weights {rel}')
    max_distance = float(window)
    # Như main_pku.py: cửa sổ đầu tiên kết thúc ở frame window-1 (không đệm đầu video)
    ends = list(range(window - 1, min(len(data), window - 1 + n_frames)))

    def make_window(end):
        w = data[end - window + 1:end + 1].reshape(-1, 2, 25, 3)  # yaw = pitch = roll = 0 -> không xoay
        return np.transpose(w, (3, 0, 2, 1))  # (C, T, V, M)

    preds, st_carry = [], None
    t0 = time.perf_counter()
    for b in range(0, len(ends), batch):
        e = ends[b:b + batch]
        x = torch.from_numpy(np.stack([make_window(k) for k in e]).astype(np.float32))
        _, s_pred = net(x, None)                  # lần 1: ước lượng khoảng cách s
        sp = s_pred.reshape(-1)
        prev = torch.empty_like(sp)
        prev[1:] = sp[:-1]                        # mỗi cửa sổ dùng s của cửa sổ ngay trước nó
        prev[0] = 1.0 / max_distance if st_carry is None else st_carry
        out, _ = net(x, prev.reshape(-1, 1))      # lần 2: dự đoán hành động
        st_carry = sp[-1].clone()
        conf, cls = torch.softmax(out, dim=1).max(dim=1)
        preds += list(zip(e, cls.tolist(), conf.tolist()))
    dt = time.perf_counter() - t0
    per_frame = dt / len(ends)
    print(f'Tốc độ (batch {batch}): {per_frame * 1000:.0f} ms/frame = {1 / per_frame:.1f} frame/s; '
          f'cả video {len(data)} frame ước tính ~{per_frame * len(data) / 60:.1f} phút')

    segs = []  # gộp các frame liên tiếp có cùng lớp dự đoán
    for f, c, p in preds:
        if segs and segs[-1][2] == c:
            segs[-1][1] = f
            segs[-1][3].append(p)
        else:
            segs.append([f, f, c, [p]])
    print('Dự đoán thô từng frame (lớp 0 = nền, 1..51 = hành động PKU-MMD):')
    for a, z, c, ps in segs[:40]:
        print(f'  frame {a:>5} - {z:<5}  lớp {c:>2}   độ tin cậy TB {np.mean(ps):.2f}')
    if len(segs) > 40:
        print(f'  ... còn {len(segs) - 40} đoạn nữa')


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    p = argparse.ArgumentParser(description='Chạy thử MS-G3D + SSNetV2 trên CPU')
    p.add_argument('--weights', default='pkummd-p1/S122_L5',
                   help='thư mục con trong checkpoints&weights/checkpoints&weights')
    p.add_argument('--video', default='0002-L', help='tên file trong Skeleton/PKU_Skeleton_Renew (bỏ .txt)')
    p.add_argument('--frames', type=int, default=300, help='số frame cần dự đoán')
    p.add_argument('--batch', type=int, default=16, help='số cửa sổ chạy cùng lúc (1 = đúng kiểu online)')
    p.add_argument('--check-all', action='store_true', help='nạp thử toàn bộ best_weights.pt')
    a = p.parse_args()
    torch.set_grad_enabled(False)
    print(f'PyTorch {torch.__version__} | CPU {torch.get_num_threads()} luồng | có GPU CUDA: {torch.cuda.is_available()}')
    if a.check_all:
        check_all()
    else:
        run_video(a.weights, a.video, a.frames, a.batch)


if __name__ == '__main__':
    main()
