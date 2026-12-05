# Ablation SSNetV2 (Bảng 1 trong paper)

Mỗi variant = đúng thiết lập của model đầy đủ (f), chỉ khác **cách chọn tầng** (`select_mode`),
**nhiễu GT** (`gt_noise`) và **trọng số hai nhánh** (`dual_lambda`, `dual_beta`).

| Dòng | File config | `select_mode` | `gt_noise` | `dual_lambda` | `dual_beta` | Ý nghĩa |
|---|---|---|---|---|---|---|
| (a) | `*_a_hard_gtnoise.yaml` | `hard` | 0.5 | 0 | 0 | Chọn cứng như SSNet [2]; 1 nhánh GT + nhiễu |
| (b) | `*_b_gate_gtnoise.yaml` | `gate` | 0.5 | 0 | 0 | Chỉ scale gate (soft selection); 1 nhánh GT + nhiễu |
| (d) | `*_d_attngate_gtnoise.yaml` | `attn_gate` | 0.5 | 0 | 0 | Attention gate; 1 nhánh GT + nhiễu |
| (e) | `*_e_attngate_noKL.yaml` | `attn_gate` | 0 | 1 | 0 | Attention gate; GT + estimate, bỏ KL |
| (f) | `*_f_full.yaml` | `attn_gate` | 0 | 1 | 1 | Bản đầy đủ: **đã train rồi**, chỉ dùng để test lại |
| (c) | `*_c_attn_only.yaml` | `attn` | 0 | 1 | 1 | Chỉ attention; s không dùng để chọn tầng nên 2 nhánh trùng nhau, KL = 0 |
| (d0) | `pku_p1_d0_attngate_gtclean.yaml` | `attn_gate` | 0 | 0 | 0 | Tùy chọn: attention gate; 1 nhánh GT sạch |

Mỗi bước chỉ đổi một yếu tố:

| So sánh | Yếu tố được cô lập |
|---|---|
| (a) → (b) | soft vs hard (cùng cách train) |
| (b) → (d) | attention score (cùng cách train) |
| (d) → (e) | cách train: bỏ nhiễu **và** thêm nhánh estimate (kéo theo tổng trọng số CE ×2) |
| (d) → (d0) → (e) | tách (d) → (e) thành: tác dụng của nhiễu, rồi tác dụng của nhánh estimate |
| (e) → (f) | KL |
| (c) ↔ (e) | có cần gate theo distance không: cả hai đều không có KL hiệu dụng, cùng 2×CE, chỉ khác gate |

(b) cũ (`gate`, GT + estimate + KL) không cô lập được soft vs hard vì cách train khác (a), nên đã chuyển vào
`_unused/` và không dùng nữa.

## Tập dữ liệu và thứ tự chạy

| Tập | `*` | Variant | Thiết lập |
|---|---|---|---|
| PKU-MMD phase 1 | `pku_p1` | a, b, c, d, e (+ d0 nếu kịp) | stride 1/1/1, cửa sổ 128, 7 tầng |
| PKU-MMD phase 2 | `pku_p2` | a, d (b nếu kịp) | stride 1/1/1, cửa sổ 128, 7 tầng; dữ liệu và train stride (20) theo `config/pku_p2.yaml` |
| OAD | `oad` | a, d bắt buộc; b, c, e nếu kịp | stride 1/1/2, cửa sổ 64, 5 tầng |

Optimizer, LR, số epoch, seed (137), cách chọn checkpoint (`select_by: window_acc`)… giữ nguyên như
`config/pku_p1.yaml`, `config/pku_p2.yaml` và `config/oad.yaml`. Theo checkpoint của (f): PKU dùng SGD,
LR 0.005, giảm LR ở epoch 30/40; OAD dùng Adam, LR 0.001, giảm LR ở epoch 60/85.

**Trước khi train:** test lại (f) bằng chính các file `*_f_full.yaml` (`--phase test --weights <best_weights.pt>`)
và kiểm tra ra đúng số trong paper (PKU phase 1: mAPa@0.5 = 72.9 ở X = 0). Riêng phase 2: paper ghi train
stride 15 nhưng `config/pku_p2.yaml` ghi 20. Kiểm tra (f) phase 2 đã được train với giá trị nào và sửa cho
khớp (trong `pku_p2_*.yaml` và trong paper).

## Cách chạy (máy có GPU, đứng ở thư mục `CD/CD`)

### Bước 0: test lại (f) — bắt buộc trước khi train

Đường dẫn có ký tự `&` nên phải để trong dấu nháy. Ở phase test, code ghi kết quả vào `eval_AP_epoch1.txt`
(số 1 là quy ước của code, không phải epoch thật); OAD ghi thêm `eval_epoch1.txt`.

```bash
python main_pku.py --config ./config/ablation/pku_p1_f_full.yaml --phase test \
  --weights "./checkpoints&weights/checkpoints&weights/pkummd-p1/S111_L7/weights/best_weights.pt"
python correction_pku.py ./work_dir/ablation/pkummd-p1/f_full/eval_AP_epoch1.txt --x-pct 0,30

python main_pku.py --config ./config/ablation/pku_p2_f_full.yaml --phase test \
  --weights "./checkpoints&weights/checkpoints&weights/pkummd-p2/S111_L7/weights/best_weights.pt"
python correction_pku.py ./work_dir/ablation/pkummd-p2/f_full/eval_AP_epoch1.txt --x-pct 0,30

python main_oad.py --config ./config/ablation/oad_f_full.yaml --phase test \
  --weights "./checkpoints&weights/checkpoints&weights/oad/oad_64/W64_S112_L5/weights/best_weights.pt"
python correction_oad.py ./work_dir/ablation/oad/f_full/eval_AP_epoch1.txt --x-pct 0,30
```

Kiểm tra:
- `log.txt` **không** có dòng `Can not find these weights` hay `Ignore shape-mismatched`. Nếu có, weights
  chỉ được nạp một phần (code không báo lỗi), nên số sẽ sai.
- Số khớp paper: PKU phase 1 mAPa@0.5 = 72.9 (X = 0), F1@0.5 = 69.2 (X = 30%); phase 2 F1@0.5 = 33.0
  (X = 30%); OAD SL = 0.744 (X = 0), EL = 0.876 (X = 30%).

Đã kiểm tra trên laptop: các checkpoint (f) có đúng 7 tầng SSNet (PKU phase 1, 2) và 5 tầng (OAD), khớp
`num_layers` của các file `*_f_full.yaml`.

### Bước 1: train các variant

Mỗi lần chạy (train hoặc test) tự lưu lại đầy đủ thông tin trong
`<work_dir>/run_record/<phase>_<thời điểm>/`: `command.txt` (lệnh, phiên bản Python/PyTorch/CUDA, GPU),
`config_input.yaml` (file config đúng như truyền vào), `config_resolved.yaml` (mọi tham số sau khi gộp),
`code/` (main, model/, feeders/, graph/, utils, metric, correction), `sha256.txt`, `log.txt` (chỉ của lần
chạy này) và `summary.txt` (epoch tốt nhất, accuracy, file eval, thời gian). Weights và checkpoint vẫn được
lưu mỗi epoch trong `weights/` và `checkpoints/` (`save_interval: 1`), cùng `weights/best_weights.pt`.

Train lại một variant mà `work_dir` đã có dữ liệu (không truyền `--checkpoint`): thư mục cũ được **đổi tên**
thành `<work_dir>__prev_<thời điểm>`, không bị xóa và không bị ghi nối. Khi train tiếp từ checkpoint
(`--checkpoint .../checkpoint-N-....pt`), code giữ nguyên `work_dir`.

Dung lượng: mỗi epoch khoảng 42 MB (checkpoint + weights), nên PKU (50 epoch) cần khoảng 2,1 GB mỗi variant,
OAD (100 epoch) cần khoảng 5,6 GB mỗi variant.

```bash
python main_pku.py --config ./config/ablation/pku_p1_a_hard_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p1_b_gate_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p1_d_attngate_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p1_c_attn_only.yaml
python main_pku.py --config ./config/ablation/pku_p1_e_attngate_noKL.yaml
python main_pku.py --config ./config/ablation/pku_p2_a_hard_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p2_d_attngate_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p2_b_gate_gtnoise.yaml   # nếu kịp
```

OAD: giống hệt, thay `main_pku.py` bằng `main_oad.py` và `pku_p1_` bằng `oad_`.

Kết quả nằm trong `./work_dir/ablation/<pkummd-p1|pkummd-p2|oad>/<tên variant>/`. Cuối log có dòng
`Epoch number: N` (epoch tốt nhất). Sau đó chạy bước hiệu chỉnh với X = 30%:

```bash
python correction_pku.py ./work_dir/ablation/pkummd-p1/a_hard_gtnoise/eval_AP_epochN.txt --x-pct 0,30
python correction_oad.py ./work_dir/ablation/oad/a_hard_gtnoise/eval_AP_epochN.txt --x-pct 0,30
```

Trong Bảng 1: mAPa@0.5, 2D-AP, SL-Score và accuracy lấy ở X = 0; F1@0.5 và EL-Score lấy ở X = 30%.

## Code đã thêm (mặc định giữ nguyên hành vi cũ)

- `model/ssnet2_att_dropout_fast.py`
  - Thêm `select_mode` với 4 giá trị: `attn_gate` (mặc định, như cũ), `gate`, `attn`, `hard`.
  - Thêm `gt_noise`: nhiễu đều ±`gt_noise` trong không gian log2 (tức là trên chỉ số tầng), cộng vào
    s thật **chỉ ở nhánh GT, chỉ lúc train**. Nhãn hồi quy s luôn là s thật, không bị nhiễu.
  - Luật `hard` theo SSNet [2]: lấy tầng đầu tiên có cửa sổ ≥ s + 1, rồi lấy trung bình đều các tầng
    từ 1 tới tầng đó (SSNet, Eq. 3). Nếu không tầng nào đủ dài thì dùng hết các tầng. Tập tầng này trùng
    với tập tầng có scale gate > 0.5, nên (a) → (b) chỉ khác ở chỗ cứng hay mềm.
- `model/msg3d_ssnetv2.py`: thêm `select_mode`, `gt_noise`, `temporal_stride` vào `model_args`.
  Có `temporal_stride` thì không cần sửa tay `TEMPORAL_STRIDE` nữa.
- `main_pku.py`, `main_oad.py`
  - Kiểm tra số tầng theo `temporal_stride` của config.
  - Ghi `select_mode` và `gt_noise` ra log.
  - Báo lỗi nếu đặt `gt_noise` mà `dual: 0`.

Các variant "1 nhánh" (a), (b), (d), (d0) chạy bằng đường train 2 nhánh với `dual_lambda = dual_beta = 0`,
nên nhánh tự đoán có trọng số 0. Nhờ vậy mọi variant dùng **cùng một loss hồi quy** (Huber trong không
gian log), chỉ khác đúng phần đang ablation.

## Lưu ý khi viết paper

- SSNet [2] không ghi kiểu và độ lớn của nhiễu ("random outlier noise"). Ở đây dùng nhiễu đều ±0.5 trong
  log2 (tức tối đa lệch nửa tầng), và (a), (b), (d) dùng chung mức nhiễu này. Nên ghi rõ điều này trong paper.
- Checkpoint được chọn theo window accuracy trên tập test (`select_by: window_acc`, giống (f)). Nên ghi rõ
  trong paper.
- Nhiễu bị kẹp ở biên (s ∈ [0, 1], log2 ≥ 0) nên với action dài (d − 1 > 64 frame trên PKU) nó không đổi được
  tập tầng; ±0.5 là mức danh nghĩa.
- s chỉ được giám sát trên cửa sổ action (Huber có mask), nên trên background s_pred tùy ý. (e), (f) thấy giá
  trị này lúc train qua nhánh estimate, còn (a), (b), (d) thì không: đây là một phần của khác biệt (d) → (e).
- Với (a), (b), (d), (d0) (λ = 0), `acc` train trên TensorBoard là của nhánh estimate (không được train), chỉ
  là hiển thị; checkpoint và kết quả test đều tính đúng.
- `count_params` vẫn đếm `scale_attention` (~4.7k tham số) ở (a), (b) dù không dùng.
- Bản sao code trước khi sửa: `_backup_before_ablation_20261119/`.
