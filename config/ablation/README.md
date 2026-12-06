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
| (c) | `*_c_attn_only.yaml` | `attn` | 0 | 1 | 1 | **Không chạy.** Chỉ attention; s không dùng để chọn tầng nên 2 nhánh trùng nhau, KL = 0 |
| (d0) | `pku_p1_d0_attngate_gtclean.yaml` | `attn_gate` | 0 | 0 | 0 | **Không chạy.** Attention gate; 1 nhánh GT sạch |

Quyết định ngày 2026-12-06: mỗi tập train đúng 4 variant **(a), (b), (d), (e)**, để Bảng 1 có cùng các dòng trên
cả ba tập; (f) lấy từ kết quả đã có. Tổng 12 lần train. (c) và (d0) bỏ vì không đủ thời gian; config vẫn giữ lại.

Mỗi bước chỉ đổi một yếu tố:

| So sánh | Yếu tố được cô lập |
|---|---|
| (a) → (b) | soft vs hard (cùng cách train) |
| (b) → (d) | attention score (cùng cách train) |
| (d) → (e) | cách train: bỏ nhiễu **và** thêm nhánh estimate (kéo theo tổng trọng số CE ×2) |
| (e) → (f) | KL |
| (d) → (d0) → (e) | (không chạy) tách (d) → (e) thành: tác dụng của nhiễu, rồi tác dụng của nhánh estimate |
| (c) ↔ (e) | (không chạy) có cần gate theo distance không: cả hai đều không có KL hiệu dụng, cùng 2×CE, chỉ khác gate |

(b) cũ (`gate`, GT + estimate + KL) không cô lập được soft vs hard vì cách train khác (a), nên đã chuyển vào
`_unused/` và không dùng nữa.

## Tập dữ liệu và thứ tự chạy

| Tập | `*` | Variant | Thiết lập |
|---|---|---|---|
| PKU-MMD phase 1 | `pku_p1` | a → d → e → b (mỗi run khoảng 2,2 ngày) | stride 1/1/1, cửa sổ 128, 7 tầng, train stride 45 |
| PKU-MMD phase 2 | `pku_p2` | a → d → e → b | stride 1/1/1, cửa sổ 128, 7 tầng, train stride 15 |
| OAD | `oad` | a, b, d, e (mỗi run khoảng 1 giờ) | stride 1/1/2, cửa sổ 64, 5 tầng, train stride 10 |

Optimizer, LR, số epoch, seed (137), cách chọn checkpoint (`select_by: window_acc`)… giữ nguyên như
`config/pku_p1.yaml`, `config/pku_p2.yaml` và `config/oad.yaml`. Theo checkpoint của (f): PKU dùng SGD,
LR 0.005, giảm LR ở epoch 30/40; OAD dùng Adam, LR 0.001, giảm LR ở epoch 60/85.

**Đừng train bằng các config gốc** `config/pku_p1.yaml`, `pku_p2.yaml`, `oad.yaml`: chúng không ghi `temporal_stride`
nên dùng stride mặc định 1/2/2 (PKU 5 tầng, OAD 4 tầng), không phải thiết lập của bài (PKU stride 1/1/1, 7 tầng;
OAD stride 1/1/2, 5 tầng); `pku_p2.yaml` còn ghi train stride 20. Chỉ dùng các file trong `config/ablation/`.

Để tiết kiệm thời gian (2026-12-06): các config PKU (P1, P2) dùng `eval_start: 30`, nên chỉ test ở epoch 30, 40, 50
và chọn epoch tốt nhất trong ba epoch này (mỗi lần test P1 trước đây mất khoảng 4,5 giờ, nay khoảng 2,3 giờ, xem
dưới). Loss, LR và dữ liệu train không đổi. Riêng thứ tự trộn dữ liệu của các epoch sau một lần test thì phụ thuộc
số lần test đã chạy (mỗi lần test lấy một số từ bộ sinh ngẫu nhiên của PyTorch), nên khác với lịch test ở epoch
10, 20; tác dụng giống như đổi seed trộn dữ liệu. Mọi variant ablation dùng cùng lịch này nên so sánh giữa chúng
vẫn công bằng. Để tiết kiệm ổ đĩa, weights chỉ được lưu ở các epoch có test (xem mục dung lượng bên dưới); muốn
test lại epoch 10, 20 sau này bằng `--phase test --weights` thì phải train với `--keep-all-weights true`.
Config OAD giữ nguyên.

Đã kiểm tra từ checkpoint của (f) (2026-12-06, đọc `checkpoint-*.pt` trong `checkpoints&weights/`):
- Epoch tốt nhất của (f): P1 = 40, P2 = 40, OAD = 95. Nên `eval_start: 30` không làm khác cách chọn epoch so với (f).
  (f) P1 đã được train với `eval_start: 10` (xem `config.yaml` của run đó); `*_f_full.yaml` ghi 30 chỉ để thống nhất,
  vì chúng chỉ dùng với `--phase test`.
- Số bước mỗi epoch của (f): P1 317850 / 50 = 6357, khớp train stride 45; P2 118750 / 50 = 2375, khớp train
  stride **15** (stride 20 chỉ cho 1788). Vì vậy `pku_p2_*.yaml` đã được sửa từ 20 về 15. `config/pku_p2.yaml`
  (file cũ) vẫn ghi 20: đừng dùng nó làm chuẩn. OAD 23400 / 100 = 234, khớp train stride 10.

## Cách chạy (máy có GPU, đứng ở thư mục `CD/CD`)

### Bước 0: test lại (f) — bắt buộc trước khi train

Đường dẫn có ký tự `&` nên phải để trong dấu nháy. Ở phase test, code ghi kết quả vào `eval_AP_epoch1.txt`
(số 1 là quy ước của code, không phải epoch thật); PKU ghi thêm `eval_frames_epoch1.npz`, OAD ghi thêm
`eval_epoch1.txt`.

Đường dẫn dưới đây là của máy train (`checkpoints&weights/` nằm ngay trong thư mục code). Trên laptop, file zip
giải nén ra hai lớp `checkpoints&weights/checkpoints&weights/`. PKU phase 1 đã test lại trên máy cũ ngày
2026-11-20: mAPa@0.5 = 0.730 ở X = 0 (paper ghi 72.9: chênh 0.1 điểm, mức làm tròn / sai số GPU giữa hai lần
test) và F1@0.5 = 0.692 ở X = 30% (paper 69.2, khớp); kiểm lại bằng `correction_pku.py` ngày 2026-12-06.

Lưu ý: các file `*_f_full.yaml` để `phase: train`, nên **luôn** truyền `--phase test`; quên thì code sẽ đổi tên
thư mục `f_full` cũ và train lại từ đầu.

```bash
python main_pku.py --config ./config/ablation/pku_p1_f_full.yaml --phase test \
  --weights "./checkpoints&weights/pkummd-p1/S111_L7/weights/best_weights.pt"
python correction_pku.py ./work_dir/ablation/pkummd-p1/f_full/eval_AP_epoch1.txt --x-pct 0,30

python main_pku.py --config ./config/ablation/pku_p2_f_full.yaml --phase test \
  --weights "./checkpoints&weights/pkummd-p2/S111_L7/weights/best_weights.pt"
python correction_pku.py ./work_dir/ablation/pkummd-p2/f_full/eval_AP_epoch1.txt --x-pct 0,30

python main_oad.py --config ./config/ablation/oad_f_full.yaml --phase test \
  --weights "./checkpoints&weights/oad/oad_64/W64_S112_L5/weights/best_weights.pt"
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
chạy này) và `summary.txt` (epoch tốt nhất, accuracy, file eval, thời gian). Checkpoint được ghi mỗi epoch
(`save_interval: 1`) nhưng chỉ giữ 2 cái mới nhất; weights giữ ở các epoch có test, epoch cuối và
`weights/best_weights.pt` (xem mục dung lượng).

Train lại một variant mà `work_dir` đã có dữ liệu (không truyền `--checkpoint`): thư mục cũ được **đổi tên**
thành `<work_dir>__prev_<thời điểm>`, không bị xóa và không bị ghi nối. Nếu không đổi tên được, run dừng ngay
và thư mục cũ giữ nguyên. Khi train tiếp từ checkpoint (`--checkpoint .../checkpoint-N-....pt`), code giữ nguyên
`work_dir` và lưu bản `config.yaml` cũ vào `run_record/.../config_previous_run.yaml`.

Từ 2026-12-06:
- Checkpoint của epoch N được lưu **sau** lần test của epoch N, nên khi train tiếp sau một lần dừng, epoch tốt
  nhất đã tìm được không bị mất.
- Mỗi lần test trong lúc train đều ghi đủ file kết quả (`eval_AP_epochN.txt`, PKU thêm `eval_frames_epochN.npz`,
  OAD thêm `eval_epochN.txt`). Vì vậy cuối run không phải test lại epoch tốt nhất (tiết kiệm khoảng 2 giờ mỗi
  run P1). Checkpoint nhớ các epoch đã test đủ, nên kể cả sau một lần resume, nếu file eval của epoch tốt nhất
  còn trong `work_dir` thì cũng không test lại.
- `eval_frames_epochN.npz` (PKU) lưu nhãn dự đoán và độ tin cậy của từng frame, để sau này chạy lại bước hiệu
  chỉnh theo kiểu nhân quả mà không phải test lại (xem mục "Lưu ý khi viết paper"). File này (OAD: `eval_epochN.txt`)
  được ghi trước khi tính metric, nên vẫn còn nếu phần tính metric lỗi.
- **Test nhanh gấp khoảng 2 lần**: trước đây mỗi batch test chạy cả mạng 2 lần trên cùng dữ liệu (lần 1 lấy khoảng
  cách dự đoán, lần 2 lấy nhãn). Đầu hồi quy khoảng cách không dùng khoảng cách đầu vào, nên giờ backbone chạy
  1 lần (`Model.forward_online`). Đã kiểm trên CPU: kết quả giống từng bit với cách cũ (OAD và P1 với trọng số
  epoch 10 của (a)), file `eval_*` giống hệt. Train không đổi.
- **Resume được kiểm tra trước khi chạy**: nếu config khác run đang train tiếp (sai file config: `select_mode`,
  `gt_noise`, LR, stride, batch…), hoặc số bước mỗi epoch không khớp checkpoint (dữ liệu khác), run dừng ngay và
  in ra chỗ khác. Đường dẫn dữ liệu không bị so sánh (có thể khác giữa hai máy). Các file `.py` cũ trong
  `work_dir` được giữ lại trong `run_record/.../previous_run_files/` trước khi bị ghi đè. Một lần resume bị từ chối
  không ghi đè gì trong `work_dir`; chạy `--phase test` cũng không ghi đè `config.yaml` của run train (cấu hình
  của lần test nằm trong `run_record/`).
- Khi resume, `best_weights.pt` được lấy lại từ `weights/weights-<epoch tốt nhất>-*.pt` (cùng trạng thái), phòng khi
  nó bị ghi đè sau thời điểm của checkpoint.
- Checkpoint và weights được ghi vào file tạm rồi mới đổi tên, nên một run bị tắt giữa lúc lưu không để lại file
  hỏng. `eval_start > num_epoch` hoặc `eval_interval < 1` bị báo lỗi ngay lúc bắt đầu, không phải sau khi train xong.

**P1 (a) đã train 10 epoch trên máy cũ** (dừng khi bắt đầu test epoch 10). Train tiếp từ checkpoint epoch 10,
**không** chạy lệnh (a) không có `--checkpoint` (sẽ train lại từ đầu, mất khoảng 9 giờ):

```bash
python main_pku.py --config ./config/ablation/pku_p1_a_hard_gtnoise.yaml \
  --checkpoint ./work_dir/ablation/pkummd-p1/a_hard_gtnoise/checkpoints/checkpoint-10-fwbz8-63570.pt
```

Log phải có `[resume] settings match the run being resumed.`, `[resume] start_epoch -> 10` rồi
`Training epoch: 11, LR: 0.005`. Đã kiểm trên laptop với `config.yaml` và checkpoint thật của (a): mọi tham số
ảnh hưởng tới train đều khớp (chỉ `eval_start` 10 → 30 và `test_batch_size` 128 → 16 khác, không ảnh hưởng train),
`global_step` 63570 = 10 × 6357. Trước khi chạy, kiểm tra không còn tiến trình cũ nào ghi vào thư mục này
(`nvidia-smi`).

Dung lượng (từ 2026-12-06, để máy train không đầy ổ): mỗi run chỉ giữ **2 checkpoint mới nhất** do chính nó ghi
(resume chỉ cần cái mới nhất; file của run cũ, như checkpoint đang resume, không bao giờ bị xóa), và chỉ lưu
`weights-<epoch>-*.pt` ở các epoch có test (epoch tốt nhất luôn nằm trong đó) và epoch cuối, cùng
`best_weights.pt`. Mỗi run PKU còn khoảng 0,15 GB (trước là 2,1 GB), mỗi run OAD khoảng 0,4 GB (trước là 5,6 GB);
cả 12 run khoảng 3 GB thay vì khoảng 39 GB, cộng log TensorBoard (khoảng 70 MB mỗi run P1). Muốn giữ hết như cũ:
thêm `--keep-checkpoints 0 --keep-all-weights true`. Vì vậy, muốn test lại một epoch không có lịch test thì phải
bật `--keep-all-weights true` từ đầu.

Sau khi (a) đã chạy tiếp được vài epoch, có thể xóa tay các file cũ của nó để lấy lại khoảng 0,4 GB:
`checkpoint-1…9-*.pt` và `weights-1…9-*.pt` trong `work_dir/ablation/pkummd-p1/a_hard_gtnoise/` (giữ
`checkpoint-10` cho tới khi có `checkpoint-11`).

Các variant còn lại (train từ đầu):

```bash
python main_pku.py --config ./config/ablation/pku_p1_d_attngate_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p1_e_attngate_noKL.yaml
python main_pku.py --config ./config/ablation/pku_p1_b_gate_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p2_a_hard_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p2_d_attngate_gtnoise.yaml
python main_pku.py --config ./config/ablation/pku_p2_e_attngate_noKL.yaml
python main_pku.py --config ./config/ablation/pku_p2_b_gate_gtnoise.yaml
python main_oad.py --config ./config/ablation/oad_a_hard_gtnoise.yaml
python main_oad.py --config ./config/ablation/oad_b_gate_gtnoise.yaml
python main_oad.py --config ./config/ablation/oad_d_attngate_gtnoise.yaml
python main_oad.py --config ./config/ablation/oad_e_attngate_noKL.yaml
```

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
- Bản sao code trước mỗi lần sửa nằm trên laptop, ngoài thư mục dự án: `Online_Skeleton/_backups_code/`
  (`_backup_before_ablation_20261119/`, `_backup_before_run_record_20261205/`, `_backup_before_gitprep_20261206/`,
  `_backup_before_review_20261206/`, `_backup_before_opt_20261206/`). Không đưa lên GitHub và máy train.
- IoU tính theo script đánh giá chính thức của PKU-MMD (`utils.match`): (min kết thúc − max bắt đầu) /
  (max kết thúc − min bắt đầu), tức không cộng 1 frame. Cách này hơi thấp hơn IoU đếm frame bao gồm hai đầu,
  nhưng giữ nguyên để số so sánh được với các bài trước. Áp dụng như nhau cho mọi variant.
- Lời văn paper nên khớp code: cửa sổ đầu tiên của mỗi video dùng s = 1/T (không phải 0); hai đầu phân loại và
  hồi quy có ReLU trước lớp FC đầu tiên; λ, β tăng dần theo từng epoch (bậc thang) trong 15% số epoch đầu.

Các điểm phát hiện khi rà code ngày 2026-12-06. Chúng có từ khi train (f), áp dụng như nhau cho mọi variant,
nên **không sửa** trong code train (sửa thì phải train lại (f)); cần ghi rõ hoặc cân nhắc với giáo viên hướng dẫn:
- **Hiệu chỉnh online dùng độ tin cậy trung bình của cả đoạn.** File `eval_AP` chỉ lưu một confidence trung bình
  cho mỗi đoạn dự đoán, và `postprocess.proposals_to_frames` gán giá trị đó cho mọi frame của đoạn. Khi X > 0,
  luật lọc confidence ở thời điểm t vì vậy thấy cả các frame sau t (lạc quan). Ảnh hưởng mọi số ở X > 0
  (F1@0.5, EL, 2D-AP sau hiệu chỉnh); X = 0 và offline không bị. Có thể sửa sau mà không cần train lại: dùng
  confidence từng frame trong `eval_frames_epochN.npz` (PKU) hoặc `eval_epochN.txt` (OAD).
- **PKU không chấm 127 frame đầu mỗi video**: config PKU không bật `pad_start`, nên cửa sổ test đầu tiên kết thúc
  ở frame 127; GT cũng chỉ dựng từ các frame được chấm.
- **mAPa của P2 chia cho 51 lớp** (`num_class: 52`) dù P2 có 41 lớp: lớp không có GT tính AP = 0. Số tuyệt đối
  thấp hơn khoảng 41/51; so sánh giữa các variant không đổi.
- **Khoảng cách đưa vào gate lúc test trễ hơn lúc train 1 frame** (mục tiêu hồi quy là (d − 1)/T, rồi lúc test lại
  dùng dự đoán của bước trước). Chỉ ảnh hưởng vài frame đầu mỗi action.
- Mỗi variant chỉ train với 1 seed (137): chênh lệch nhỏ giữa các variant có thể nằm trong dao động giữa các seed.
