import numpy as np

from feeders.pku_feeder2_per_video import Feeder as _PerVideoFeeder

SINGLE_PERSON_COLS = 75


class Feeder(_PerVideoFeeder):

    def load_data(self):
        super().load_data()
        for i, d in enumerate(self.video_data):
            if d.shape[1] != SINGLE_PERSON_COLS:
                raise ValueError(
                    f"{self.video_names[i]}: expected {SINGLE_PERSON_COLS} columns "
                    f"(one OAD actor), got {d.shape[1]}. This feeder emits M=1; use "
                    "the PKU feeder for genuine 2-person data.")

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

        data_window = data_window.reshape(-1, 1, 25, 3)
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
        return (data_window, out_label, distance, total_len, idx, fwd_distance)
