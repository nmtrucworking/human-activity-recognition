"""Visualize REAL windowed inertial signals from the official UCI HAR Dataset.

Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
Each row in train/test/Inertial Signals/*.txt is a 128-sample window at 50 Hz.
Do not interpret adjacent rows as continuous without an overlap check.

Python 3.10+, numpy, matplotlib (scipy optional for Welch PSD).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import numpy as np
import matplotlib.pyplot as plt

FS = 50
N_SAMPLES = 128
WINDOW_SECONDS = N_SAMPLES / FS  # 2.56 s
HOP_SAMPLES = N_SAMPLES // 2    # 64 samples
HOP_SECONDS = HOP_SAMPLES / FS  # 1.28 s

ACTIVITY_NAMES = {
    1: 'Đi bộ', 2: 'Lên cầu thang', 3: 'Xuống cầu thang',
    4: 'Ngồi', 5: 'Đứng', 6: 'Nằm',
}

SENSOR_LABELS = {
    'total_acc': ('Tổng gia tốc', 'g'),
    'body_acc': ('Gia tốc cơ thể', 'g'),
    'body_gyro': ('Vận tốc góc', 'rad/s'),
}


@dataclass
class HARSignals:
    split: str
    signals: dict[str, np.ndarray]  # e.g. total_acc_x: (7352,128)
    labels: np.ndarray            # activity codes (N,)
    subjects: np.ndarray          # subject identifiers (N,)

    @property
    def n_windows(self) -> int:
        return len(self.labels)

    def window(self, sensor: str, axis: str, index: int) -> np.ndarray:
        if sensor not in SENSOR_LABELS:
            raise ValueError(f"sensor phải là một trong {list(SENSOR_LABELS)}")
        if axis not in ('x', 'y', 'z'):
            raise ValueError("axis phải là 'x', 'y' hoặc 'z'")
        if not (0 <= index < self.n_windows):
            raise IndexError(f"index phải nằm trong [0, {self.n_windows-1}]")
        key = f'{sensor}_{axis}'
        if key not in self.signals:
            raise KeyError(f"Chưa tải kênh {key}")
        return self.signals[key][index]


def locate_dataset(root: str | Path) -> Path:
    """Accept dataset root OR its parent containing 'UCI HAR Dataset'."""
    root = Path(root).expanduser()
    choices = [
        root,
        root / 'UCI HAR Dataset',
        root / 'UCI_HAR_Dataset',
        Path('..') / root,
        Path('..') / root / 'UCI HAR Dataset',
    ]
    for candidate in choices:
        if (candidate / 'train' / 'Inertial Signals' / 'total_acc_x_train.txt').is_file():
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy 'train/Inertial Signals/total_acc_x_train.txt' trong {root}.\n"
        "Tải và giải nén 'UCI HAR Dataset.zip' từ UCI trước khi chạy;"
        " không dùng X_train.txt để vẽ tín hiệu theo thời gian."
    )


def load_uci_har(root: str | Path = 'data', split: str = 'train',
                 sensors: tuple[str, ...] = ('total_acc', 'body_acc', 'body_gyro')) -> HARSignals:
    """Read all requested 3-axis windowed sensor signals directly from TXT files."""
    if split not in ('train', 'test'):
        raise ValueError("split phải là 'train' hoặc 'test'")
    root = locate_dataset(root)
    subdir = root / split / 'Inertial Signals'
    labels = np.loadtxt(root / split / f'y_{split}.txt', dtype=np.int64, ndmin=1)
    subjects = np.loadtxt(root / split / f'subject_{split}.txt', dtype=np.int64, ndmin=1)
    signals: dict[str, np.ndarray] = {}
    for sensor in sensors:
        if sensor not in SENSOR_LABELS:
            raise ValueError(f'Sensor không hợp lệ: {sensor}')
        for axis in ('x', 'y', 'z'):
            path = subdir / f'{sensor}_{axis}_{split}.txt'
            data = np.loadtxt(path, dtype=np.float32, ndmin=2)
            if data.shape != (len(labels), N_SAMPLES):
                raise ValueError(f'Sai kích thước {path}: {data.shape}; mong đợi {(len(labels), 128)}')
            signals[f'{sensor}_{axis}'] = data
    if len(subjects) != len(labels):
        raise ValueError('Số người tham gia và nhãn không trùng nhau')
    print(f"Đã đọc {len(labels):,} cửa sổ {split}, 128 điểm/cửa sổ, {len(signals)} kênh; "
          f"{len(np.unique(subjects))} người tham gia.")
    return HARSignals(split=split, signals=signals, labels=labels, subjects=subjects)


def _t() -> np.ndarray:
    return np.arange(N_SAMPLES) / FS


def _description(data: HARSignals, index: int) -> str:
    return (f"{ACTIVITY_NAMES.get(int(data.labels[index]), str(data.labels[index]))} | "
            f"Người {int(data.subjects[index])} | Cửa sổ #{index}")


def plot_sensor_xyz(data: HARSignals, index: int = 0, sensor: str = 'total_acc',
                    separate_axes: bool = True):
    """Draw X/Y/Z for ONE real 2.56 s window, in g or rad/s."""
    title, unit = SENSOR_LABELS[sensor]
    t = _t()
    if separate_axes:
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
        for ax, axis in zip(axes, 'xyz'):
            ax.plot(t, data.window(sensor, axis, index), label=axis.upper(), linewidth=1.5)
            ax.set_ylabel(f'{axis.upper()} ({unit})')
            ax.grid(alpha=.25)
            ax.set_xlim(0, WINDOW_SECONDS)
        axes[-1].set_xlabel('Thời gian tương đối (giây)')
    else:
        fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
        for axis in 'xyz':
            ax.plot(t, data.window(sensor, axis, index), label=axis.upper(), linewidth=1.4)
        ax.set(xlabel='Thời gian tương đối (giây)', ylabel=f'{title} ({unit})', xlim=(0, WINDOW_SECONDS))
        ax.legend()
        ax.grid(alpha=.25)
    fig.suptitle(f'{title} - 3 trục X/Y/Z\n{_description(data, index)}')
    return fig


def plot_sensors_comparison(data: HARSignals, index: int = 0):
    """Compare total/body acceleration and gyro; no artificial signals."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, constrained_layout=True)
    t = _t()
    for ax, sensor in zip(axes, ('total_acc', 'body_acc', 'body_gyro')):
        title, unit = SENSOR_LABELS[sensor]
        for axis in 'xyz':
            ax.plot(t, data.window(sensor, axis, index), label=axis.upper(), linewidth=1.2)
        ax.set_ylabel(f'{title}\n({unit})')
        ax.set_xlim(0, WINDOW_SECONDS)
        ax.grid(alpha=.25)
        ax.legend(ncol=3, loc='upper right')
    axes[-1].set_xlabel('Thời gian tương đối (giây)')
    fig.suptitle(f'9 kênh tín hiệu của cùng một cửa sổ\n{_description(data, index)}')
    return fig


def plot_window_timeline(n_windows: int = 4):
    """Timing diagram ONLY: explains 2.56 s sliding windows with 50% overlap.

    Does not claim to plot a continuous measurement; this is a schematic.
    """
    if n_windows < 2:
        raise ValueError('n_windows phải >= 2')
    fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
    for i in range(n_windows):
        start = i * HOP_SECONDS
        ax.broken_barh([(start, WINDOW_SECONDS)], (i, 0.78))
        ax.text(start + WINDOW_SECONDS / 2, i + .39, f'Cửa sổ {i+1}',
                ha='center', va='center', color='white', fontsize=10, fontweight='bold')
    ax.set(yticks=[], xlabel='Thời gian (giây)',
           title=f'Sơ đồ cửa sổ trượt: 128 mẫu = {WINDOW_SECONDS:.2f}s, bước 64 mẫu = {HOP_SECONDS:.2f}s')
    ax.set_xlim(0, WINDOW_SECONDS + (n_windows - 1) * HOP_SECONDS)
    ax.set_ylim(-.25, n_windows + .1)
    ax.grid(axis='x', alpha=.25)
    return fig


def plot_single_window_annotation(data: HARSignals, index: int = 0,
                                  sensor: str = 'total_acc', axis: str = 'x'):
    """Show a single REAL window with two 64-sample halves and exact sample times."""
    x = data.window(sensor, axis, index)
    t = _t()
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    ax.plot(t, x, color='#1b6ba9', linewidth=1.55)
    ax.axvspan(0, HOP_SECONDS, alpha=.14, label='64 mẫu đầu (0–1,28s)', color='steelblue')
    ax.axvspan(HOP_SECONDS, WINDOW_SECONDS, alpha=.14, label='64 mẫu sau (1,28–2,56s)', color='orange')
    ax.axvline(HOP_SECONDS, linestyle='--', linewidth=1.25, color='darkorange')
    ax.set(xlim=(0, WINDOW_SECONDS), xlabel='Thời gian tương đối (giây)',
           ylabel=SENSOR_LABELS[sensor][1], title=f'128 mẫu trong một cửa sổ thật\n{_description(data, index)}')
    ax.legend()
    ax.grid(alpha=.25)
    return fig


def find_verified_adjacent_pair(data: HARSignals,
                                check_channels: tuple[str, ...] = ('total_acc_x', 'total_acc_y', 'body_gyro_x'),
                                atol: float = 5e-5) -> tuple[int, float] | None:
    """Only accept adjacent file rows if the overlap is equal (within atol).

    A no-match result is valid; do NOT connect rows into a fictitious recording.
    Checks same subject and activity, 64 sample overlap on several channels.
    """
    good = (data.labels[:-1] == data.labels[1:]) & (data.subjects[:-1] == data.subjects[1:])
    errors = np.zeros(data.n_windows - 1, dtype=np.float64)
    for name in check_channels:
        if name not in data.signals:
            raise KeyError(f'Cần tải kênh {name} để kiểm tra tính liên tục')
        s = data.signals[name]
        overlap_error = np.max(np.abs(s[:-1, HOP_SAMPLES:] - s[1:, :HOP_SAMPLES]), axis=1)
        errors = np.maximum(errors, overlap_error)
    eligible_indices = np.flatnonzero(good & (errors <= atol))
    if len(eligible_indices) == 0:
        return None
    return int(eligible_indices[0]), float(errors[eligible_indices[0]])


def plot_verified_overlap(data: HARSignals, sensor: str = 'total_acc', axis: str = 'x',
                          atol: float = 5e-5):
    """Show ACTUAL consecutive 2.56 s windows only after validating their overlap.

    Raises an informative error if the original file order cannot establish continuity.
    """
    result = find_verified_adjacent_pair(data, atol=atol)
    if result is None:
        raise ValueError(
            'Không tìm thấy cặp liền nhau có phần chồng lấn 64 mẫu trùng nhau. '
            'Không thể vẽ tín hiệu liên tục một cách trung thực; hãy dùng '
            'plot_window_timeline() và plot_single_window_annotation().'
        )
    i, max_err = result
    a = data.window(sensor, axis, i)
    b = data.window(sensor, axis, i + 1)
    t_first = np.arange(N_SAMPLES) / FS
    t_second = HOP_SECONDS + np.arange(N_SAMPLES) / FS
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    ax.plot(t_first, a, label=f'Cửa sổ {i}', linewidth=1.8)
    ax.plot(t_second, b, label=f'Cửa sổ {i+1}', linewidth=1.2, linestyle='--')
    ax.axvspan(HOP_SECONDS, WINDOW_SECONDS, color='orange', alpha=.15, label='Phần chồng 1,28s')
    ax.set(xlim=(0, WINDOW_SECONDS + HOP_SECONDS),
           xlabel='Thời gian tương đối (giây)', ylabel=SENSOR_LABELS[sensor][1],
           title=f'Hai cửa sổ liên tiếp đã được xác minh\n'
                 f'{_description(data, i)} | Sai số chồng tối đa: {max_err:.2g}')
    ax.grid(alpha=.25)
    ax.legend()
    return fig, (i, i + 1, max_err)


def plot_activity_gallery(data: HARSignals, sensor: str = 'body_acc', axis: str = 'x'):
    """One genuine data window per activity, not a class mean or a continuous trace."""
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.5), sharex=True, constrained_layout=True)
    t = _t()
    for ax, (label, activity) in zip(axes.flat, ACTIVITY_NAMES.items()):
        indices = np.flatnonzero(data.labels == label)
        if not len(indices):
            ax.text(.5, .5, f'Không có mẫu {activity}', transform=ax.transAxes, ha='center')
            continue
        i = int(indices[0])
        ax.plot(t, data.window(sensor, axis, i), color='#1f668b')
        ax.set_title(f'{activity} — người {int(data.subjects[i])}, cửa sổ {i}', fontsize=10)
        ax.set_ylabel(SENSOR_LABELS[sensor][1])
        ax.set_xlim(0, WINDOW_SECONDS)
        ax.grid(alpha=.23)
    for ax in axes[-1, :]:
        ax.set_xlabel('Thời gian (giây)')
    fig.suptitle(f'Một cửa sổ tín hiệu THỰC TẾ cho mỗi hoạt động — {sensor}_{axis}')
    return fig


def plot_magnitude(data: HARSignals, index: int = 0, sensor: str = 'total_acc'):
    """Magnitude sqrt(x²+y²+z²) COMPUTED from measured components."""
    xyz = np.stack([data.window(sensor, ax, index) for ax in 'xyz'])
    magnitude = np.linalg.norm(xyz, axis=0)
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(_t(), magnitude, label='Độ lớn vector', color='#274f8f')
    ax.set(xlim=(0, WINDOW_SECONDS), xlabel='Thời gian tương đối (giây)',
           ylabel=SENSOR_LABELS[sensor][1],
           title=f'Độ lớn vector: sqrt(X²+Y²+Z²) — {_description(data, index)}')
    ax.grid(alpha=.25)
    return fig


def plot_fft_spectrum(data: HARSignals, index: int = 0,
                      sensor: str = 'body_acc', axis: str = 'x'):
    """Welch power spectral density (PSD) of a REAL sensor window, 0..25Hz."""
    from scipy.signal import welch
    measured = data.window(sensor, axis, index).astype(np.float64)
    freqs, psd = welch(measured, fs=FS, nperseg=N_SAMPLES, detrend='constant')
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(freqs, psd)
    unit = SENSOR_LABELS[sensor][1]
    ax.set(xlim=(0, FS/2), xlabel='Tần số (Hz)', ylabel=f'PSD ({unit}²/Hz)',
           title=f'Phổ công suất Welch — {sensor}_{axis}\n{_description(data, index)}')
    ax.grid(alpha=.25)
    return fig


def plot_activity_counts(data: HARSignals):
    counts = np.bincount(data.labels.astype(int), minlength=7)[1:7]
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    ax.bar(list(ACTIVITY_NAMES.values()), counts)
    ax.set(xlabel='Hoạt động', ylabel='Số cửa sổ',
           title=f'Phân bố hoạt động — tập {data.split} (n={data.n_windows:,})')
    ax.tick_params(axis='x', labelrotation=15)
    for i, v in enumerate(counts):
        ax.text(i, v, f'{v:,}', ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, max(counts)*1.15)
    ax.grid(axis='y', alpha=.2)
    return fig


def save_fig(fig, output: str | Path):
    p = Path(output)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=170, bbox_inches='tight')
    return p


def default_output_dir() -> Path:
    if Path('outputs/figures').exists() or Path('outputs').exists():
        return Path('outputs/figures')
    if Path('../outputs/figures').exists() or Path('../outputs').exists():
        return Path('../outputs/figures')
    return Path('outputs/figures')


def create_all_figures(root: str | Path = 'data', output_dir: str | Path | None = None,
                       split: str = 'train', index: int = 0):
    """Save figures sourced from actual UCI HAR, except labeled timing schematic."""
    data = load_uci_har(root, split=split)
    output_dir = Path(output_dir) if output_dir is not None else default_output_dir()
    plots = {
        '01_accelerometer_xyz.png': plot_sensor_xyz(data, index, 'total_acc'),
        '02_gyroscope_xyz.png': plot_sensor_xyz(data, index, 'body_gyro'),
        '03_nine_sensor_channels.png': plot_sensors_comparison(data, index),
        '04_window_128_points.png': plot_single_window_annotation(data, index),
        '05_window_timing_schematic.png': plot_window_timeline(),
        '06_six_activities.png': plot_activity_gallery(data),
        '07_magnitude.png': plot_magnitude(data, index),
        '08_fft_psd.png': plot_fft_spectrum(data, index),
        '09_activity_distribution.png': plot_activity_counts(data),
    }
    try:
        fig, result = plot_verified_overlap(data)
        plots['10_verified_overlap.png'] = fig
        print(f'Đã xác minh cặp cửa sổ {result[0]} và {result[1]} (max error {result[2]:.2g})')
    except ValueError as exc:
        print(f'Không vẽ cặp tín hiệu liền nhau: {exc}')
    paths = []
    for name, fig in plots.items():
        paths.append(save_fig(fig, output_dir / name))
        plt.close(fig)
    return paths


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Vẽ biểu đồ tín hiệu gốc UCI HAR')
    parser.add_argument('--data', default='data', help='Đường dẫn thư mục chứa UCI HAR Dataset')
    parser.add_argument('--out', default=None, help='Thư mục lưu hình PNG (mặc định: outputs/figures)')
    parser.add_argument('--split', choices=['train', 'test'], default='train')
    parser.add_argument('--index', type=int, default=0, help='Index cửa sổ cần vẽ')
    args = parser.parse_args()
    for p in create_all_figures(args.data, args.out, args.split, args.index):
        print('Đã lưu:', p)
