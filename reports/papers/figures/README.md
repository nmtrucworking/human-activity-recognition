# Hồ sơ nguồn hình trong báo cáo UCI-HAR

Dữ liệu: Reyes-Ortiz et al. (2013), [UCI-HAR](https://doi.org/10.24432/C54S4K), CC BY 4.0. Hình do tác giả tự dựng hoặc lấy từ output của đề tài, không phải ảnh sao chép từ bài báo. Nguồn repository cố định tại [513f3f8](https://github.com/nmtrucworking/human-activity-recognition/tree/513f3f8656b82af96ce6036500382569217daa7c). Đường dẫn tính từ gốc repository.

| Hình trong papers | Nguồn trực tiếp | Mã / phương pháp |
|---|---|---|
| theory-accelerometer-xyz.png | outputs/figures/01_accelerometer_xyz.png | scripts/uci_har_signal_plots.py |
| theory-gyroscope-xyz.png | outputs/figures/02_gyroscope_xyz.png | scripts/uci_har_signal_plots.py |
| theory-window-timing.png | outputs/figures/05_window_timing_schematic.png | scripts/uci_har_signal_plots.py; sơ đồ thời gian |
| nine-sensor-channels.png | outputs/figures/03_nine_sensor_channels.png | scripts/uci_har_signal_plots.py |
| fft-psd.png | outputs/figures/08_fft_psd.png | scripts/uci_har_signal_plots.py |
| six-activity-signals.png | outputs/figures/06_six_activities.png | scripts/uci_har_signal_plots.py, plot_activity_gallery; cửa sổ đầu tiên mỗi lớp, subject/index trên hình, trục Y riêng |
| class-distribution.png | outputs/eda/figures/01_class_distribution.png | notebooks/03_HAR_EDA.ipynb; outputs/eda/class_distribution.csv |
| subject-coverage.png | outputs/eda/figures/02_subject_coverage.png | notebooks/03_HAR_EDA.ipynb; outputs/eda/subject_activity_counts.csv |
| iqr-outliers.png | outputs/eda/figures/05_iqr_outliers.png | notebooks/03_HAR_EDA.ipynb; outputs/eda/iqr_outliers.csv |
| correlation.png | outputs/eda/figures/06_correlation.png | notebooks/03_HAR_EDA.ipynb; outputs/eda/pearson_correlation_train.csv |
| standard-scaler.png | outputs/eda/figures/07_standard_scaler.png | notebooks/03_HAR_EDA.ipynb; outputs/eda/scaling_statistics.csv |
| pca-activities.png | outputs/eda/figures/08_pca_activities.png | notebooks/03_HAR_EDA.ipynb; scaler và PCA fit train, transform test |
| pca-variance.png | outputs/eda/figures/09_pca_variance.png | notebooks/03_HAR_EDA.ipynb; outputs/eda/pca_explained_variance.csv |
| grouped-cv-2x2.png | outputs/training/figures/02_grouped_cv.png | scripts/run_har_experiments.py; outputs/training/cv_results.csv |
| test-comparison-2x2.png (lưu bản cũ) | outputs/training/figures/01_test_comparison.png | scripts/run_har_experiments.py |
| test-macro-f1-ci.tex | outputs/training/test_results.csv | TikZ; f1_macro, boot_f1_ci_low, boot_f1_ci_high nhân 100; trục 84–96% |
| correlation-threshold-sweep.tex | outputs/training/correlation_filter_results.csv | TikZ; threshold liên tục, cv_f1_mean và test_f1_macro × 100; khảo sát mở rộng |
| benchmark-tradeoff.tex | outputs/training/computational_benchmark.csv | TikZ; f1_macro × 100, predict_median_ms, model_size_kb / 1024 |
| confusion-knn.png | outputs/training/confusion_KNN_original.csv | scripts/run_har_experiments.py; số đếm và % theo hàng |
| confusion-rf.png | outputs/training/confusion_RandomForest_original.csv | scripts/run_har_experiments.py; số đếm và % theo hàng |
| per-subject-f1.png | outputs/training/figures/06_per_subject_f1.png | scripts/run_har_experiments.py; outputs/training/subject_metrics.csv |
| k-sweep-tradeoff.png | outputs/training/figures/07_k_sweep_tradeoff.png | scripts/run_har_experiments.py; outputs/training/feature_selection_k_sweep.csv |
| har-activity-poses.tex | UCI-HAR DOI 10.24432/C54S4K; Anguita et al. (2013), ESANN, pp. 437–442 | TikZ tự dựng, không phải ảnh chụp |
| zscore-geometry.tex | [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) | 4 điểm giả lập (-4,-1), (-4,1), (4,-1), (4,1); mean 0, std 4 và 1 |
| selection-principles.tex | [Guyon & Elisseeff (2003)](https://jmlr.org/papers/v3/guyon03a.html); [feature selection](https://scikit-learn.org/stable/modules/feature_selection.html); scripts/run_har_experiments.py | TikZ tự dựng, điểm giả lập |
| classifier-principles.tex | Cover & Hart (1967), IEEE TIT 13(1), pp. 21–27; Breiman (2001), Machine Learning 45, pp. 5–32; Pedregosa et al. (2011) | TikZ tự dựng, ví dụ hai lớp |
| group-cv-leakage.tex | [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html); [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html); outputs/training/cv_subjects.json; scripts/run_har_experiments.py | TikZ tự dựng theo giao thức chính |
| Sơ đồ cảm biến và biểu diễn đặc trưng trong chapters/02-theory.tex | UCI-HAR; Anguita et al. (2013) | TikZ tự dựng |

Các tệp TikZ được chèn bằng `\input{figures/...tex}`. Ba PNG mới sao chép nguyên blob từ output hiện có. PNG cũ giữ nguyên. Không chạy lại thực nghiệm; khi CSV thay đổi cần cập nhật ba biểu đồ TikZ kết quả. Screenshot Web 3D chưa bổ sung vì chưa có ảnh chụp được xác minh. Kiểm tra XeLaTeX/Biber và bố cục sau khi biên dịch.
