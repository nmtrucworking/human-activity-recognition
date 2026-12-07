# Nhận diện hoạt động con người từ cảm biến điện thoại thông minh (UCI-HAR)

Dự án nghiên cứu thực nghiệm có đối chứng đánh giá tác động của chuẩn hóa đặc trưng và các phương pháp lựa chọn đặc trưng đến chất lượng phân loại, khả năng tổng quát hóa trên đối tượng mới và chi phí tính toán của hai mô hình **K-Nearest Neighbors (KNN)** và **Random Forest (RF)** trên bộ dữ liệu **Human Activity Recognition Using Smartphones (UCI-HAR)**.

---

## Mục lục
- [Giới thiệu bài toán và bộ dữ liệu](#giới-thiệu-bài-toán-và-bộ-dữ-liệu)
- [Cấu trúc thư mục dự án](#cấu-trúc-thư-mục-dự-án)
- [Quy trình nghiên cứu và kiểm soát rò rỉ dữ liệu](#quy-trình-nghiên-cứu-và-kiểm-soát-rò-rỉ-dữ-liệu)
- [Kết quả thực nghiệm đối chứng](#kết-quả-thực-nghiệm-đối-chứng)
- [Ứng dụng Web 3D minh họa phát lại](#ứng-dụng-web-3d-minh-họa-phát-lại)
- [Hướng dẫn cài đặt và tái lập thực nghiệm](#hướng-dẫn-cài-đặt-và-tái-lập-thực-nghiệm)
- [Kiểm thử tự động](#kiểm-thử-tự-động)
- [Trích dẫn và bản quyền](#trích-dẫn-và-bản-quyền)

---

## Giới thiệu bài toán và bộ dữ liệu

Bộ dữ liệu gốc: [UCI Machine Learning Repository — Dataset 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

- **Đối tượng thu thập**: 30 tình nguyện viên (19–48 tuổi) đeo điện thoại Samsung Galaxy S II ở vị trí thắt lưng.
- **Sáu lớp hoạt động**: Đi bộ (`WALKING`), Đi lên cầu thang (`WALKING_UPSTAIRS`), Đi xuống cầu thang (`WALKING_DOWNSTAIRS`), Ngồi (`SITTING`), Đứng (`STANDING`) và Nằm (`LAYING`).
- **Đặc trưng đầu vào**: Tín hiệu gia tốc kế và con quay hồi chuyển lấy mẫu ở tần số **50 Hz**, cắt cửa sổ trượt **2,56 giây (128 mẫu)** với độ chồng lấn **50% (64 mẫu)**. Mỗi cửa sổ được nhóm tác giả UCI trích xuất thành **561 đặc trưng** miền thời gian và miền tần số, quy chuẩn trong đoạn `[-1, 1]`. Nghiên cứu này khai thác ma trận 561 đặc trưng có sẵn để đánh giá thực nghiệm các bước chuẩn hóa bổ sung và lựa chọn đặc trưng.

| Phân vùng | Số cửa sổ | Số người tham gia | Tỷ lệ cửa sổ |
| :--- | :---: | :---: | :---: |
| **Huấn luyện (`train`)** | 7.352 | 21 người | 71,39% |
| **Kiểm tra độc lập (`test`)** | 2.947 | 9 người | 28,61% |
| **Tổng cộng** | **10.299** | **30 người** | **100,00%** |

---

## Cấu trúc thư mục dự án

```text
human_activity_recognition_using_smartphones/
├── data/                             # Dữ liệu gốc UCI-HAR (gitignored)
├── notebooks/                        # Jupyter Notebooks khảo sát, EDA và huấn luyện
│   ├── 01_UCI_HAR_Thu_thap_Tien_xu_ly.ipynb
│   ├── 02_UCI_HAR_Doc_du_lieu_cuc_bo.ipynb
│   ├── 03_HAR_EDA.ipynb              # Phân tích khám phá dữ liệu (EDA)
│   └── 04_HAR_Training.ipynb         # Thực nghiệm đối chứng 2×2 và phân tích mô hình
├── scripts/                          # Kịch bản dòng lệnh tái lập thực nghiệm
│   ├── run_har_experiments.py        # Quy trình thực nghiệm 2×2, quét k, lọc tương quan & benchmark
│   └── uci_har_signal_plots.py       # Trực quan hóa 10 biểu đồ tín hiệu quán tính
├── outputs/
│   ├── eda/                          # Bảng thống kê, kiểm định chất lượng và biểu đồ EDA
│   ├── training/                     # Kết quả CV, test, benchmark chi phí, mô hình (.joblib)
│   └── figures/                      # Biểu đồ tín hiệu cảm biến
├── reports/
│   ├── UCI_HAR_EDA_Report.html       # Báo cáo hồ sơ dữ liệu HTML
│   └── papers/                       # Mã nguồn báo cáo học thuật LaTeX (5 chương & phụ lục)
├── web/                              # Ứng dụng Web 3D phát lại và minh họa kết quả dự đoán
├── docs/                             # Tài liệu giải thích cấu trúc bộ dữ liệu
├── tests/                            # Kiểm thử tự động cho pipeline học máy và logic phát lại web
├── requirements.txt                  # Phiên bản thư viện Python đã khóa để tái lập
└── README.md
```

---

## Quy trình nghiên cứu và kiểm soát rò rỉ dữ liệu

```mermaid
flowchart TD
    A["Ma trận 561 đặc trưng UCI-HAR\n(Train: 7.352 mẫu / 21 người | Test: 2.947 mẫu / 9 người)"] --> B["Kiểm tra chất lượng dữ liệu & EDA trên tập huấn luyện\n(Thiếu, trùng, ngoại lệ IQR, tương quan Pearson, PCA)"]
    B --> C["Kiểm định chéo phân tầng theo nhóm đối tượng\nStratifiedGroupKFold (5 phần chia theo subject_id)"]
    C --> D["Thiết kế đối chứng nhân tố 2×2 trong Pipeline\nA: Gốc | B: StandardScaler | C: Chọn đặc trưng | D: Cả hai"]
    D --> E["Chốt cấu hình tốt nhất theo CV Macro-F1\n(Lưu selection_before_test.json trước khi đọc nhãn Test)"]
    E --> F["Huấn luyện lại trên toàn bộ Train & Đánh giá trên Test độc lập\n(Bootstrap theo đối tượng, phân tích sai số & đo chi phí đơn luồng)"]
```

- **Kiểm soát rò rỉ theo đối tượng**: Sử dụng `StratifiedGroupKFold(n_splits=5)` theo `subject_id` trên 21 người của tập huấn luyện. Tập đối tượng kiểm định ở mọi phần chia hoàn toàn tách biệt với tập huấn luyện.
- **Đóng gói biến đổi trong `Pipeline`**: Mọi bước học tham số của `StandardScaler`, `SelectKBest` (`f_classif`, `mutual_info_classif`) và bộ lọc tương quan `CorrelationThresholdSelector` chỉ được ước lượng trên phần huấn luyện của từng lượt kiểm định.
- **Lựa chọn mô hình trước khi kiểm tra**: Cấu hình đại diện mỗi họ mô hình được chốt hoàn toàn bằng `CV Macro-F1` và ghi nhận tại `outputs/training/selection_before_test.json` trước bước đánh giá trên tập kiểm tra 9 người độc lập.

---

## Kết quả thực nghiệm đối chứng

### 1. Thiết kế nhân tố 2×2 trên tập kiểm tra độc lập (2.947 cửa sổ / 9 người)

| Mô hình | Mã | Cấu hình tiền xử lý | Số biến | CV Macro-F1 | Test Accuracy | Test Macro-F1 (KTC 95%) | Dự đoán trung vị (ms) | Kích thước tệp |
| :--- | :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **A** | **Gốc (không chuẩn hóa bổ sung)** | **561** | **90,25% ± 5,18%** | **92,87%** | **92,71% [89,63%; 95,34%]** | **45,69** | **8.757,8 KB** |
| Random Forest | B | `StandardScaler` | 561 | 90,06% ± 5,41% | 92,84% | 92,67% [89,38%; 95,44%] | 48,31 | 8.734,1 KB |
| Random Forest | C | `SelectKBest(ANOVA)` | 350 | 89,73% ± 5,30% | 91,04% | 90,85% [87,16%; 94,17%] | 44,70 | 7.609,6 KB |
| Random Forest | D | `StandardScaler` + `SelectKBest` | 250 | 89,62% ± 4,71% | 89,75% | 89,55% [84,65%; 93,96%] | 47,83 | 8.594,5 KB |
| **KNN** | **A** | **Gốc (không chuẩn hóa bổ sung)** | **561** | **89,39% ± 2,71%** | **90,43%** | **90,09% [87,76%; 92,16%]** | **163,20** | **32.280,8 KB** |
| KNN | B | `StandardScaler` | 561 | 88,02% ± 3,01% | 89,04% | 88,69% [85,86%; 91,29%] | 175,99 | 32.294,3 KB |
| KNN | C | `SelectKBest(ANOVA)` | 250 | 88,80% ± 1,42% | 89,51% | 89,22% [85,60%; 92,61%] | 89,61 | 14.426,8 KB |
| KNN | D | `StandardScaler` + `SelectKBest` | 250 | 87,49% ± 1,61% | 89,07% | 88,69% [84,70%; 92,69%] | 94,74 | 14.440,2 KB |

*(KTC 95%: khoảng tin cậy phân vị từ 1.000 lượt bootstrap cụm theo đối tượng kiểm tra; thời gian dự đoán đo đơn luồng `n_jobs=1` qua 15 lượt lặp trên toàn bộ 2.947 cửa sổ trên Apple M5).*

### 2. Các phát hiện thực nghiệm chính
- **Tác động của `StandardScaler`**: Trên đặc trưng UCI-HAR vốn đã quy chuẩn trong `[-1, 1]`, chuẩn hóa Z-score bổ sung làm giảm `Test Macro-F1` của KNN `1,40` điểm phần trăm (`90,09%` xuống `88,69%`, KTC 95% của hiệu `B - A` là `[-2,66%; -0,44%]`) do phóng đại phương sai của các biến nhiễu biên độ nhỏ trong khoảng cách Euclid, trong khi hầu như không làm thay đổi Random Forest (`-0,04` điểm phần trăm).
- **Lọc dư thừa tương quan so với lọc đơn biến**: Kiểm định đơn biến `ANOVA` chọn trùng các đặc trưng có tương quan tuyến tính rất cao. Khi áp dụng bộ lọc tương quan có định hướng giám sát (`CorrelationThresholdSelector` với ngưỡng `|r| <= 0,90`), số chiều giảm **60,07%** (`561` còn `224` biến) đồng thời nâng `CV Macro-F1` của Random Forest lên **91,12%** và `Test Macro-F1` đạt **94,39%** (`Accuracy` đạt **94,54%**).
- **Đánh đổi chi phí tính toán**: Giảm số biến từ `561` xuống `250` ở cấu hình `C` giúp KNN giảm **45,09%** thời gian dự đoán (`163,20 ms` còn `89,61 ms`) và **55,31%** kích thước lưu trữ (`32,28 MB` còn `14,43 MB`), trong khi thời gian dự đoán của Random Forest hầu như giữ ổn định quanh ngưỡng `44,7–48,3 ms` do chi phí duyệt cây phụ thuộc vào độ sâu cây thay vì tổng số chiều đầu vào.

---

## Ứng dụng Web 3D minh họa phát lại

Thư mục `web/` cung cấp giao diện trực quan hóa 3D bằng Three.js tại [web/har-de-hieu.html](web/har-de-hieu.html) nhằm minh họa chuyển động cơ thể đồng bộ với dạng sóng gia tốc kế, con quay hồi chuyển và xác suất dự đoán đã trích xuất sẵn từ mô hình. Lưu ý: đây là công cụ trực quan hóa và phát lại dữ liệu phục vụ giải thích bài toán, **không phải** hệ thống thu nhận cảm biến và suy luận trực tiếp theo thời gian thực trên điện thoại.

---

## Hướng dẫn cài đặt và tái lập thực nghiệm

```bash
# 1. Khởi tạo môi trường ảo (Python 3.10+, thực nghiệm gốc chạy trên Python 3.13.15)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Chạy toàn bộ thực nghiệm đối chứng 2×2, quét k, lọc tương quan và benchmark chi phí
python scripts/run_har_experiments.py

# (Tùy chọn) Chạy tiếp từ các mô hình 2×2 đã lưu để cập nhật phân tích mở rộng & biểu đồ
python scripts/run_har_experiments.py --resume

# 3. Sinh 10 biểu đồ minh họa tín hiệu cảm biến gốc
python scripts/uci_har_signal_plots.py
```

---

## Kiểm thử tự động

```bash
# Kiểm thử tính toàn vẹn dữ liệu, chống rò rỉ subject và bộ lọc tương quan (Python)
python -m unittest discover -s tests -p "test_*.py" -v

# Kiểm thử logic đồng bộ khung thời gian của ứng dụng phát lại 3D (Node.js)
node --test tests/har_playback.test.cjs
```

---

## Trích dẫn và bản quyền

> Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra and Jorge L. Reyes-Ortiz.  
> **A Public Domain Dataset for Human Activity Recognition Using Smartphones**.  
> *Proceedings of the 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013)*, Bruges, Belgium, pp. 437–442, 2013.
