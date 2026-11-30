# 🏃 Human Activity Recognition Using Smartphones (UCI HAR)

Dự án nghiên cứu và xây dựng mô hình Học máy (Machine Learning) nhận diện hoạt động của con người (**Human Activity Recognition - HAR**) dựa trên dữ liệu chuỗi thời gian thu thập từ cảm biến gia tốc kế (**Accelerometer**) và con quay hồi chuyển (**Gyroscope**) tích hợp trên điện thoại thông minh (Samsung Galaxy S II).

---

## 📌 Mục lục
- [Giới thiệu bài toán & Bộ dữ liệu](#-giới-thiệu-bài-toán--bộ-dữ-liệu)
- [Cấu trúc thư mục dự án](#-cấu-trúc-thư-mục-dự-án)
- [Quy trình phân tích & Pipeline](#-quy-trình-phân-tích--pipeline)
- [Kết quả thực nghiệm & Mô hình](#-kết-quả-thực-nghiệm--mô-hình)
- [Ứng dụng Web 3D trực quan tương tác](#-ứng-dụng-web-3d-trực-quan-tương-tác)
- [Hướng dẫn cài đặt & Sử dụng](#-hướng-dẫn-cài-đặt--sử-dụng)
- [Kiểm thử tự động](#-kiểm-thử-tự-động)
- [Trích dẫn & Bản quyền](#-trích-dẫn--bản-quyền)

---

## 📖 Giới thiệu bài toán & Bộ dữ liệu

Bộ dữ liệu chính thức: [UCI Machine Learning Repository — Dataset 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

- **Mục tiêu cốt lõi**: Phân loại chính xác 6 trạng thái hoạt động của người dùng từ tín hiệu cảm biến chuyển động đeo ở thắt lưng.
- **6 Hoạt động được nhận diện**:
  - 🚶 **Đi bộ** (`WALKING`)
  - 🧗 **Đi lên cầu thang** (`WALKING_UPSTAIRS`)
  - 🏃‍♂️ **Đi xuống cầu thang** (`WALKING_DOWNSTAIRS`)
  - 🪑 **Ngồi** (`SITTING`)
  - 🧍 **Đứng** (`STANDING`)
  - 🛌 **Nằm** (`LAYING`)
- **Đối tượng tham gia**: 30 tình nguyện viên (độ tuổi 19–48).
- **Tín hiệu cảm biến & Xử lý cửa sổ**:
  - Tần số lấy mẫu: **50 Hz**.
  - Chia cửa sổ trượt: **2.56 giây (128 điểm mẫu)** với độ chồng lấp **50% (64 điểm mẫu - 1.28 giây)**.
  - 9 kênh tín hiệu quán tính gốc: Tổng gia tốc (3 trục $X, Y, Z$), Gia tốc chuyển động cơ thể (3 trục), Vận tốc góc con quay hồi chuyển (3 trục).
  - Trích xuất đặc trưng: **561 đặc trưng thống kê** trong cả miền thời gian (*time domain*) và miền tần số (*frequency domain*).

| Phân vùng | Số mẫu cửa sổ | Số người tham gia | Tỷ lệ |
| :--- | :---: | :---: | :---: |
| **Train** | 7,352 | 21 người | ~70% |
| **Test** | 2,947 | 9 người | ~30% |
| **Tổng cộng** | **10,299** | **30 người** | **100%** |

---

## 📂 Cấu trúc thư mục dự án

Dự án được sắp xếp theo cấu trúc chuẩn module hóa cho nghiên cứu Khoa học dữ liệu / Học máy:

```text
human_activity_recognition_using_smartphones/
├── data/                             # Dữ liệu gốc UCI HAR Dataset (gitignored)
│   ├── features.txt                  # Danh mục 561 tên đặc trưng
│   ├── features_info.txt             # Mô tả kỹ thuật trích xuất đặc trưng
│   ├── activity_labels.txt           # 6 nhãn hoạt động
│   ├── train/                        # Dữ liệu huấn luyện (X_train, y_train, subject_train)
│   └── test/                         # Dữ liệu kiểm thử độc lập (X_test, y_test, subject_test)
│
├── notebooks/                        # Jupyter Notebooks thực nghiệm & nghiên cứu
│   ├── 01_UCI_HAR_Thu_thap_Tien_xu_ly.ipynb  # Bước 1: Thu thập và tiền xử lý dữ liệu
│   ├── 02_UCI_HAR_Doc_du_lieu_cuc_bo.ipynb   # Bước 2: Đọc và tìm hiểu dữ liệu chi tiết
│   ├── 03_HAR_EDA.ipynb                      # Bước 3: Khám phá & phân tích thống kê (EDA)
│   ├── 04_HAR_Training.ipynb                 # Bước 4: Huấn luyện KNN, Random Forest, GroupKFold
│   ├── dataset_understanding.ipynb           # Khám phá cấu trúc ma trận đặc trưng
│   ├── signal_diagrams.ipynb                 # Trực quan hóa tín hiệu quán tính
│   ├── eda_profiling.ipynb                   # Sinh báo cáo phân tích tự động bằng profiling
│   └── test_loading.ipynb                    # Kiểm tra nhanh nạp dữ liệu
│
├── scripts/                          # Script Python dòng lệnh (CLI)
│   └── uci_har_signal_plots.py       # Script trích xuất & vẽ 10 biểu đồ tín hiệu cảm biến gốc
│
├── outputs/                          # Kết quả đầu ra từ EDA và mô hình hóa
│   ├── eda/                          # Thống kê phân phối nhãn, ngoại lai IQR, PCA, tương quan (CSV & PNG)
│   │   ├── figures/                  # 10 biểu đồ phân tích khám phá dữ liệu
│   │   └── *.csv                     # Các bảng số liệu thống kê chi tiết
│   ├── training/                     # Checkpoints mô hình, ma trận nhầm lẫn, báo cáo F1
│   │   ├── models/                   # Trọng số mô hình đã huấn luyện (.joblib)
│   │   │   └── chosen_model.joblib   # Pipeline mô hình quán quân đã chọn
│   │   ├── figures/                  # Biểu đồ đánh giá cross-validation & confusion matrix
│   │   └── *.csv, *.json             # Kết quả phân loại, dự đoán test, receipt kiểm chứng
│   └── figures/                      # 10 biểu đồ tín hiệu cảm biến sinh từ scripts/
│
├── web/                              # Ứng dụng web 3D tương tác mô phỏng chuyển động
│   ├── har-de-hieu.html              # Ứng dụng Three.js xem avatar 3D và tín hiệu cảm biến thời gian thực
│   └── har-de-hieu.inline.html       # Bản standalone inline
│
├── reports/                          # Báo cáo kết quả tổng hợp
│   └── UCI_HAR_EDA_Report.html       # Báo cáo HTML EDA tương tác sinh từ ydata-profiling
│
├── docs/                             # Tài liệu chi tiết về dự án và dữ liệu
│   └── Dataset.md                    # Tài liệu giải thích chuyên sâu về bộ dữ liệu UCI HAR
│
├── attachments/                      # Hình ảnh minh họa cấu trúc dữ liệu và ma trận
│   ├── feature_matrix.jpg
│   └── features-name.jpg
│
├── tests/                            # Kiểm thử tự động (Unit tests)
│   └── har_playback.test.cjs         # Test logic đồng bộ thời gian và bounds của Web 3D
│
├── requirements.txt                  # Danh mục thư viện Python phụ thuộc
├── .gitignore                        # Quy tắc bỏ qua dữ liệu nặng, cache và môi trường ảo
└── README.md                         # Tài liệu hướng dẫn dự án (tệp hiện tại)
```

---

## ⚙️ Quy trình phân tích & Pipeline

```mermaid
flowchart TD
    A["Dữ liệu cảm biến 50Hz\n(Accelerometer & Gyroscope)"] --> B["Cắt cửa sổ trượt 2.56s (128 mẫu)\nĐộ chồng lấp 50% (64 mẫu)"]
    B --> C["Trích xuất 561 đặc trưng\n(Miền thời gian & tần số)"]
    C --> D["Khám phá dữ liệu (EDA)\n- Kiểm tra cân bằng nhãn\n- Phân tích tương quan & ngoại lai\n- Giảm chiều PCA"]
    D --> E["Thiết kế Cross-Validation\nGroupKFold (5 Folds theo Subject ID)\nTránh rò rỉ dữ liệu (Data Leakage)"]
    E --> F["Huấn luyện & Tối ưu Siêu tham số\n- K-Nearest Neighbors (KNN)\n- Random Forest\n(So sánh: Gốc, Chuẩn hóa, Chọn đặc trưng)"]
    F --> G["Đánh giá trên tập Test độc lập\n(9 đối tượng chưa từng xuất hiện)"]
    G --> H["Lựa chọn Mô hình quán quân\nRandomForest_standardized (Acc ~93%)"]
```

> [!IMPORTANT]
> **Chiến lược kiểm định không rò rỉ dữ liệu (GroupKFold Cross-Validation)**:
> Không chia ngẫu nhiên từng dòng dữ liệu! Vì các cửa sổ chồng lấp 50% của cùng một người có tương quan rất cao, việc chia ngẫu nhiên sẽ gây hiện tượng rò rỉ dữ liệu (*Data Leakage*), dẫn đến kết quả ảo. Dự án sử dụng `GroupKFold` 5-fold theo `subject_id` để đảm bảo mỗi fold kiểm định một nhóm người hoàn toàn mới.

---

## 📊 Kết quả thực nghiệm & Mô hình

6 thực nghiệm được so sánh độc lập trên tập Test (2,947 mẫu / 9 đối tượng):

| Thuật toán | Tiền xử lý dữ liệu | Accuracy | F1-Macro | Precision-Macro | Recall-Macro | Đánh giá |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **StandardScaler (Chuẩn hóa)** | **92.98%** | **92.78%** | **93.06%** | **92.67%** | 🏆 **Mô hình quán quân** |
| Random Forest | Dữ liệu gốc (Original) | 92.87% | 92.71% | 93.00% | 92.59% | Hiệu năng tương đương |
| Random Forest | Feature Selection (120 features) | 90.77% | 90.55% | 91.09% | 90.39% | Giảm chiều tốt, tốc độ cao |
| KNN | Dữ liệu gốc (Original) | 90.50% | 90.17% | 91.04% | 90.00% | Khá tốt trên khoảng cách gốc |
| KNN | StandardScaler (Chuẩn hóa) | 89.04% | 88.69% | 90.17% | 88.47% | Nhạy cảm với phân phối nền |
| KNN | Feature Selection (120 features) | 88.63% | 88.31% | 89.16% | 88.16% | Nhẹ hơn nhưng giảm độ chính xác |

### Chi tiết F1-Score theo từng hoạt động (Mô hình quán quân)
- 🚶 **Đi bộ (`Walking`)**: `93.67%`
- 🧗 **Lên cầu thang (`Walking Upstairs`)**: `90.99%`
- 🏃‍♂️ **Xuống cầu thang (`Walking Downstairs`)**: `90.29%`
- 🪑 **Ngồi (`Sitting`)**: `90.38%`
- 🧍 **Đứng (`Standing`)**: `91.38%`
- 🛌 **Nằm (`Laying`)**: `100.00%`

Pipeline mô hình hoàn chỉnh được lưu trữ sẵn sàng suy luận tại:
`outputs/training/models/chosen_model.joblib`.

---

## 🌐 Ứng dụng Web 3D trực quan tương tác

Dự án cung cấp giao diện Web tương tác 3D sử dụng **Three.js** đặt tại [web/har-de-hieu.html](web/har-de-hieu.html):
- **Mô phỏng avatar 3D**: Chuyển động động học thời gian thực mô phỏng 6 hoạt động tương ứng với dữ liệu cảm biến thực tế.
- **Biểu đồ sóng tín hiệu trực tiếp**: Hiển thị đồng thời trục $X, Y, Z$ của gia tốc kế và con quay hồi chuyển theo từng khung thời gian.
- **Dự đoán thời gian thực**: Trực quan hóa xác suất dự đoán và độ tự tin của mô hình máy học đối với từng khung mẫu.
- **Hỗ trợ giao diện sáng/tối (Dark/Light Mode)** và điều chỉnh tốc độ phát lại (0.5x, 1x, 2x).

> Để trải nghiệm, bạn chỉ cần mở trực tiếp tệp `web/har-de-hieu.html` bằng trình duyệt web bất kỳ (Chrome, Safari, Firefox, Edge).

---

## 🚀 Hướng dẫn cài đặt & Sử dụng

### 1. Chuẩn bị môi trường
Yêu cầu **Python 3.10 trở lên**:

```bash
# Khởi tạo môi trường ảo
python3 -m venv .venv

# Kích hoạt môi trường ảo
# Trên macOS / Linux:
source .venv/bin/activate
# Trên Windows:
# .venv\Scripts\activate

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

### 2. Tải dữ liệu UCI HAR
Bộ dữ liệu chuẩn được đặt trong thư mục `data/`. Nếu chưa có, tải bộ dữ liệu từ UCI và giải nén sao cho cấu trúc:
```text
data/
├── features.txt
├── activity_labels.txt
├── train/
└── test/
```

### 3. Chạy script trực quan hóa tín hiệu cảm biến
Tự động trích xuất và lưu 10 biểu đồ sóng cảm biến vào `outputs/figures/`:

```bash
python scripts/uci_har_signal_plots.py
```

Tuỳ chọn tham số dòng lệnh:
```bash
python scripts/uci_har_signal_plots.py --help
python scripts/uci_har_signal_plots.py --split test --index 10 --out outputs/figures
```

### 4. Chạy các Jupyter Notebooks
Khởi động Jupyter Lab hoặc Jupyter Notebook:
```bash
jupyter lab
```
Khuyến nghị mở và chạy tuần tự các notebook trong thư mục `notebooks/`:
1. `01_UCI_HAR_Thu_thap_Tien_xu_ly.ipynb`: Tìm hiểu cách tải, giải nén và tiền xử lý dữ liệu.
2. `02_UCI_HAR_Doc_du_lieu_cuc_bo.ipynb`: Khảo sát chi tiết định dạng tệp và các kênh quán tính.
3. `03_HAR_EDA.ipynb`: Chạy quy trình phân tích thống kê khám phá dữ liệu (EDA).
4. `04_HAR_Training.ipynb`: Thực nghiệm huấn luyện mô hình KNN và Random Forest với GroupKFold.

---

## 🧪 Kiểm thử tự động

Dự án bao gồm bộ kiểm thử tự động viết bằng NodeJS Test Runner để xác minh độ tin cậy của thuật toán tính toán khung thời gian và kiểm soát biên độ dữ liệu trong ứng dụng Web 3D:

```bash
node --test tests/har_playback.test.cjs
```

Kết quả:
```text
✔ first animation callback cannot select the -1 row
✔ playback supports resume and clamps a delayed callback to the last measurement
✔ invalid indices never produce an undefined measurement in any actual window
✔ nonfinite clocks remain safe and an empty dataset fails explicitly
ℹ tests 4 | pass 4 | fail 0
```

---

## 📚 Trích dẫn & Bản quyền

Bộ dữ liệu được phát triển và công bố bởi Đại học Genoa (University of Genoa):

> Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra and Jorge L. Reyes-Ortiz.  
> **A Public Domain Dataset for Human Activity Recognition Using Smartphones**.  
> *21th European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013)*. Bruges, Belgium 24-26 April 2013.

Chi tiết bản quyền gốc và điều khoản sử dụng xem tại `data/README.txt`.
