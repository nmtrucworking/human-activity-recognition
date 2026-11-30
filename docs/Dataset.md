
Nguồn chính thức: [Human Activity Recognition Using Smartphones – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

## Thông tin tổng quan

Human Activity Recognition Using Smartphone (UCI HAR) là bộ dữu liệud được xây dựng nhằm nghiên cứu khả năng nhận dạng hoạt động của con người thông qua các cảm biến tích hợp trong điện thoại thông minh.

Bộ dữ liệu thường sử dụng trong nghiên cứu về học máy, phân loại dữ liệu, phân tích tín hiệu cảm biến và nhận dạng hoạt động.

> [!NOTE] **Bài toán cốt lõi**:
> Liệu máy tính có thể xác định một người đang đi bộ, ngồi, đứng hay nằm chỉ từ dữ liệu chuyển động do điện thoại ghi nhận?

| `#`        | Prop                  |
| ---------- | --------------------- |
| **10.299** | Mẫu dữ liệu           |
| **561**    | Đặc trưng đầu vào     |
| 30         | Người tham gia        |
| 6          | Hoạt động             |
| 50 $Hz$    | Tần số lấy mẫu        |
| 2.56 $s$   | Thời lượng mỗi cửa sổ |
Nguồn: UCI Machine Learning Repository, bộ dữ liệu ID 240. 

## Cách thu thập

30 người tham gia, trong đó độ tuổi từ **19 đến 48**, được yêu cầu thực hiện các hoạt động thông thường khi đeo điện thoại **Samsung Galaxy S II*** ở vùng thắt lưng.

Điện thoại sử dụng hai loại cảm biến chính:
- **Accelerometer** (*Gia tốc kế*): ghi nhận gia tốc theo ba trục $X, Y, Z$.
- **Gyroscope** (*Con quay hồi chuyển*): ghi nhận vận tốc theo ba trục $X, Y, Z$.

Các tín hiệu được ghi ở **tần số $50 Hz$**, sau đó lọc nhiễu, chia thành các cửa sổ dài **2.56s** với mức chồng lần 50%, và trích xuất thành 561 đặc trưng thống kê.

## Sáu hoạt động được ghi nhận

| State | Activity           | fields               |
| ----- | ------------------ | -------------------- |
| Động  | Đi bộ              | `walking`            |
| Động  | Đi lên cầu thang   | `walking_upstairs`   |
| Động  | Đi xuống cầu thang | `walking_downstairs` |
| Tĩnh  | Ngồi               | `sitting`            |
| Tĩnh  | Đứng               | `standing`           |
| Tĩnh  | Nằm                | `laying`             |


## Giải thích 9 kênh tín hiệu đầu vào

Bộ dữ liệu UCI HAR cung cấp 9 kênh tín hiệu quán tính (Intertial Signals) sau tiền xử lý.


|     |     |     |     |
| --- | --- | --- | --- |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
|     |     |     |     |
