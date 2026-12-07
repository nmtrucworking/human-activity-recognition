# Tiểu luận UCI-HAR — NTTU | đề tài 18

## Nhập Overleaf
1. Vào https://www.overleaf.com/project → New Project → Upload Project, chọn ZIP (không giải nén).
2. Trong Settings (hoặc Menu), chọn Compiler: **XeLaTeX**, Main document: **main.tex**.
3. Recompile; Overleaf/latexmk xử lý Biber và các danh mục tự động. Nếu mục lục chưa cập nhật, Recompile lần nữa hoặc Recompile from scratch.

## Cấu trúc
- `config/metadata.tex`: thông tin bìa, GVHD, lớp, học kỳ, tháng, chế độ draft.
- `config/preamble.tex`: font, khổ, lề, tiêu đề, số trang, trích dẫn và macro.
- `frontmatter/`: hai bìa, cảm ơn, phiếu chấm, từ viết tắt, tờ nhiệm vụ.
- `chapters/`: nội dung 5 chương; sửa từng file độc lập.
- `figures/`: hình thực nghiệm; `assets/`: khung và logo lấy từ mẫu Word.
- `appendices/`: danh mục đặc trưng, mã nguồn, tái lập.
- `references.bib`: BibLaTeX, dùng `\cite{uci-har}`; hình/bảng dùng `\label` và `\ref`.

## Phân bổ dung lượng (theo phiếu đề tài)
- Chương 1: 10–12%; Chương 2: chưa quy định; Chương 3: 50–53%; Chương 4: 10–15%; Chương 5: 1–2 trang. Chưa có tổng số trang, không tự quy đổi thành chỉ tiêu cứng.

## Các quyết định cần xác nhận
- Tên tiếng Việt giữ nguyên tên đề tài số 18; tên tiếng Anh sửa lỗi gõ `Preoprocessing` thành `Preprocessing`. Phiếu đề tài dùng 'trích xuất' ở tiêu đề, nhưng yêu cầu chính là lựa chọn đặc trưng đã trích xuất; hai việc cần phân biệt trong báo cáo.
- Tên học phần lấy từ slide giới thiệu; chưa xác nhận giảng viên hướng dẫn, lớp học phần, học kỳ, năm học hoặc tháng nộp, nên để trống.
- A4; lề trái 3 cm, các lề khác 2 cm; cỡ thân bài 13 pt. Giãn dòng 1.3 được chọn làm mặc định (chỉnh trong preamble). Font Times New Roman nếu môi trường có sẵn; fallback Liberation Serif hoặc TeX Gyre Termes tương thích tiếng Việt. Không kèm file font. Khung bìa trích từ bản render Word; văn bản bìa vẫn chỉnh được.
- Hai bìa, đánh số La Mã phần đầu, Arabic từ Chương 1. Phiếu chấm tái tạo bằng LaTeX; không phải biểu mẫu gốc nguyên trạng PDF. Phụ lục thay ví dụ hình trà không liên quan bằng danh mục đặc trưng và tái lập.
- Chỉ là bản khung có nội dung dẫn nhập và thiết kế thực nghiệm đề xuất. Chưa truy cập mã nguồn, chưa chạy bộ dữ liệu, không có kết quả thực nghiệm. Các ô trống và chỉ dẫn draft là chủ ý. Tên tệp/mã lớp dự kiến cần đối chiếu với README/dữ liệu tải về.
- Thiết kế A/B/C/D là đề xuất bổ sung, không phải yêu cầu cứng của giảng viên. Baseline dùng dữ liệu đặc trưng UCI, không phải raw signal. Chọn hyperparameter bằng CV theo subject trên train; không học từ test.

## Trước khi nộp
- Điền metadata, viết lời cảm ơn và hoàn tất các đoạn `\todo{...}`.
- Điền kết quả thật và hình, xác minh nguồn tham khảo và thông tin tệp.
- Đổi `\drafttrue` thành `\draftfalse` chỉ khi hoàn thành. Lưu ý macro này chỉ ẩn chỉ dẫn, không thay thế các ô trống hoặc hình thiếu.
- Kiểm tra PDF, mục lục, trích dẫn, caption và phiếu chấm với GVHD.

## Biên dịch máy cá nhân
`latexmk -xelatex main.tex`

## Ghi chú chỉnh sửa 07/12/2026
- Đối chiếu nội dung với commit `b3dbc6921620d50262b6d1a0c05d578681a0f79c`, các bảng CSV/receipt và mã kiểm thử.
- Chương 1: văn phong báo cáo sinh viên và nguồn học thuật có DOI; Chương 2: hình tín hiệu UCI-HAR và sơ đồ TikZ; Chương 3–5: làm rõ giao thức, giới hạn và diễn giải kết quả.
- PDF đã theo dõi trong Git và thư mục `build/` chưa được tái biên dịch ở lần sửa nguồn này. Chạy `latexmk -xelatex main.tex` từ thư mục papers để tạo PDF mới và kiểm tra danh mục, hình, trích dẫn.

## Bổ sung hình ảnh 07/12/2026
- Thêm sơ đồ TikZ và hình thực nghiệm có sẵn; xem [hồ sơ nguồn hình](figures/README.md) để truy vết từng asset, CSV, notebook và commit.
- Hình giả lập ghi rõ trong caption; biểu đồ Macro-F1 và khoảng tin cậy thay biểu đồ cột cũ trong Chương 4.
- Chỉ cập nhật nguồn LaTeX và hình; không chạy lại huấn luyện, không cập nhật PDF/build. Cần biên dịch và kiểm tra bố cục trước khi nộp.
