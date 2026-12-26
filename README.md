# Dự đoán chất lượng không khí sử dụng Random Forest Regression

**Bài tập lớn môn Học máy** · Nguyễn Thạc Gia Huy · MSSV **2451160791**

[Đọc báo cáo PDF](output/pdf/Bao_cao_Hoc_may_2451160791.pdf) · [Xem notebook đã chạy](AirQuality.ipynb) · [Xem kết quả từng giờ](results/predictions.csv)

Nếu chỉ có tín hiệu cảm biến tại một trạm, ta có thể ước lượng điểm chất lượng không khí tính từ máy đo tham chiếu với sai số bao nhiêu? Bài làm kết hợp hai yêu cầu của đề tài *Air Quality Index using Random Forest Regression*.

- **Hồi quy** bằng Random Forest để ước lượng điểm tổng hợp từ CO và NO₂ trong cùng giờ.
- **Phân loại nhị phân** để nhận diện giờ có điểm lớn hơn 50. So sánh việc đặt ngưỡng trên kết quả hồi quy với Logistic Regression, LinearSVC và SVC dùng nhân RBF.

> **Phạm vi áp dụng**
> [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) không có nhãn AQI hay số đo PM₁₀, PM₂.₅. Theo [Quyết định 1459/QĐ-TCMT năm 2019](https://vea.mae.gov.vn/Data/files/QD%201459%20TCMT%20ngay%2012_11_2019%20AQI%281%29.pdf#page=4), VN_AQI cần ít nhất một trong hai thông số bụi. Điểm CO và NO₂ trong bài chỉ dùng cho thực nghiệm học máy. Không sử dụng để công bố VN_AQI hoặc đưa ra khuyến cáo sức khỏe.

## Kết quả trên 1.358 giờ kiểm thử

Random Forest giảm **57,6% MAE** so với dự đoán bằng trung vị của tập học. Khi điểm tham chiếu vượt 80, rừng thường dự đoán thấp, với độ lệch trung bình −15,56 điểm trong nhóm này.

| Hồi quy | MAE (điểm) ↓ | RMSE (điểm) ↓ | R² ↑ |
|---|---:|---:|---:|
| Trung vị | 24,42 | 29,36 | −0,738 |
| Ridge | 11,52 | 14,84 | 0,556 |
| **Random Forest** | **10,36** | **13,26** | **0,645** |

![So sánh dự đoán của Random Forest với điểm tham chiếu trên toàn tập kiểm thử và trong bảy ngày đầu](results/figures/regression.png)

Lớp 1 chiếm 80,19% số giờ kiểm thử. Chỉ đoán lớp 1 cũng đạt accuracy 80,19% nhưng bỏ qua cả 269 giờ của lớp 0. Vì vậy tiêu chí chọn bộ phân loại là **độ chính xác cân bằng (BA)**, trung bình tỷ lệ nhận đúng của hai lớp.

| Phân loại | Accuracy | BA | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Lớp đa số | 80,19% | 50,00% | 80,19% | 100,00% | 0,8901 | 0,5000 |
| Random Forest > 50 | 90,57% | 91,46% | 98,10% | 89,99% | 0,9387 | 0,9718 |
| Logistic Regression | 88,66% | 90,97% | 98,55% | 87,14% | 0,9250 | 0,9682 |
| LinearSVC | 88,44% | 90,83% | 98,54% | 86,87% | 0,9234 | 0,9684 |
| **SVC (RBF)** | **90,65%** | **92,21%** | **98,59%** | **89,62%** | **0,9389** | **0,9751** |

SVC phát hiện 976 trong 1.089 giờ vượt ngưỡng, bỏ sót 113 và báo vượt nhầm 14 giờ. Dùng ngưỡng trên điểm của rừng phát hiện thêm 4 giờ nhưng báo vượt nhầm thêm 5 giờ. Các tỷ lệ trong ma trận dưới đây được tính theo hàng.

![Mức tăng MAE khi xáo trộn từng biến và ma trận nhầm lẫn của SVC](results/figures/diagnostics.png)

## Chạy lại thí nghiệm

Dùng Python 3.12 bản 64 bit. Nếu đã có môi trường `.venv` với đủ thư viện, bắt đầu từ lệnh chạy `train.py`.

### Windows PowerShell

```powershell
git clone https://github.com/rainlyyy/Machine_Learning.git
Set-Location Machine_Learning
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe predict.py examples/sensors.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### macOS hoặc Linux

```bash
git clone https://github.com/rainlyyy/Machine_Learning.git
cd Machine_Learning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python predict.py examples/sensors.csv
python -m unittest discover -s tests -v
```

Khi chạy lần đầu, `train.py` tải [ZIP gốc của UCI](https://archive.ics.uci.edu/static/public/360/air+quality.zip), kiểm tra SHA-256 của CSV rồi lưu ZIP dưới `data/raw/air+quality.zip`. Nếu cần chạy ngoại tuyến, đặt sẵn tệp ZIP tại đúng đường dẫn. Kho mã chỉ chứa mẫu minh họa, mã nguồn và kết quả. Mô hình được tạo tại `models/air_quality.joblib` sau khi chạy huấn luyện.

Để chạy [notebook](AirQuality.ipynb), cài thêm `ipykernel` vào cùng môi trường Python, mở bằng VS Code hoặc Jupyter, chọn kernel của dự án và chạy từ đầu. Notebook tự huấn luyện lại. Nếu có `results/predictions.csv`, notebook so sánh dự đoán của tất cả mô hình với tệp này.

### Thử dự đoán

Tệp [examples/sensors.csv](examples/sensors.csv) chứa ba giờ kiểm thử đã bỏ toàn bộ cột tham chiếu. CSV đầu vào dùng dấu phẩy phân cột, dấu chấm thập phân và thời gian dạng `YYYY-MM-DD HH:MM:SS`. Mỗi hàng cần ít nhất một kênh PT08 có số đo.

| Thời gian | Điểm rừng | Lớp theo điểm rừng | Lớp SVC | Điểm tham chiếu |
|---|---:|---:|---:|---:|
| 01/02/2005 09h | 94,6083 | 1 | 1 | 99 |
| 08/02/2005 00h | 50,0087 | 1 | 0 | 45 |
| 08/02/2005 02h | 28,4874 | 0 | 0 | 25 |

Cột điểm tham chiếu trong bảng dùng để đối chiếu sau dự đoán. Chương trình trả về `score_rf`, `class_rf` và `class_direct`. Ở hàng thứ hai, 50,0087 lớn hơn 50 nên rừng cho lớp 1 dù làm tròn số này về số nguyên sẽ cho 50.

## Dữ liệu, nhãn và kiểm định

1. **Làm sạch.** Đọc CSV theo định dạng UCI, thay mã −200 bằng giá trị thiếu, bỏ dòng và cột rỗng, ghép ngày với giờ. Trang UCI ghi 9.358 mẫu, CSV thực tế có 9.357 giờ. Bỏ 2.099 giờ thiếu CO hoặc NO₂ và 317 giờ còn lại mất cả năm kênh PT08. Giữ **6.941 giờ**.
2. **Tạo nhãn.** Đổi CO từ mg/m³ sang µg/m³. Nội suy riêng CO và NO₂ theo [công thức 1 và Bảng 2](https://vea.mae.gov.vn/Data/files/QD%201459%20TCMT%20ngay%2012_11_2019%20AQI%281%29.pdf#page=5). Lấy điểm lớn hơn, làm tròn số nguyên với 0,5 làm tròn lên. Lớp 1 tương ứng điểm > 50, lớp 0 tương ứng điểm ≤ 50. Chỉ 6 giờ có điểm CO lớn hơn điểm NO₂ nên kết quả chủ yếu phản ánh NO₂.
3. **Chọn 11 đặc trưng.** Năm kênh PT08, nhiệt độ, độ ẩm tương đối, độ ẩm tuyệt đối, sin và cos của giờ, cờ cuối tuần. Loại tất cả cột `(GT)` để tránh lộ nhãn. PT08.S5 là tín hiệu cảm biến hướng O₃. CSV không có áp suất khí quyển.
4. **Chọn tham số.** Kiểm định lần lượt từng tháng từ 10/2004 đến 01/2005. Mỗi lượt chỉ học từ các tháng trước đó. Trung vị để bù thiếu và tham số chuẩn hóa được ước lượng trong từng pipeline. [Kết quả 13 cấu hình](results/validation.csv) cho thấy Random Forest 200 cây, `max_features=0.6`, `min_samples_leaf=8` có MAE thấp nhất. SVC RBF với `C=0.1` có BA trung bình cao nhất trong ba bộ phân loại trực tiếp.
5. **Đánh giá.** Học lại trên 5.583 giờ trước 01/02/2005, giữ riêng 1.358 giờ từ 01/02 đến 04/04/2005. Chỉ dùng phép hoán vị biến để diễn giải sau khi đánh giá. Kết quả đo khả năng ước lượng **cùng giờ** tại một trạm ở Ý. Muốn dự báo giờ kế tiếp hoặc áp dụng ở trạm khác cần thiết kế và đánh giá lại.

![Tỷ lệ giờ vượt ngưỡng theo tháng trong hai giai đoạn](results/figures/monthly.png)

## Tra cứu mã và kết quả

| Tệp | Nội dung |
|---|---|
| [data.py](air_quality/data.py) | Đọc dữ liệu, quy đổi đơn vị, tạo nhãn và đặc trưng |
| [experiment.py](air_quality/experiment.py) | Kiểm định theo tháng, lựa chọn mô hình, tính các chỉ số đánh giá |
| [plots.py](air_quality/plots.py) | Vẽ bốn biểu đồ trong báo cáo |
| [train.py](train.py) · [predict.py](predict.py) | Chạy thí nghiệm, lưu mô hình và dự đoán trên CSV mới |
| [tests](tests/test_air_quality.py) | Kiểm thử mốc nội suy, dữ liệu thiếu, đặc trưng, thứ tự thời gian và chỉ số đánh giá |
| [Hồi quy](results/regression.csv) · [Phân loại](results/classification.csv) · [Độ quan trọng](results/importance.csv) | Kết quả đầy đủ để đối chiếu |

## Tài liệu tham khảo

- Vito, S. (2008). [Air Quality](https://doi.org/10.24432/C59K5F). UCI Machine Learning Repository. Dữ liệu mẫu và kết quả đã qua xử lý phục vụ học tập, nghiên cứu. Trang UCI ghi giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Tổng cục Môi trường (2019). [Quyết định 1459/QĐ-TCMT](https://vea.mae.gov.vn/Data/files/QD%201459%20TCMT%20ngay%2012_11_2019%20AQI%281%29.pdf), mục 2.1 và 2.2.1.
- Scikit-learn. [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html), [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer, chương 4 và 7.
