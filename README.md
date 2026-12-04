> **V7.33 cập nhật:** đọc [README_GAME_V7_33.md](README_GAME_V7_33.md) trước. Tài liệu V7 Lite dưới đây là lịch sử kiến trúc ban đầu; phần game/driver/khởi động đã được cập nhật ở tài liệu mới. Chưa nghiệm thu gắp đặt thật.

# Xiangqi UR3e V7 Lite — Single Fixed Camera / READ-ONLY

Bản V7 phát triển từ `xiangqi_ur3e_staging` V6. Đây là bản hiệu chuẩn và xem trước tọa độ, chưa phải bản điều khiển robot tự động. Không có lệnh di chuyển robot hay ghi Modbus trong luồng V7. Game trên dashboard vẫn chạy mô phỏng như V6.

## 0. Gói Lite và model

- Bản đầy đủ có đủ 3 model. Nếu tải bản source-only, đặt ba ZIP `v7_model_1_corners.zip`, `v7_model_2_pieces_onnx.zip`, `v7_model_3_yolo.zip` cạnh `setup_once.bat` (không cần giải nén từng ZIP). Script tự giải nén đúng file và xác minh SHA-256. Không tải model từ Internet.
- Nếu đã có V6/V7 cũ, có thể chép hai ONNX đúng tên vào đường dẫn cũ `onnx/` và chép `models/camera2/xiangqi_piece_yolo.pt` vào `models/xiangqi_piece_yolo.pt`. Có thể giữ đường dẫn YOLO cũ trong thư mục Lite: prepare_models.py sẽ tự chuyển bản hợp lệ. Không chép nhầm model 4_v3.onnx.
- Mã nguồn dùng `models/xiangqi_piece_yolo.pt`, không còn thư mục camera2 trong luồng mới. Giữ V6/V7 cũ riêng làm bản lưu dữ liệu hiệu chuẩn và tài liệu tay gắp. Không ghi đè project cũ.

## 1. Chạy trên Windows

- Cài Python 3.12 x64 (có Python Launcher `py`) và Node.js LTS nếu chưa có.
- Giải nén vào thư mục mới, không chép đè V6. Chạy `setup_once.bat` lần đầu. Script tạo `.venv`, cài Python packages (ONNX Runtime, OpenCV, Gradio, ur-rtde, YOLO), `npm ci`, kiểm tra model và chạy test. Cần Internet để cài dependencies.
- Chạy `run_all.bat` (hoặc `start_all.bat` tương thích tên cũ). Dashboard: `http://localhost:3000`; Camera 1 + Workbench: `http://localhost:7860`. Nếu trình duyệt mở trước lúc service sẵn sàng, tải lại trang.
- Chọn một webcam trong giao diện Gradio; iVCam hoặc USB đều được nếu browser thấy camera. Không bật Camera 2. Không chạy V6 đồng thời (trùng port/camera). Chỉ dùng localhost, một người vận hành. Đóng hai cửa sổ terminal để dừng.
- IP robot lấy từ `config/ur3e_real.yaml` (mặc định `192.168.1.10` theo V6). Chỉ nút đọc pose mới kết nối RTDEReceive. Không khởi chạy robot client cũ.

## 2. Mục tiêu 1: thấy 90 giao điểm

1. Gắn camera cứng, nhìn thẳng xuống, thấy toàn bộ lưới 9 cột × 10 hàng; bàn cố định so với Base. Giá đỡ phải ở ngoài vùng chuyển động đã đánh giá. Chọn focus, zoom và kích thước ảnh cố định; không xoay/flip ảnh sau hiệu chuẩn.
2. Tắt checkbox gửi trạng thái game khi hiệu chuẩn. Nhìn ảnh Keypoints, kiểm tra bốn nhãn A0/A8/J0/J8 đúng theo quy ước bàn điện tử. Điểm phải là giao điểm đường kẻ ngoài cùng, không phải mép gỗ. Không chấp nhận xoay/đảo nhãn dù hình học nhìn hợp lý.
3. 90 chấm xanh là lưới chiếu từ 4 keypoint. Khi có đủ 8 frame hợp lệ và ổn định, xác nhận bố trí và nhấn **Khóa 4 góc**. Khóa mới xóa toàn bộ dữ liệu đo cũ. Ngưỡng mặc định score 0.35 (score SimCC, không phải xác suất đã hiệu chuẩn), drift 5 px, 8 frame; chỉ là giá trị thử nghiệm, chỉnh trong `config/camera1_fixed.yaml` sau đo thực.
4. Chọn E4 hoặc bất kỳ điểm nào và nhấn **Xem pixel và Base**. Khi chưa đo Base, trường Base là null. Có thể xuất CSV/JSON với trạng thái chưa đạt. Không lấy số trong CSV để chạy robot.

## 3. Mục tiêu 2: hiệu chuẩn Base (chỉ đọc)

- Xác nhận TCP, payload và điểm chuẩn vật lý của công cụ sau khi bỏ camera gắn tay nếu có; không mặc định TCP175 là tâm tiếp xúc. Không dùng bộ Hand-Eye D455f V6. Dùng datum đã đo/kiểm chứng, cùng hướng công cụ ở tất cả các điểm. Nếu datum lệch TCP thì các giá trị xuất ra là pose TCP khi datum trùng vị trí, KHÔNG phải tọa độ vật lý mặt bàn tại gốc TCP; không cộng offset suy đoán. Chưa có module xác minh offset điểm gắp.
- Chỉ người vận hành được huấn luyện thao tác Teach Pendant theo quy trình an toàn của phòng lab. Không cho chương trình tự di chuyển robot. Sau mỗi lần đưa datum đến đúng giao điểm, robot phải đứng yên, chọn giao điểm, xác nhận và bấm **Đọc pose UR3e (chỉ đọc)**. Chương trình đọc 5 mẫu RTDE, kiểm tra tốc độ/độ dao động rồi lưu median. Giữ camera thấy các góc; nếu tool che góc, chọn bố trí đo khác an toàn để quan sát. Không vô hiệu hóa kiểm tra drift để ép lưu.
- Đo theo thứ tự A0, A8, J0 (fit), rồi J8, E4, B7, I1 (held-out). Ghi lại điểm fit sẽ xóa các điểm held-out để tránh PASS cũ.
- Kiểm tra sai số `board_validation`: RMS XYZ ≤ 2 mm, max XYZ ≤ 3 mm, đủ 4 điểm độc lập. Đây là ngưỡng dự kiến cần xác nhận theo cơ khí gắp. PASS chỉ có ý nghĩa đối với datum, hướng và phép đo hiện tại, không bảo đảm khả năng gắp.
- Kiểm chứng ánh xạ ảnh độc lập: mở khu vực YOLO, chọn lần lượt E4/B7/I1, nhấn **Chụp ảnh không vẽ lưới để đo pixel**, click giao điểm đường kẻ thật trên ảnh không chú thích hoặc nhập u,v. Xác nhận pixel là giao điểm trên mặt bàn, bấm **Ghi pixel kiểm chứng mặt bàn**. Không click chấm dự đoán. `board_pixel_validation` yêu cầu đủ 3 điểm, max ≤ 3 mm. Chỉ khi cả hai bộ kiểm tra đạt và camera không drift thì JSON mới có `coordinate_validation_pass: true`. Đây không phải giấy phép chuyển động.
- Xuất CSV/JSON từ nút tương ứng. Dữ liệu `calibration_v7/board_session.json` lưu riêng, không tự sửa config robot V6. `calibration_v7/export/board_coordinates.json` gồm 90 điểm, pixel, 6-value TCP pose tham chiếu (m/rad), kết quả kiểm chứng; CSV dùng m/rad, px. `motion_authorized` luôn false. Nếu thay camera, vị trí, độ phân giải, crop/zoom, bàn, TCP hoặc datum: khóa lại và đo lại. Drift so với 4 góc chỉ bắt được biến đổi hình học nhìn thấy, không thay thế xác nhận bố trí.

## 4. Mục tiêu 3: YOLO trên cùng Camera 1

- Dùng lại `models/xiangqi_piece_yolo.pt` (chỉ là file model, không mở Camera 2). Chạy nút YOLO snapshot; ảnh RGB từ chính webcam đang dùng ONNX. Kết quả raw có bbox, tâm, class, confidence. Mô hình chưa được kiểm thử góc nhìn overhead.
- Không dùng homography mặt bàn trực tiếp cho mặt trên quân. Đo độ cao quân thực tế. Đặt dấu chuẩn nhỏ ở đúng tâm giao điểm, trên mặt phẳng có cùng độ cao với mặt trên quân. Với camera giữ nguyên, chụp ảnh không vẽ lưới, click tâm dấu, ghi **điểm mặt trên** lần lượt A0/A8/J0/J8. Sau đó đo độc lập E4/B7/I1. `top_validation` max ≤ 3 mm cho đủ 3 điểm. Không dùng lưới hoặc điểm YOLO để tự tạo dữ liệu chuẩn.
- Khi cả 3 nhóm kiểm chứng đạt, YOLO ghép tâm với giao điểm gần nhất trong bán kính 0.35 bước lưới, loại nhãn không biết/ghép trùng. Kết quả tọa độ là XYZ tham chiếu datum trên mặt bàn, không phải pose gắp. Nút xem trước cho chọn ô nguồn/đích thủ công, ghi `calibration_v7/export/piece_preview.json`; không gửi lệnh tới server/robot. Nút này có thể chậm khi load model lần đầu; ảnh quá 5s bị chặn ánh xạ, chạy lại trên frame mới. Không dùng phát hiện đơn-frame làm tín hiệu gắp tự động.
- Một mặt phẳng trên chỉ hợp lệ với các quân có chiều cao tương đương; nếu khác chiều cao cần hiệu chuẩn riêng. Tâm bbox có thể lệch tâm mặt quân, cần đối chiếu thực tế (hoặc keypoint/segmentation). Nếu ảnh che khuất, phát hiện không chắc chắn, ô đích không rõ hoặc nhiều quân, không coi preview là nước đi sẵn sàng.

## 5. Hiệu chỉnh méo Camera 1

Mặc định chưa có intrinsics vì chưa có dữ liệu Camera 1 thật. Preview vẫn chạy ảnh gốc. Để đo chính xác, chụp ≥12 ảnh đa dạng của bàn hiệu chuẩn checkerboard có kích thước đo thật, cùng camera, focus, độ phân giải, không resize/crop; chuyển ảnh vào `calibration_images/`. Ví dụ minh họa cho mẫu có 9×6 **góc trong** và ô 20 mm (thay đúng thông số tấm thật):

```bat
.venv\Scripts\python.exe calibrate_intrinsics.py --images "calibration_images/*.png" --cols 9 --rows 6 --square-mm 20
```

Kiểm tra RMS và lỗi từng ảnh; phải kiểm chứng độc lập tại bàn cờ. Sau đó sửa `intrinsics_file: calibration_v7/camera1_intrinsics.json` trong `config/camera1_fixed.yaml` và khởi động lại. Cấu hình nội tại thay đổi tự xóa khóa cũ. Không tái dùng intrinsics D455f nếu khác camera/profile.

## 6. Chơi cờ / công việc tiếp theo

Bật checkbox gửi trạng thái game khi không hiệu chuẩn và camera thấy rõ bàn; server giữ logic đồng thuận và luật cờ cũ. Dashboard chơi mô phỏng, không điều khiển phần cứng. Chưa tích hợp tự động game move → physical task, chưa có driver SUSGRIP-2F đã xác minh, chưa có Z gắp, hướng ngón, offset contact, khay quân bị ăn, workspace/va chạm, hoặc state machine an toàn. Cần nghiệm thu các bước này trước khi cấp quyền robot chuyển động. Không mở khóa `enable_motion` dựa vào kết quả V7.

## 7. File chính

- `app.py`: một webcam, ONNX nhận diện + overlay, workbench và YOLO snapshot.
- `vision/fixed_camera.py`: homography, lưới, kiểm tra drift, Base geometry, top-plane, export.
- `vision/yolo_detector.py`: adapter thuần RGB sao chép từ V6.
- `calibrate_intrinsics.py`: hiệu chuẩn intrinsics offline.
- `config/camera1_fixed.yaml`: ngưỡng và cấu hình camera.
- `tests/test_v7_fixed_camera.py`: kiểm thử số học/guard bằng dữ liệu giả lập, không phải dữ liệu robot thật.
- `setup_once.bat`, `run_all.bat`: V7.
- `robot_controller/`: giữ module đọc pose, hình học và adapter RTDE đã có làm nền tảng tích hợp sau này. Không khởi chạy robot client cũ trong V7.
- Bỏ Camera 2, depth, Hand-Eye, RealSense, model trùng, model ONNX cũ, ảnh/dữ liệu huấn luyện và ROS/Gazebo SUSGRIP. Driver tay gắp thật vẫn chưa triển khai.

## 8. Kết quả kiểm tra tại môi trường xây dựng

- Kiểm thử bản Lite: xem `TEST_RESULTS.txt`.
- Không có camera/UR3e thật; runtime ONNX, YOLO và RTDE không được cài trong môi trường tạo ZIP; chưa kiểm thử inference thật, browser streaming, Windows batch và phần cứng. Chạy setup trên PC đích, kiểm tra console. Không có dữ liệu tọa độ robot giả được ghi vào config.
