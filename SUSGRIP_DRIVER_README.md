# SUSGRIP-2F / V7 Native Driver 0.3.0

Dựa trên Apicoo Manual SG.2.1 (05/05/2026), trang in 14, 33–34, 40–67. Firmware 2.4.5–2.4.255; thiết bị người dùng 2.4.6, ID 2, COM3, 115200, 8N1. Không phụ thuộc thư viện cũ, không gửi lệnh UR3e. Không sửa project V7 chính (chưa có source V7).

## Chạy Windows

1. Giải nén thư mục `susgrip_v7` vào thư mục riêng; không chạy trong ZIP. Chạy `setup_once.bat`; `run_all.bat` cũng tự setup nếu cần. `run_tests.bat` chạy test offline. Log tại `logs/`.
2. Tắt AUC và các chương trình khác đang giữ COM. GUI mặc định hardware, Connect chỉ đọc. Đảm bảo robot cố định, vùng kẹp trống, bộ ngón và nguồn đã kiểm tra, hệ thống dừng vật lý sẵn sàng, có người được huấn luyện giám sát.
3. GUI đọc tham số hiện tại vào các ô. ARM chỉ bật điều khiển thủ công của GUI (không phải điều kiện API). Kéo slider rồi GO, hoặc bật Execute position on mouse release. Không gửi khi kéo, không popup cho mỗi lệnh, không gửi tự động lúc kết nối. GUI chỉ gửi một yêu cầu tại một thời điểm khi đứng yên. EMCY STOP gửi lệnh dừng phần mềm ngay; có thể làm rơi vật. EMCY RELEASE yêu cầu xác nhận riêng, không tự xóa lỗi. DISARM GUI/ngắt COM không dừng chuyển động đang diễn ra.
4. Vị trí danh định 1–130 mm khi offset 0; 0 không phải mục tiêu hợp lệ ở cấu hình đó. Offset khác 0 được đọc và dịch giới hạn danh định. Manual mâu thuẫn về mã hóa vị trí âm (trang 55 vs 62), nên phiên bản này chỉ gửi vị trí không âm; không tự sửa offset. Hành trình thực tế phụ thuộc bộ ngón. Tốc độ tối đa danh định 240 mm/s; lực giữ 0–100% ở Normal/Uncaged OFF. Tốc độ/gia tốc có thể được firmware tự giới hạn. Dịch chuyển <=10 mm bỏ qua profile tốc độ/gia tốc; không phải lỗi. Ngưỡng va chạm khác lực giữ, không suy ra N từ %.

## API cho V7

Cài trong môi trường Python của V7: `python -m pip install -e .\susgrip_v7` (hoặc thêm thư mục vào đường dẫn import). Chỉ một chương trình sở hữu COM; đóng GUI trước khi V7 sử dụng. `python v7_example.py` chạy mô phỏng.

```python
from susgrip_control import GripperController

g = GripperController(mode='simulation')  # hardware: mode='hardware', port='COM3', slave=2, baud=115200
try:
    s = g.connect()                       # chỉ đọc
    g.move_to(60)                         # chỉ ghi position, giữ tham số thiết bị
    outcome, s = g.wait_until_done()      # reached/contact/full_force
    print(outcome, s.as_dict())
finally:
    g.disconnect()
```

- `move_to(position_mm, speed_mm_s=None, force_percent=None, accel_mm_s2=None, deform_mm=None, collision_marms=None)` gửi đúng thanh ghi được truyền; ghi tham số trước vị trí. `None` không ghi. Không tự đặt lại lực, tốc độ hoặc collision. `allow_step` được giữ tương thích nhưng không còn là điều kiện. `last_parameters` lưu giá trị thực đọc lại (firmware có thể clamp speed/accel). Nếu lực, deform, collision đọc lại sai, không gửi position; những tham số đã ghi không được rollback tự động.
- `open(position_mm=60)` / `close(position_mm=30)` giữ preset API cũ để không làm hỏng caller, không phải giới hạn thiết bị. V7 nên truyền vị trí đã hiệu chuẩn rõ ràng. `travel_min`, `travel_max` chỉ áp dụng nếu caller chủ động cung cấp; mặc định không có giới hạn bench.
- `status()` đọc FC04; `inspect()` đọc thông tin thiết bị và cấu hình liên quan; `position_limits(offset)` trả giới hạn danh định đã dịch. `stop()` gửi EMCY; `release_emcy()` xóa EMCY/lỗi theo tài liệu, chỉ gọi sau khi xác minh nguyên nhân. `arm()`/`disarm()` giữ tương thích GUI, chỉ là cờ GUI, không khóa direct API. V7 phải quản lý quyền vận hành, không dùng cờ GUI như interlock.
- `wait_until_done(timeout=20,poll=.15)` là helper tùy chọn, không tự gửi lệnh, timeout không đồng nghĩa đã dừng. `contact` và `full_force` là trạng thái firmware, không chứng minh đã gắp đúng quân. V7 cần kiểm tra vị trí/đối tượng và trạng thái robot trước khi nâng. Không tự retry lệnh, không auto clear lỗi.
- Giữ kiểm tra CRC, ID, FC, ACK, firmware đúng phạm vi manual, mã lỗi/EMCY, Normal mode (IO Only ghi đè lệnh). Không áp đặt OCP, hold, decay, voltage, collision bench, offset=0 hay short-step confirmation. Không bật Uncaged, không ghi cấu hình bảo vệ hay bộ nhớ. Manual mâu thuẫn đơn vị SET FORCE khi Uncaged bật (trang 46), nên không hỗ trợ ghi force_percent khi mode này bật. Không thay đổi mode/offset/OCP/hold/decay/serial settings; quản lý qua AUC. Không phải bản thay thế đầy đủ mọi tính năng cấu hình AUC.

## Kiểm thử

Xem TEST_RESULTS.txt. Driver và giao diện Tkinter được kiểm thử offline bằng mô phỏng và giả lập RTU. Chưa chạy trên Windows/thiết bị thật hoặc tích hợp trực tiếp V7. GUI và API không thay thế chức năng an toàn vật lý. Không tự khởi động tác vụ khi mở GUI.
