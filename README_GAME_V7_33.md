# V7.33 – Tích hợp game với UR3e (chế độ có giám sát)

**Trạng thái:** đã nối phần mềm Game Manager ↔ Workbench ↔ HardwareCycle; chưa phải phiên bản robot đã chơi một ván thật. Không có bộ cấp tuyến mang quân đã nghiệm thu (commissioned route authority). Không tự chạy lệnh chuyển động khi khởi động, nhận WebSocket, ARM hoặc khi chưa xác nhận task. Không dùng giả lập để báo thành công phần cứng.

## 1. Kiến trúc hiện tại

```text
Một iVCam / USB webcam (Gradio :7860)
  ├── ONNX 4 góc → chỉnh phối cảnh → classifier 90 ô
  ├── đồng thuận toàn bàn qua ≥4 frame mặc định
  └── YOLO cùng ảnh → ánh xạ mặt trên quân → đối chiếu toàn bàn
                      │ BOARD_SNAPSHOT
                      ▼
Node Game Manager (:3000) → luật cờ / AI / revision / lịch sử
                      │ ROBOT_EXECUTE_MOVE (taskId, revision, beforeBoard,
                      │ from/to, piece, capturedPiece, expectedBoard)
                      ▼
SupervisedGameBridge (cùng tiến trình app.py)
  → hiện task → xác nhận cục bộ đúng mã → kiểm tra ảnh mới/registration
  → game_cycle.decode_move → HardwareCycle.run
  → route authority đã nghiệm thu → RTDE + SUSGRIP thật
  → kiểm tra phản hồi, hoàn thành và Home → ROBOT_EXECUTION_DONE
                      ▼
Node: VERIFYING → ảnh mới sau ACK khớp 90 ô + YOLO → commit → HUMAN_TURN
```

Game Manager là chủ sở hữu trạng thái game; Python không tự đổi lượt. Cầu nối sử dụng chung work_lock và GripperSession, không mở một robot_client thứ hai. RTDEControl chỉ được mở bởi chu trình phần cứng hiện có sau khi task được xác nhận, không mở lúc ARM. Cơ chế dừng phần mềm là yêu cầu hủy chu trình, không phải E-stop hoặc chức năng an toàn được chứng nhận.

### Quy ước
- Game 10 hàng × 9 cột, r=0..9, c=0..8; chuyển `(r,c)` thành A0..J8. Không đảo hàng theo phe chơi; A0 trên camera phải khớp A0 của Base registration.
- Camera game thật: đủ 90 ô, không UNKNOWN, các frame liên tiếp giống nhau; YOLO đồng thuận toàn bàn qua ánh xạ mặt trên. Kiểm tra nguồn/đích cùng danh tính quân và bàn trước task.
- Khi không có YOLO đã hiệu chuẩn, Node vẫn có thể nhận ma trận ONNX 90 ô để hiển thị/ghi nhận nước người chơi, nhưng không ARM hoặc gửi task thật.
- Trong lúc chạy HardwareCycle, luồng xuất board snapshot tạm ngừng (work_lock), bộ đệm cũ được xóa trước/sau chu trình. Sau khi ACK, server chỉ commit từ snapshot mới khớp expectedBoard và YOLO. Timestamp là thời điểm callback nhận frame ở PC, không phải timestamp phần cứng camera.
- Ăn quân: tạm dùng chế độ **người hỗ trợ lấy quân bị ăn**. Khi robot đứng yên ở Home, lấy đúng quân bị ăn ra khỏi đích và ra khỏi vùng quan sát, rồi chờ YOLO/ONNX xác nhận toàn bàn trung gian; robot thực hiện gắp quân của mình từ nguồn sang đích trống. Không tự gắp quân bị ăn vào khay vì chưa có điểm khay/đường đi đã nghiệm thu. Không đổi AI thành chỉ chọn nước không ăn quân.
- Task không tự retry. Hết 15 phút chờ/chạy task hoặc 45 giây sau ACK mà chưa xác minh được thì ERROR và yêu cầu dừng/disarm. Thời gian này là giới hạn phần mềm đề xuất, chưa đo runtime thực tế. Không dùng để bảo vệ an toàn con người.

## 2. Các điều kiện còn thiếu trong chính gói được gửi

Dữ liệu gốc được giữ nguyên, không chép ID cũ sang ID mới hoặc biến báo cáo mô phỏng thành kết quả thật.

| Dữ liệu | Kết quả rà soát |
|---|---|
| Base registration 90 ô | `71b8d5eb65b060654f6cab9d6047d7d216d89094ed0f8931f03be812bb2e40eb` |
| `pick_place/taught.json` | có hai mẫu pick/place, nhưng ID `100863b5022b7b7100e36f40cb7fdafa97124151d8d69f7e138412a77b024497` khác hiện tại; PickPlace.load từ chối |
| `board_test/verified.json` | chỉ E4, ID `e7828fad14785ae66709d86ac569c6da51a1ca91fd64cc45d65d47d033797fb1` khác hiện tại |
| `reachability/reachability.json` | cùng ID với bảng 90 ô, 450/540 pose đã kiểm tra, `complete=false` |
| `board_session.json` | `top_pixels={}`, `top_checks={}`; không có hiệu chuẩn mặt trên quân |
| `config/ur3e_real.yaml` | `enable_motion=false`, `tcp_payload_verified=false`, `collision_review_verified=false` |
| `HardwareCycle.authority` | chưa có bộ cấp tuyến được nghiệm thu; đây là chặn bắt buộc, không phải lỗi WebSocket |
| Khay quân bị ăn | chưa có tọa độ và tuyến gắp/thả đã nghiệm thu |

Không thể xác nhận chỉ từ file rằng các tuyến đã an toàn khi mang quân, vị trí ngón gắp/offset, độ giữ quân hoặc khoảng hở với các quân bên cạnh. Không thay đổi các cờ an toàn hay thông số TCP/pose/Home. Đừng mở chúng chỉ để nút ARM hoạt động.

## 3. Chạy trên PC Windows tại phòng lab

1. Giải nén vào thư mục mới; giữ bản gốc riêng. Gói chứa model và dữ liệu hiệu chuẩn bạn gửi, không chứa `.venv`. Chạy `setup_once.bat` nếu chưa có môi trường. Script cài dependency và kiểm tra import/cú pháp; đã bỏ chạy mock/smoke suite tự động trong setup, giữ mã test cũ làm lịch sử (không đại diện bản này hoặc robot thật).
2. Chạy `run_all.bat`. Dashboard http://localhost:3000, Workbench http://localhost:7860. Mặc định Hardware, không tự bật motion. Chỉ một camera ở Workbench; KHÔNG chạy `robot_controller/robot_client.py` riêng (client cũ motion-only, không dùng giao thức mới và tranh role robot).
3. Bật webcam, xác nhận hướng A0..J8, bật “Gửi trạng thái vào game”. Nếu camera/bàn/TCP đã đổi, hiệu chuẩn lại đúng quy trình. Đọc dashboard nhận diện và trạng thái client. Thấy Robot online/NOT_READY là kết nối WebSocket được nhưng điều kiện phần cứng chưa đạt, không phải kết quả gắp.
4. Tab 01 Camera / YOLO → Hiệu chuẩn mặt trên YOLO: dùng dấu chuẩn đúng tâm giao điểm và đúng độ cao mặt quân thật. Ghi 4 góc A0/A8/J0/J8 trước, rồi E4/B7/I1 độc lập; cần đủ 3 sai số kiểm chứng ≤3 mm theo ngưỡng dự án. Có thể click ảnh nguồn hoặc nhập u,v. Không dùng điểm dự đoán làm chuẩn. Khi đã đủ, nhìn chẩn đoán “YOLO + ONNX khớp toàn bộ bàn”. Không thay đổi vị trí camera trong ván.
5. Tắt gửi game và DISARM khi thao tác hiệu chuẩn. Kiểm tra registration hiện tại; đo/ghi lại hai mẫu pick và place cùng TCP, cùng phiên SUSGRIP thật, cùng registration. Không sửa tay ID. Hoàn tất các kiểm tra vật lý còn thiếu, bao gồm khay nếu muốn ăn quân tự động và kiểm tra tuyến mang quân. Đưa robot về Home theo quy trình phòng lab, kiểm tra khu vực và E-stop.
6. Sau khi người phụ trách tích hợp thực tế cung cấp route authority (mục 4), xác nhận các điều kiện cấu hình an toàn và nối SUSGRIP thật tại tab 04. Bật gửi game, chờ snapshot ổn định, chọn Hardware, chọn phe/độ khó, “Ván mới” khi bàn đúng thế chuẩn hoặc “Bắt đầu từ camera” khi nhập thế hiện tại. Xem lý do READY trong Dashboard (hover ARM, log) và chỉ ARM khi được nghiệm thu.
7. Người chơi đi trên bàn thật. Khi đến lượt robot, Dashboard hiện task; Workbench → “Game thật · xác nhận từng task” → “Đọc task đang chờ” → đọc từ ô nguồn đến ô đích; nếu ăn quân thì lấy quân bị ăn theo hướng dẫn ở trên trước. Chờ ảnh mới khớp toàn bàn. Nhập đúng taskId, xác nhận giám sát và thực hiện task. Chỉ khi log thật hoàn tất, Home và snapshot sau ACK hợp lệ, server mới chuyển lượt.
8. Nếu lỗi, không tự thử lại hoặc tự Home. Khi nguy hiểm dùng E-stop vật lý. Kiểm tra tình trạng robot, quân cờ, tay gắp; DISARM (chờ ACK), khôi phục bàn đúng trước task thất bại, chờ ảnh mới đủ 90 ô, bấm “Khôi phục sau lỗi” và xác nhận. Nếu game server đã restart, lịch sử game trong bộ nhớ không được khôi phục; phải bắt đầu lại từ thế cờ vật lý sau khi kiểm tra thiết bị.

## 4. Điểm tích hợp còn phải nghiệm thu tại lab

`app.py` tạo `HardwareCycle(pick_place, work_lock)`. Chỉ khi file Python đáng tin cậy do người tích hợp viết, `robot_controller/commissioned_authority.py`, tồn tại thì app gọi `build_authority(pick_place)`. Không có module này trong ZIP, không có flag giả để thay thế. Không thêm preview JSON làm authority. Không tải code từ mạng.

Contract có sẵn trong `robot_controller/hardware_cycle.py`:
- `authority.prepare(src,dst,reg,taught)` cung cấp một tuyến đã review cho đúng scene, nguồn/đích, registration, profile gắp, pose hiện tại. Tuyến gồm đúng 7 `motion_cycle.Leg`: `approach_source`, `lower_pick`, `lift_with_piece`, `transfer_with_piece`, `lower_place`, `lift_empty`, `home_J`; loại J,L,L,L,L,L,J theo executor hiện tại. Endpoint pick/place/Home phải đúng các pose đã dạy. Không chuyển thẳng alternate preview RRT/J thành L hoặc thay tọa độ để ép chạy.
- `route.check_environment(phase)` kiểm tra điều kiện và scene thực tế, raise nếu không hợp lệ; `route.recheck(ctl,pose,q,leg)` xác minh tuyến tại trạng thái thực, gồm giới hạn và va chạm thực; `route.check_end(pose,q,leg)` xác minh điểm đến.
- `route.verify(phase,feedback)` trả True **chỉ khi có bằng chứng độc lập thật** về trạng thái tay gắp/quân/bàn ở từng pha. Phản hồi gripper dạng candidate không đủ để xác nhận quân đang được giữ. Camera game bị khóa trong suốt chu trình, không lấy snapshot game cũ làm bằng chứng; authority cần giải pháp quan sát độc lập phù hợp với bố trí một camera hoặc giám sát trực tiếp đã nghiệm thu, không thêm camera thứ hai tùy tiện.
- Route phải được kiểm chứng đối với workcell và vật mang, không dựa chỉ vào IK, reachability, capsule proxy hoặc `motion_authorized` sửa tay. Nếu thiếu bằng chứng, provider phải chặn. Người phụ trách phòng lab phải đánh giá rủi ro, giới hạn không gian, TCP/payload/CoG, độ mở/ngón, cấu hình controller, đường đi và E-stop.

Nói cách khác, đường truyền task từ Node đến executor đã có; phần nghiệm thu và cấp tuyến vật lý cho các nước đi bất kỳ vẫn là công việc còn lại. Chưa hỗ trợ điều khiển tự động lấy quân bị ăn vào khay. Phiên bản này yêu cầu người giám sát xác nhận mỗi task; chưa phải chơi hoàn toàn tự động.

## 5. Các file đã thay đổi

- `robot_controller/supervised_game.py` (mới): client WebSocket cùng tiến trình, readiness, ARM/DISARM, task một lần, capture hỗ trợ, kiểm tra bàn mới, cancel, ACK thật, full-board consensus.
- `app.py`: bridge, UI task và hiệu chuẩn mặt trên, YOLO đối chiếu, xóa bộ đệm, chia sẻ khóa với điều khiển thủ công.
- `robot_controller/hardware_cycle.py`: thêm cancel callback trước và trong các bước, giữ các chặn thực thi cũ.
- `server/game_manager.js`: capability theo protocol, mặc định hardware, revision + beforeBoard, xác minh camera sau ACK, timeout, recovery.
- `server/server.js`: dispatch, watchdog, role cố định, loopback, kiểm tra Origin cục bộ. Đây vẫn là hệ thống local tin cậy, không phải giao thức xác thực an toàn cho mạng công cộng.
- `public/index.html`, `public/js/dashboard.js`: cập nhật trạng thái, nút dừng task phần mềm và khôi phục.
- `setup_once.bat`, `run_all.bat`, `.env.example`: cập nhật luồng khởi động, bỏ mock/smoke tự động; `.env` thực tế giữ nguyên.

## 6. Kiểm tra đã thực hiện trong môi trường tạo ZIP

- Python `py_compile` trên app.py, supervised_game.py, hardware_cycle.py.
- Node `--check` trên server.js, server/server.js, server/game_manager.js, public/js/dashboard.js.
- Đối chiếu byte toàn bộ `calibration_v7/` và `config/` với ZIP gốc: không thay đổi file nào.
- Không chạy simulator, không chạy test mock, không kết nối UR3e/SUSGRIP/camera, không thực hiện nước đi vật lý, không xác nhận inference hoặc native Windows runtime. Các báo cáo TEST_RESULTS cũ thuộc bản gốc, không phải kết quả phiên bản V7.33.
