"""Read-only dashboard display for the existing one-camera session."""
import time
import numpy as np
from vision.a0_focus import highlight_a0, locked_diagram


def camera_health(fixed, now=None):
    now = time.monotonic() if now is None else now
    raw = fixed.raw
    if raw is None:
        return '**Camera:** Chưa nhận ảnh.'
    age = max(0., now - raw[0])
    if age > 5:
        return f'**Camera: ảnh cũ ({age:.1f} giây).** Kiểm tra nguồn iVCam; không dùng ảnh này để khóa góc.'
    h, w = raw[1].shape[:2]
    latest = fixed.latest
    if latest is None or now - latest[0] > 5:
        detail = 'chưa có 4 góc ONNX hợp lệ (có thể bị che)'
    elif fixed.data.get('corners') is None:
        detail = 'có góc ONNX, chưa khóa'
    else:
        try:
            fixed.locked()
            detail = 'khóa góc đang đạt kiểm tra'
        except ValueError:
            detail = 'ảnh trực tiếp, khóa góc chưa đạt kiểm tra'
    return f'**Camera:** {w} × {h} · ảnh {age:.1f}s trước · {detail}.'


def locked_camera_view(fixed):
    """Use only fresh, matching-resolution imagery; otherwise a clearly labeled schematic."""
    fixed.saved_lock()
    corners = fixed.data['corners']
    w, h = fixed.data['image_wh']
    u, v = corners[0]
    label = f'A0 khóa: ({u:.1f}, {v:.1f}) px. '
    try:
        frame = fixed.raw_frame()
        if frame.shape[:2] != (h,w):
            raise ValueError('Độ phân giải camera khác ảnh khóa')
    except ValueError as exc:
        return locked_diagram(corners, (w,h)), label + f'SƠ ĐỒ LƯU, không phải ảnh camera. {exc}'
    img = np.array(frame, copy=True)
    highlight_a0(img,corners)
    try:
        fixed.locked()
        detail = 'kiểm tra khóa đạt tại thời điểm chụp.'
    except ValueError:
        detail = 'khóa chưa đạt kiểm tra hiện tại; chỉ đối chiếu vị trí đã lưu, không dùng để hiệu chuẩn mới.'
    return img, label + 'SNAPSHOT CAMERA (không tự cập nhật); ' + detail
