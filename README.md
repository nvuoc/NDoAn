# Trợ lý đặt xe bằng giọng nói tiếng Việt

Ứng dụng đặt xe chạy trên Windows. Người dùng có thể nói địa điểm đón, điểm đến, số chỗ và thời gian đón, sau đó xác nhận thông tin hoặc yêu cầu chỉnh sửa. Hệ thống lưu bản nháp và biên nhận trong SQLite.

## Thành phần

- Silero VAD phát hiện lời nói, Zipformer nhận dạng tiếng Việt và Kokoro tổng hợp giọng nói.
- Qwen chạy cục bộ qua llama.cpp. LangGraph điều phối hội thoại và BM25 truy xuất chính sách.
- Backend Python giao tiếp với trình duyệt qua WebSocket. VietMap cung cấp bản đồ và dịch vụ địa điểm.

## Chạy trên Windows

Kho Git chứa mã nguồn và kiểm thử. Để chạy từ bản sao mới, cần bổ sung các thư mục sau từ bộ cài dự án.

| Đường dẫn | Nội dung cần có |
|---|---|
| `runtime/python/` | Python 3.12 và các thư viện của dự án |
| `runtime/llamacpp/` | `llama-server.exe` cùng các thư viện CUDA tương ứng |
| `models/Qwen3.5-4B-Q4_K_M.gguf` | Mô hình ngôn ngữ |
| `models/speech/zipformer/` | Encoder, decoder, joiner và tokens.txt |
| `models/speech/kokoro-lite/` | kokoro_vi_lite.onnx và config.json |

Cấu hình khởi chạy hiện tại dùng Microsoft Edge và GPU NVIDIA CUDA. Nếu chưa có `.env`, tạo bản sao từ mẫu rồi điền hai khóa VietMap vào `.env` trên máy.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\run.cmd
```

Mặc định ứng dụng mở tại `http://127.0.0.1:8765`. Nhấn Ctrl+C trong cửa sổ lệnh để dừng và tạo báo cáo. Xem [hướng dẫn chẩn đoán](HUONG_DAN_CHAN_DOAN.md) để phân tích lỗi và đo hiệu năng.

## Kiểm thử

```powershell
.\runtime\python\python.exe -E -s -B -X utf8 -m unittest discover -s tests -v
```

## Dữ liệu cục bộ

Giữ riêng tệp `.env`, bản ghi giọng nói, nhật ký hội thoại, cơ sở dữ liệu và báo cáo chứa thông tin cá nhân. Tệp `.gitignore` đã loại các thư mục mặc định chứa dữ liệu này khỏi Git.
