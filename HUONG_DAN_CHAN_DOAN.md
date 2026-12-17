# Kiểm tra một phiên đặt xe

Mở PowerShell trong thư mục dự án. Chạy `.\run.cmd` như trước. Để dừng, nhấn **Ctrl+C trong cửa sổ chạy ứng dụng** và chờ dòng “Báo cáo chẩn đoán”. Đóng riêng cửa sổ Edge vẫn để backend chạy.

## Khi gặp lỗi

1. Nhấn **Đánh dấu lượt có lỗi** ngay sau câu trả lời cần kiểm tra. Hệ thống gắn dấu với lượt gần nhất trên kết nối đó. Nếu chưa có lượt, dấu chỉ gắn với phiên.
2. Mở `data/logs/<mã phiên>/reports/report.html`. Trong bảng sự cố, xem mã lỗi, bằng chứng, thời điểm và số lượt. Tìm đến lượt tương ứng rồi mở **Chi tiết từng phép đo**.
3. Dùng `action_id` để tìm các sự kiện trong `conversation*.jsonl`. Theo `request_id` nếu Qwen thử nhiều lần, `lookup_id` khi tra địa điểm, hoặc cặp `connection_id` và `playback_id` khi điều tra phát âm thanh. Xem thêm `backend.log`, `qwen.log` và `launcher.log`.
4. Xem lỗi đầu tiên trong chuỗi. Ví dụ, `HTTPStatusError` kèm 503 là dịch vụ chưa sẵn sàng. `ReadTimeout` là hết thời gian chờ dữ liệu. Cả hai đều có thể khiến RAG trả `qwen_unavailable`. Tải GPU tại thời điểm đó chỉ là bằng chứng bổ sung.

## Chế độ ghi dữ liệu

| Lệnh | Phạm vi |
|---|---|
| `.\run.cmd` | Nhật ký hội thoại, trạng thái đặt xe, sự cố, thời gian và tài nguyên |
| `.\run.cmd --record-mic` | Thêm WAV toàn phiên mic theo cách ghi cũ |
| `.\run.cmd --record-audio` | Thêm WAV toàn phiên mic, từng đoạn vào Zipformer và phản hồi phát ra từ backend |
| `.\run.cmd --debug-trace` | Thêm yêu cầu và phản hồi Qwen, phản hồi VietMap, ứng viên, xác suất VAD từng cửa sổ |
| `.\run.cmd --record-audio --debug-trace` | Kết hợp cả hai cho buổi thử đã được đồng ý |

Các tệp gốc có thể chứa địa chỉ, tọa độ, nội dung hội thoại và giọng nói. Chỉ ghi âm khi có sự đồng ý. Khóa VietMap đã cấu hình được lọc trước khi ghi nhật ký. Không chia sẻ cả thư mục gốc. Dữ liệu lưu cục bộ đến khi người dùng xóa. Những phiên dài có thể chiếm nhiều dung lượng, đặc biệt với WAV và debug. Một giờ mic mono 16 kHz PCM16 chiếm khoảng 110 MiB, chưa tính âm thanh từng lượt.

## Tạo lại báo cáo và đối chiếu

Các lệnh sau sử dụng Python đi kèm dự án.

```powershell
$python = ".\runtime\python\python.exe"
& $python -E -s -B -X utf8 -m core.diagnostics report --latest
& $python -E -s -B -X utf8 -m core.diagnostics report --latest --public
& $python -E -s -B -X utf8 -m core.diagnostics replay --latest
& $python -E -s -B -X utf8 -m core.diagnostics replay --latest --audio
```

- Dùng `--run-dir ".\data\logs\<mã phiên>"` thay cho `--latest` để chọn một lần chạy. Nếu dùng `--data-dir` khi mở ứng dụng, truyền cùng thư mục với `--latest`.
- Lệnh `report` có thể đọc phiên cũ hoặc bị ngắt giữa chừng. Bản đang chạy có thể thiếu các bản ghi chưa ghi xuống đĩa. Báo cáo giữ nguyên nhật ký gốc và cập nhật các tệp tổng hợp. Bản `--public` nằm trong `reports_public`, ẩn nội dung hội thoại, loại bỏ tệp âm thanh và giữ mã định danh kỹ thuật. Hãy xem lại trước khi chia sẻ.
- Lệnh `replay` tạo SQLite tạm, chạy tuần tự các hành động đã ghi và dùng phản hồi lưu từ `--debug-trace`. Mọi yêu cầu đi qua bộ mô phỏng nội bộ. Nếu thiếu phản hồi, công cụ ghi cảnh báo và trả lỗi giả lập. Không tạo cuốc trên cơ sở dữ liệu thật.
- Thêm `--audio` để nhận dạng lại từng đoạn WAV đầu vào đã có. Dùng `--draft-id <UUID>` để giới hạn bản nháp. Xem `reports/replay.json` và `reports/replay_audio.json`. Trường `matches` so sánh trạng thái, phiên bản và số chỗ. Hãy kiểm tra thêm `warnings` và `missing_responses`. Các bản nháp tiếp tục từ phiên cũ, câu có thời gian tương đối, tác vụ đồng thời, ngắt lời và thao tác trình duyệt có thể diễn ra khác khi chạy lại.
- So sánh hai thư mục phiên bằng `& $python -E -s -B -X utf8 -m core.diagnostics compare ".\data\logs\<phiên trước>" ".\data\logs\<phiên sau>"`. Mở `reports/comparison.csv` trong phiên sau. So sánh cùng kịch bản, số token, trạng thái cache và phần cứng.

## Cách đọc số đo

- `resources.jsonl` và `reports/resources.csv` lấy mẫu mỗi giây. CPU tiến trình được chuẩn hóa theo số bộ xử lý logic. RAM tiến trình dùng RSS. GPU và VRAM phản ánh toàn bộ card NVIDIA số 0. Ô trống là thiếu dữ liệu. Mã lỗi NVML nằm trong `nvml_errors`. Tải đĩa tính trên toàn máy.
- `performance.jsonl` và `reports/metrics.csv` chứa phép đo theo thành phần. `elapsed_ms` là thời gian thực trôi qua, có thể chứa thời gian chờ và các bước con. Không cộng tổng các phép đo lồng nhau. `queue_ms` đo chờ khóa hoặc chờ executor tại các điểm có thể tách được. `begin_immediate` gồm cả lúc SQLite chờ khóa ghi.
- `inference_ms` đo lời gọi giải mã Zipformer hoặc ONNX của Kokoro và Silero. Qwen dùng tổng `prompt_ms` và `predicted_ms` từ llama-server. `ttft_ms` đo từ khi lấy được khóa đến nội dung đầu tiên. Đây là thời gian theo đồng hồ, không phải thời gian riêng của các kernel GPU.
- Với mỗi 50 khung mic, trình duyệt gửi một mốc thời gian sau khung âm thanh. `browser_marker` ước lượng độ trễ hàng đợi gửi và nhận qua WebSocket trên cùng máy. Số khung bị bỏ trong trình duyệt được ghi riêng với khung bị bỏ ở backend. Chỉ số này không bao gồm thời gian thu ở phần cứng.
- Hai luồng Silero phục vụ tách đoạn ASR và phát hiện lượt nói. Mỗi bản ghi VAD gộp một đợt khoảng một giây, có số cửa sổ, thời gian trung bình và cao nhất. RTF của ASR và TTS bằng tổng thời gian xử lý chia độ dài âm thanh, loại thời gian chờ hàng đợi.
- `end_to_pcm_ms` tính từ sự kiện kết thúc nói ở backend đến lần gửi PCM đầu tiên cho phản hồi chính. `end_to_audio_ms` dùng mốc phát mà trình duyệt báo về. Xem `timing_source` để phân biệt timestamp đầu ra với ước lượng độ trễ. WAV đầu ra là dữ liệu backend phát đi, có thể khác phần thực sự nghe được khi có ngắt lời.
- `errors.jsonl` và `reports/errors.csv` ghi lỗi, cảnh báo, dấu thủ công, lần thử lại thành công và sự kiện nghiệp vụ. Cảnh báo dùng ngưỡng 150 ms trễ vòng lặp, 500 ms chờ hàng đợi hoặc trên 1% mẫu mic chạm biên. Mẫu tài nguyên ghép gần nhất trong 1,5 giây. Số sự kiện khác với số lượt thất bại.
- `session_summary.json` chứa thống kê các phép đo thành công, số mẫu và phân vị theo hạng gần nhất. P95 và P99 ít có ý nghĩa khi số mẫu nhỏ. `system_info.json` ghi cấu hình, phiên bản và SHA-256 mã nguồn. `reports/turns.csv` dùng để đối chiếu từng lượt.
- Khi đổi phiên bản LiveKit, kiểm tra lại bộ đo VAD vì nó dùng giao diện ONNX nội bộ của plugin Silero. Nếu giao diện không còn sẵn, hệ thống ghi `probe_unavailable`.

## Kiểm thử

```powershell
.\runtime\python\python.exe -E -s -B -X utf8 -m unittest discover -s tests -v
```

Phiên minh họa nằm riêng trong `diagnostics-demo/logs`. Để tạo lại báo cáo mẫu, dùng `report --latest --data-dir diagnostics-demo`. Không sử dụng số liệu thử đơn lẻ này để kết luận độ chính xác của mô hình.
