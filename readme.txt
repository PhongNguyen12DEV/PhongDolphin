PHONG-V1 - Phong (155.472 tham số)
==================================

CHẠY TRÊN PC (Python 3.11)
  pip install -r requirements.txt
  python chat.py                    # chat tiếng Việt <-> Anh (Argos, offline)
  python chat.py --no-translate     # chat thẳng bằng tiếng Anh
  python chat.py --prompt "Hi"      # hỏi 1 lượt

CẤU TRÚC
  chat.py              Chat trên PC, dịch Việt/Anh offline, tự xưng "em" - gọi "anh".
  config.json          Cấu hình kiến trúc model.
  requirements.txt     Thư viện cần cài.
  run.bat              Chạy chat.py trên Windows.
  LICENSE              Giấy phép MIT.
  src/                 Kiến trúc model (model.py), QAT MXFP4 (quant.py), optimizer (optim.py).
  scripts/             Chuẩn bị dữ liệu, tokenizer, train pretrain / SFT / SimPO.
  tokenizer/           Tokenizer BPE ASCII 768 token.
  pytorch_reference/   Trọng số đã huấn luyện (model.safetensors, best.pt) và log.
  esp32c3/             Bản chạy trên ESP32-C3 Super Mini (xem esp32c3/HUONG_DAN.txt).
