PHONG-V1 - USTM-1 (155,472 tham so)
===================================

CHAY TREN PC (Python 3.11)
  pip install -r requirements.txt
  python chat.py                    # chat tieng Viet <-> Anh (Argos, offline)
  python chat.py --no-translate     # chat thang bang tieng Anh
  python chat.py --prompt "Hi"      # hoi 1 luot

CAU TRUC
  chat.py              Chat tren PC, dich Viet/Anh offline, tu xung "em" - goi "anh".
  config.json          Cau hinh kien truc model.
  requirements.txt     Thu vien can cai.
  run.bat              Chay chat.py tren Windows.
  LICENSE              Giay phep Apache-2.0.
  src/                 Kien truc model (model.py), QAT MXFP4 (quant.py), optimizer (optim.py).
  scripts/             Chuan bi du lieu, tokenizer, train pretrain / SFT / SimPO.
  tokenizer/           Tokenizer BPE ASCII 768 token.
  pytorch_reference/   Trong so da huan luyen (model.safetensors, best.pt) va log.
  esp32c3/             Ban chay tren ESP32-C3 Super Mini (xem esp32c3/HUONG_DAN.txt).
