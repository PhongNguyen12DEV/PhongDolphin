#!/usr/bin/env python3
"""
Interactive terminal chat with USTM-1.

Translation:
  - English input -> Vietnamese
  - Vietnamese input -> unchanged
  - English output -> Vietnamese (đại từ tự xưng tôi/tớ/anh -> em)

Offline translation using Argos Translate.
Offline language detection using langid.

Usage:
  python chat.py
  python chat.py --greedy
  python chat.py --prompt "Hello!"
  python chat.py --no-translate

Dependencies:
  pip install argostranslate langid
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import langid
import argostranslate.package
import argostranslate.translate

from tokenizers import Tokenizer

from src.model import CalcSeekConfig, CalcSeekModel
from src.quant import set_qat_enabled

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Translation (Argos Translate - OFFLINE)
# ---------------------------------------------------------------------------

def ensure_en_vi_model() -> None:
    """Kiểm tra model en->vi. Nếu chưa có thì tải và cài (chỉ cần internet lần đầu)."""
    installed = argostranslate.translate.get_installed_languages()
    en = next((x for x in installed if x.code == "en"), None)
    vi = next((x for x in installed if x.code == "vi"), None)
    if en is not None and vi is not None and en.get_translation(vi) is not None:
        print("[Argos] English -> Vietnamese READY")
        return

    print("[Argos] Chưa có model en->vi, đang tải (cần internet lần đầu)...")
    argostranslate.package.update_package_index()
    available = argostranslate.package.get_available_packages()
    pkg = next(p for p in available if p.from_code == "en" and p.to_code == "vi")
    argostranslate.package.install_from_path(pkg.download())
    print("[Argos] Đã cài xong. English -> Vietnamese READY")


def translate_en_vi(text: str) -> str:
    """Translate English to Vietnamese."""
    text = text.strip()

    if not text:
        return text

    try:
        return argostranslate.translate.translate(text, "en", "vi")
    except Exception as e:
        print(f"[Translation Error] {e}")
        return text


# Đại từ trong reply tiếng Việt: model tự xưng "em", gọi người dùng là "anh"
_PRONOUN_MAP = {
    "tôi": "em",   # I  -> em
    "tớ": "em",
    "bạn": "anh",  # you -> anh
    "cậu": "anh",
    "mày": "anh",
}
_PRONOUN_RE = re.compile(
    r"\b(" + "|".join(map(re.escape, _PRONOUN_MAP)) + r")\b",
    re.IGNORECASE,
)


def fix_pronouns(text: str) -> str:
    """Reply: tự xưng 'em', gọi người dùng 'anh'. Giữ nguyên chữ hoa/thường đầu từ."""
    def repl(m: re.Match) -> str:
        word = m.group(0)
        new = _PRONOUN_MAP[word.lower()]
        return new.capitalize() if word[0].isupper() else new
    return _PRONOUN_RE.sub(repl, text)


def normalize_input(text: str) -> str:
    """
    Automatically detect language.

    Vietnamese -> unchanged
    English -> Vietnamese
    Other languages -> unchanged
    """

    text = text.strip()

    if not text:
        return text

    lang, confidence = langid.classify(text)

    if lang == "vi":
        return text

    if lang == "en":
        return translate_en_vi(text)

    print(f"[Warning] Unsupported language: {lang}")
    return text


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_ustm1(device: torch.device) -> tuple[CalcSeekModel, Tokenizer]:

    tok = Tokenizer.from_file(
        str(ROOT / "tokenizer" / "tokenizer.json")
    )

    cfg_raw = json.loads(
        (ROOT / "config.json").read_text(encoding="utf-8")
    )

    valid_fields = set(
        CalcSeekConfig.__dataclass_fields__.keys()
    )

    cfg = CalcSeekConfig(
        **{
            k: v
            for k, v in cfg_raw.items()
            if k in valid_fields
        }
    )

    model = CalcSeekModel(cfg).to(device)

    st_path = ROOT / "pytorch_reference" / "model.safetensors"
    pt_path = ROOT / "pytorch_reference" / "best.pt"

    if st_path.exists():

        from safetensors.torch import load_file

        state = load_file(
            str(st_path),
            device=str(device)
        )

    elif pt_path.exists():

        ck = torch.load(
            pt_path,
            map_location=device,
            weights_only=False
        )

        state = ck["model"]

    else:
        raise FileNotFoundError(
            "Missing model weights in pytorch_reference/"
        )

    model.load_state_dict(state)
    model.eval()

    set_qat_enabled(model, True)

    return model, tok


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_reply(
    model: CalcSeekModel,
    tok: Tokenizer,
    history_ids: list[int],
    max_new: int = 48,
    temp: float = 0.65,
    top_p: float = 0.90,
    greedy: bool = False,
    device: torch.device = torch.device("cpu"),
) -> tuple[str, list[int]]:

    u_id = tok.token_to_id("<|u|>")
    e_id = tok.token_to_id("<|e|>")
    pad_id = tok.token_to_id("<|pad|>")

    cur = list(history_ids[-200:])
    gen_ids: list[int] = []

    for _ in range(max_new):

        pad_len = ((len(cur) + 31) // 32) * 32

        if pad_len > 256:
            break

        inp = cur + [pad_id] * (pad_len - len(cur))

        x = torch.tensor(
            [inp],
            dtype=torch.long,
            device=device
        )

        logits, _ = model(x)

        next_logits = logits[0, len(cur) - 1].float()

        if greedy or temp <= 0.0:

            nxt = int(next_logits.argmax().item())

        else:

            probs = torch.softmax(
                next_logits / temp,
                dim=-1
            )

            sorted_p, sorted_idx = torch.sort(
                probs,
                descending=True
            )

            cum = torch.cumsum(sorted_p, dim=-1)

            mask = cum - sorted_p > top_p

            sorted_p[mask] = 0.0
            sorted_p /= sorted_p.sum()

            nxt = int(
                sorted_idx[
                    torch.multinomial(sorted_p, 1)
                ].item()
            )

        if nxt in (e_id, u_id, pad_id):
            break

        cur.append(nxt)
        gen_ids.append(nxt)

    return tok.decode(gen_ids).strip(), cur


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    ap = argparse.ArgumentParser(
        description="Chat with USTM-1 using Argos Translate"
    )

    ap.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Single-turn prompt and exit"
    )

    ap.add_argument(
        "--greedy",
        action="store_true",
        help="Deterministic greedy decoding"
    )

    ap.add_argument(
        "--temp",
        type=float,
        default=0.65
    )

    ap.add_argument(
        "--top-p",
        type=float,
        default=0.90
    )

    ap.add_argument(
        "--max-new",
        type=int,
        default=48
    )

    ap.add_argument(
        "--no-translate",
        action="store_true",
        help="Disable translation"
    )

    args = ap.parse_args()

    use_tr = not args.no_translate

    # -------------------------------------------------------
    # Translation functions
    # -------------------------------------------------------

    def to_vi(text: str) -> str:

        if not use_tr:
            return text

        return normalize_input(text)

    def output_vi(text: str) -> str:

        if not use_tr:
            return text

        return fix_pronouns(translate_en_vi(text))

    # -------------------------------------------------------
    # Load model
    # -------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[Device] {device}")

    if use_tr:
        ensure_en_vi_model()

    model, tok = load_ustm1(device)

    # -------------------------------------------------------
    # Single prompt
    # -------------------------------------------------------

    if args.prompt:

        vi_in = to_vi(args.prompt)

        ids = tok.encode(
            f"<|u|>{vi_in}<|a|>"
        ).ids

        reply, _ = generate_reply(
            model,
            tok,
            ids,
            args.max_new,
            args.temp,
            args.top_p,
            args.greedy,
            device
        )

        print(f"Phuong: {output_vi(reply)}")

        return

    # -------------------------------------------------------
    # Interactive chat
    # -------------------------------------------------------

    print(
        "\nPhong-v1 (155,472 params)"
        "\n Phong Đẹp trai vcl"
        "\nCommands: /reset, /quit\n"
    )

    history: list[int] = []

    while True:

        try:

            user_msg = input("Bạn: ").strip()

        except (EOFError, KeyboardInterrupt):

            print()
            break

        if not user_msg:
            continue

        if user_msg.lower() in ("/quit", "/exit"):
            break

        if user_msg.lower() == "/reset":

            history = []

            print("[đã xoá hội thoại]\n")

            continue

        # ---------------------------------------------------
        # Input: English -> Vietnamese
        #        Vietnamese -> Vietnamese
        # ---------------------------------------------------

        vi_msg = to_vi(user_msg)

        # Feed Vietnamese input into USTM-1

        history.extend(
            tok.encode(
                f"<|u|>{vi_msg}<|a|>"
            ).ids
        )

        # ---------------------------------------------------
        # Generate response
        # ---------------------------------------------------

        reply, history = generate_reply(
            model,
            tok,
            history,
            args.max_new,
            args.temp,
            args.top_p,
            args.greedy,
            device
        )

        # ---------------------------------------------------
        # Output: English -> Vietnamese (tự xưng: em)
        # ---------------------------------------------------

        final_reply = output_vi(reply)

        print(f"Phuong: {final_reply}\n")


if __name__ == "__main__":
    main()