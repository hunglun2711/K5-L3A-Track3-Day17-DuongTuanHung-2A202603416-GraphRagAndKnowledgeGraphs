#!/usr/bin/env python3
"""Kiểm tra môi trường trước buổi học: Python, thư viện, corpus và cấu hình provider.

    python check_setup.py

In OK cho từng mục; mục nào THIẾU thì làm theo gợi ý kèm theo. Không in giá trị key.
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PROVIDER_NEEDS = {
    "anthropic": (["ANTHROPIC_API_KEY"], []),
    "openai": (["OPENAI_API_KEY"], ["openai"]),
    "gemini": (["GEMINI_API_KEY"], []),
    "bedrock": ([], ["boto3"]),
    "claude-cli": ([], []),
    "codex-cli": ([], []),
    "stub": ([], []),
}


def kiem(ten: str, ok: bool, goi_y: str = "") -> bool:
    """In một dòng kết quả kiểm tra và trả lại ``ok``."""
    print(f"  [{'OK' if ok else 'THIẾU'}] {ten}" + ("" if ok else f"  → {goi_y}"))
    return ok


def co_thu_vien(mod: str) -> bool:
    """True nếu nhập được thư viện ``mod``."""
    try:
        importlib.import_module(mod)
    except ImportError:
        return False
    return True


def main() -> None:
    """Chạy các kiểm tra và thoát với mã 1 nếu có mục thiếu."""
    print("Kiểm tra môi trường Day 17 · Track 3 — Agent Knowledge Base")
    tot = kiem(f"Python {sys.version_info.major}.{sys.version_info.minor} (cần 3.11+)",
               sys.version_info >= (3, 11), "cài Python 3.11 trở lên (3.10 hết hỗ trợ từ 10/2026)")
    for mod in ("networkx", "numpy", "pytest"):
        tot &= kiem(f"thư viện {mod}", co_thu_vien(mod), "pip install -r requirements.txt")

    raw = sorted((ROOT / "data" / "raw").glob("*.md"))
    tot &= kiem(f"corpus data/raw: {len(raw)} trang (cần 110)", len(raw) == 110,
                "git pull upstream main, hoặc crawl lại: python -m kb.crawl")
    qfile = ROOT / "data" / "questions.json"
    try:
        n_q = len(json.loads(qfile.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        n_q = 0
    tot &= kiem(f"data/questions.json: {n_q} câu (cần 25)", n_q == 25, "khôi phục tệp gốc: git checkout -- data/questions.json")

    env = ROOT / ".env"
    tot &= kiem(".env tồn tại", env.exists(), "cp .env.example .env rồi điền MỘT provider")
    from kb import config  # đọc .env
    prov = config.LLM_PROVIDER
    if prov not in PROVIDER_NEEDS:
        tot &= kiem(f"LLM_PROVIDER={prov}", False, f"chọn một trong {sorted(PROVIDER_NEEDS)}")
    else:
        keys, mods = PROVIDER_NEEDS[prov]
        kiem(f"LLM_PROVIDER={prov} · strong={config.MODEL_STRONG} · fast={config.MODEL_FAST}", True)
        for k in keys:
            tot &= kiem(f"biến {k} đã đặt (không in giá trị)", bool(os.getenv(k)), f"điền {k} trong .env")
        for m in mods:
            tot &= kiem(f"thư viện {m} cho provider {prov}", co_thu_vien(m), f"pip install {m}")
        if prov == "bedrock":
            tot &= kiem("có credentials AWS", bool(os.getenv("AWS_BEARER_TOKEN_BEDROCK") or os.getenv("AWS_ACCESS_KEY_ID")
                                                   or os.getenv("AWS_PROFILE")),
                        "đặt AWS_BEARER_TOKEN_BEDROCK hoặc cấu hình AWS CLI")
        if prov in ("claude-cli", "codex-cli"):
            exe = prov.split("-")[0]
            tot &= kiem(f"lệnh `{exe}` có trên PATH", shutil.which(exe) is not None, f"cài {exe} CLI")
        if prov == "stub":
            print("  [!] stub chỉ dùng cho pytest; benchmark thật cần provider có model.")

    gi = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    tot &= kiem(".gitignore chặn .env và out/cache", ".env" in gi and "out/*" in gi, "khôi phục .gitignore gốc")

    print("\nSẵn sàng. Chạy tiếp: pytest -q" if tot else "\nCòn mục THIẾU, sửa theo gợi ý rồi chạy lại.")
    sys.exit(0 if tot else 1)


if __name__ == "__main__":
    main()
