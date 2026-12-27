"""Token'ı sızdırmadan Colab CLI (`colab run`) çalıştıran güvenli başlatıcı."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def read_hf_token(token_path: Path) -> str:
    if not token_path.exists():
        raise SystemExit(f"HF token dosyası bulunamadı: {token_path}")
    token = token_path.read_text(encoding="utf-8").strip()
    if not token.startswith("hf_") or len(token) < 12:
        raise SystemExit("HF token geçersiz görünüyor ('hf_' ile başlamalı).")
    return token


def main() -> None:
    parser = argparse.ArgumentParser(description="Güvenli Colab CLI launcher")
    parser.add_argument("--gpu", default="L4", help="T4, L4, G4, A100, H100")
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--token-file", type=Path, default=Path.home() / ".cache/huggingface/token")
    parser.add_argument("--session", default=None, help="Opsiyonel Colab oturum adı")
    parser.add_argument("--keep", action="store_true", help="Betik bitince Colab VM oturumunu açık tut")
    args = parser.parse_args()

    token = read_hf_token(args.token_file)
    if not args.script.exists():
        raise SystemExit(f"Script bulunamadı: {args.script}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "colab",
        "run",
        "--gpu",
        args.gpu,
        "--timeout",
        str(args.timeout),
    ]
    if args.session:
        cmd.extend(["--session", args.session])
    if args.keep:
        cmd.append("--keep")
    cmd.extend([
        "--env",
        f"HF_TOKEN={token}",
        str(args.script),
    ])
    print(f"[launcher] Başlatılıyor: gpu={args.gpu} script={args.script.name} timeout={args.timeout}s session={args.session or 'auto'} keep={args.keep}", flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        safe = raw.replace(token, "[REDACTED_HF_TOKEN]")
        sys.stdout.write(safe)
        sys.stdout.flush()
        lines.append(safe)
    rc = proc.wait()
    args.out.write_text("".join(lines), encoding="utf-8")
    print(f"\n[launcher] Bitti: exit_code={rc} çıktı={args.out}", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
