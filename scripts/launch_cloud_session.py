"""bilge-cloud oturumunda token'i sizdirmadan Drive-backed pipeline baslaticisi."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def read_hf_token(token_path: Path) -> str:
    if not token_path.exists():
        raise SystemExit(f"HF token bulunamadi: {token_path}")
    tok = token_path.read_text(encoding="utf-8").strip()
    if not tok.startswith("hf_") or len(tok) < 12:
        raise SystemExit("HF token gecersiz gorunuyor.")
    return tok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="bilge-cloud")
    p.add_argument("--script", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cloud-dir", default="/content/drive/MyDrive/bilge-med-lab/cloud_v2")
    p.add_argument("--auto-unassign", default="1")
    args = p.parse_args()

    token = read_hf_token(Path.home() / ".cache/huggingface/token")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "colab",
        "exec",
        "-s",
        args.session,
        "--timeout",
        "0",
        "--env",
        f"HF_TOKEN={token}",
        "--env",
        f"AUTO_UNASSIGN={args.auto_unassign}",
        "--env",
        f"CLOUD_OUT_DIR={args.cloud_dir}",
        "-f",
        str(args.script),
    ]
    print(f"[cloud-launcher] Baslatiliyor: session={args.session} cloud_dir={args.cloud_dir} auto_unassign={args.auto_unassign}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        safe = raw.replace(token, "[REDACTED_HF_TOKEN]")
        sys.stdout.write(safe)
        sys.stdout.flush()
        lines.append(safe)
    rc = proc.wait()
    args.out.write_text("".join(lines), encoding="utf-8")
    print(f"\n[cloud-launcher] Bitti: exit_code={rc} log={args.out}", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
