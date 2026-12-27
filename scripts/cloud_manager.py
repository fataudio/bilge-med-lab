"""BILGE Med Lab — Detached Colab GPU Manager (stdlib-only).

Runs run_cloud_bilge_pipeline.py detached on a Colab VM (survives local websocket
drops), polls STATUS.json + nvidia-smi + incremental logs/artifacts via short
colab exec probes (keepalive heartbeat), handles transient network glitches with
backoff, syncs final artifacts, touches .synced_ok, and cleanly stops the VM.

Subcommands:
  start   Provision VM (or reuse with --skip-new), upload code + resume state,
          launch detached background job, then watch until complete.
  watch   Poll an already-running detached job, sync incrementally, stop on done.
  status  One-shot remote probe + colab usage summary.
  sync    Download all result/log/adapter artifacts from remote_out to local_out.
  stop    Stop the Colab session and verify 0 active assignments.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRIPT = PROJECT_ROOT / "scripts" / "run_cloud_bilge_pipeline.py"
DEFAULT_LOCAL_OUT = PROJECT_ROOT / "results" / "cloud_v3"
DEFAULT_REMOTE_OUT = "/content/cloud_v3"
REMOTE_SCRIPT = "/content/run_cloud_bilge_pipeline.py"
PROBE_PREFIX = "__PROBE__"
SYNC_EXTS = (".json", ".jsonl", ".log", ".tar.gz")


def _redact(text: str, secrets: List[str]) -> str:
    out = text
    for s in secrets:
        if s:
            out = out.replace(s, "[REDACTED_HF_TOKEN]")
    return out


def _read_hf_token(token_path: Optional[Path] = None) -> str:
    p = token_path or (Path.home() / ".cache/huggingface/token")
    if not p.exists():
        raise SystemExit(f"[manager] HF token bulunamadi: {p}")
    tok = p.read_text(encoding="utf-8").strip()
    if not tok.startswith("hf_") or len(tok) < 12:
        raise SystemExit("[manager] HF token gecersiz gorunuyor ('hf_' ile baslamali).")
    return tok


def _run_cmd(
    cmd: List[str],
    timeout: int = 120,
    stdin_text: Optional[str] = None,
    secrets: Optional[List[str]] = None,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        if secrets:
            out = _redact(out, secrets)
            err = _redact(err, secrets)
        return subprocess.CompletedProcess(cmd, 124, out, err + f"\n[manager] timeout after {timeout}s")
    if secrets:
        proc.stdout = _redact(proc.stdout or "", secrets)
        proc.stderr = _redact(proc.stderr or "", secrets)
    return proc


def _check_colab_bin() -> None:
    if shutil.which("colab") is None:
        raise SystemExit("[manager] 'colab' CLI PATH'te bulunamadi.")


def _remote_probe(
    session: str,
    remote_out: str,
    log_offset: int,
    timeout: int = 45,
) -> Tuple[Optional[Dict[str, Any]], str]:
    probe_code = f"""
import json, os
from pathlib import Path

root = Path({remote_out!r})
pid = None
pid_alive = False
pid_file = root / "runner.pid"
if pid_file.exists():
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        pid_alive = True
    except Exception:
        pid_alive = False

status_obj = None
st_file = root / "STATUS.json"
if st_file.exists():
    try:
        status_obj = json.loads(st_file.read_text(encoding="utf-8"))
    except Exception:
        status_obj = None

gpu_line = ""
try:
    import subprocess
    gpu_line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=10,
    ).strip().splitlines()[0]
except Exception:
    gpu_line = "n/a"

files = {{}}
if root.exists():
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        if name.endswith(".tmp"):
            continue
        if name.endswith({SYNC_EXTS!r}):
            rel = str(p.relative_to(root))
            try:
                files[rel] = p.stat().st_size
            except OSError:
                pass

log_delta = ""
new_offset = {int(log_offset)}
log_file = root / "cloud_run.log"
if log_file.exists():
    try:
        sz = log_file.stat().st_size
        if new_offset > sz:
            new_offset = 0
        with log_file.open("rb") as f:
            f.seek(new_offset)
            chunk = f.read(65536)
        new_offset += len(chunk)
        log_delta = chunk.decode("utf-8", errors="replace")
    except Exception:
        pass

payload = {{
    "pid": pid,
    "pid_alive": pid_alive,
    "status": status_obj,
    "gpu_line": gpu_line,
    "files": files,
    "complete": (root / "CLOUD_RUN_COMPLETE.json").exists(),
    "log_offset": new_offset,
    "log_delta": log_delta,
}}
print({PROBE_PREFIX!r} + json.dumps(payload, ensure_ascii=False))
"""
    res = _run_cmd(["colab", "exec", "-s", session, "--timeout", str(timeout)], timeout=timeout + 20, stdin_text=probe_code)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        return None, err or f"exit={res.returncode}"
    for line in reversed((res.stdout or "").splitlines()):
        if line.startswith(PROBE_PREFIX):
            try:
                return json.loads(line[len(PROBE_PREFIX) :]), ""
            except json.JSONDecodeError as exc:
                return None, f"probe JSON parse error: {exc}"
    return None, (res.stdout or res.stderr or "missing probe marker").strip()[:400]


def _download_file(session: str, remote_path: str, local_path: Path, timeout: int = 120) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()
    res = _run_cmd(["colab", "download", "-s", session, remote_path, str(tmp_path)], timeout=timeout)
    if res.returncode == 0 and tmp_path.exists():
        os.replace(tmp_path, local_path)
        return True
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
    print(f"[manager] WARN download basarisiz: {remote_path} -> {(res.stderr or res.stdout).strip()[:200]}", flush=True)
    return False


def _sync_files(
    session: str,
    remote_out: str,
    local_out: Path,
    files: Dict[str, int],
    seen_sizes: Dict[str, int],
    include_binary: bool = False,
) -> int:
    count = 0
    for rel, sz in sorted(files.items()):
        if rel == "cloud_run.log" and not include_binary:
            continue
        if not include_binary and not rel.endswith((".json", ".jsonl")):
            continue
        if seen_sizes.get(rel) == sz:
            continue
        remote_path = f"{remote_out.rstrip('/')}/{rel}"
        local_path = local_out / rel
        dl_timeout = 300 if rel.endswith(".tar.gz") else 120
        if _download_file(session, remote_path, local_path, timeout=dl_timeout):
            seen_sizes[rel] = sz
            count += 1
            print(f"[sync] {rel} ({sz:,} B) -> {local_path}", flush=True)
    return count


def _session_exists(session: str) -> Optional[bool]:
    res = _run_cmd(["colab", "sessions"], timeout=30)
    if res.returncode != 0:
        return None
    out = res.stdout or ""
    if "No active sessions found" in out:
        return False
    return f"[{session}]" in out


def _print_sessions_and_usage() -> None:
    for label, cmd in (("colab sessions", ["colab", "sessions"]), ("colab usage", ["colab", "usage"])):
        res = _run_cmd(cmd, timeout=30)
        print(f"--- {label} ---", flush=True)
        txt = (res.stdout or res.stderr or "").strip()
        print(txt, flush=True)


def _touch_synced_ok(session: str, remote_out: str) -> None:
    code = f"from pathlib import Path; Path({remote_out!r}).mkdir(parents=True, exist_ok=True); (Path({remote_out!r}) / '.synced_ok').write_text('ok\\n')"
    _run_cmd(["colab", "exec", "-s", session, "--timeout", "20"], timeout=35, stdin_text=code)


def _stop_and_verify(session: str) -> int:
    print(f"[manager] Session durduruluyor: {session}", flush=True)
    res = _run_cmd(["colab", "stop", "-s", session], timeout=60)
    if res.stdout:
        print(res.stdout.strip(), flush=True)
    if res.stderr:
        print(res.stderr.strip(), flush=True)
    _print_sessions_and_usage()
    return 0 if res.returncode == 0 else res.returncode


def _start_caffeinate() -> Optional[subprocess.Popen[Any]]:
    if sys.platform != "darwin" or shutil.which("caffeinate") is None:
        return None
    try:
        return subprocess.Popen(
            ["caffeinate", "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


def _upload_resume_artifacts(session: str, local_out: Path, remote_out: str) -> List[str]:
    uploaded: List[str] = []
    if not local_out.is_dir():
        return uploaded
    candidates: List[Path] = []
    for p in sorted(local_out.glob("stage*.json")):
        if p.is_file():
            candidates.append(p)
    cache_dir = local_out / "cache"
    if cache_dir.is_dir():
        for p in sorted(cache_dir.glob("*.jsonl")):
            if p.is_file():
                candidates.append(p)
    for local_p in candidates:
        rel = local_p.relative_to(local_out).as_posix()
        remote_p = f"{remote_out.rstrip('/')}/{rel}"
        res = _run_cmd(["colab", "upload", "-s", session, str(local_p), remote_p], timeout=120)
        if res.returncode == 0:
            uploaded.append(rel)
            print(f"[resume-upload] {rel} -> {remote_p}", flush=True)
        else:
            print(f"[manager] WARN resume upload basarisiz ({rel}): {(res.stderr or res.stdout).strip()[:200]}", flush=True)
    return uploaded


def _watch_loop(
    session: str,
    remote_out: str,
    local_out: Path,
    interval: int,
    caffeinate: bool,
    stop_on_done: bool,
) -> int:
    local_out.mkdir(parents=True, exist_ok=True)
    local_log = local_out / "cloud_run.log"
    seen_sizes: Dict[str, int] = {}
    log_offset = local_log.stat().st_size if local_log.exists() else 0
    consecutive_fails = 0
    caff_proc = _start_caffeinate() if caffeinate else None
    if caff_proc is not None:
        print(f"[manager] caffeinate aktif (pid={caff_proc.pid})", flush=True)

    try:
        while True:
            probe, err = _remote_probe(session, remote_out, log_offset, timeout=45)
            if probe is None:
                consecutive_fails += 1
                print(f"[manager] Probe hatasi ({consecutive_fails}/10): {err}", flush=True)
                if consecutive_fails >= 3:
                    exists = _session_exists(session)
                    if exists is False:
                        print(f"[manager] Session '{session}' sunucuda bulunamadi — VM kapanmis.", flush=True)
                        _print_sessions_and_usage()
                        return 2
                if consecutive_fails >= 10:
                    print("[manager] 10 ardisik probe hatasi — izleme sonlandirildi.", flush=True)
                    return 2
                time.sleep(15)
                continue

            consecutive_fails = 0
            log_delta = probe.get("log_delta") or ""
            if log_delta:
                with local_log.open("a", encoding="utf-8") as f:
                    f.write(log_delta)
                for ln in log_delta.splitlines():
                    print(ln, flush=True)
            log_offset = int(probe.get("log_offset", log_offset))

            st = probe.get("status") or {}
            state_lbl = st.get("state", "?")
            stage_lbl = st.get("stage", "?")
            detail_lbl = st.get("detail", "")
            gpu_line = probe.get("gpu_line", "n/a")
            pid = probe.get("pid")
            pid_alive = bool(probe.get("pid_alive"))
            complete = bool(probe.get("complete"))
            files = probe.get("files") or {}

            print(
                f"[{time.strftime('%H:%M:%S')}] pid={pid} alive={pid_alive} state={state_lbl} stage={stage_lbl} | {detail_lbl} | GPU: {gpu_line}",
                flush=True,
            )

            _sync_files(session, remote_out, local_out, files, seen_sizes, include_binary=False)

            if complete or not pid_alive:
                reason = "CLOUD_RUN_COMPLETE.json goruldu" if complete else "runner PID kapandi"
                print(f"[manager] Is tamamlandi ({reason}) -> final sync basliyor...", flush=True)
                # Final sync including .tar.gz adapters and full logs
                _sync_files(session, remote_out, local_out, files, seen_sizes, include_binary=True)
                _touch_synced_ok(session, remote_out)
                print(f"[manager] .synced_ok gonderildi. Yerel klasor: {local_out}", flush=True)
                if stop_on_done:
                    _stop_and_verify(session)
                else:
                    _print_sessions_and_usage()
                comp_file = local_out / "CLOUD_RUN_COMPLETE.json"
                if comp_file.exists():
                    try:
                        comp = json.loads(comp_file.read_text(encoding="utf-8"))
                        print(f"[manager] Ozet: status={comp.get('status')} stages={comp.get('stages_done')} elapsed={comp.get('total_elapsed_sec')}s", flush=True)
                        return 0 if comp.get("status") == "ok" else 1
                    except Exception:
                        pass
                return 0 if complete else 1

            time.sleep(max(10, interval))
    except KeyboardInterrupt:
        print("\n[manager] Izleme kullanici tarafindan kesildi (VM bulutta calismaya devam ediyor).", flush=True)
        print(f"[manager] Tekrar baglanmak icin: python3 {Path(__file__).name} watch --session {session}", flush=True)
        return 130
    finally:
        if caff_proc is not None:
            caff_proc.terminate()
            try:
                caff_proc.wait(timeout=3)
            except Exception:
                caff_proc.kill()


def cmd_start(args: argparse.Namespace) -> int:
    _check_colab_bin()
    script_path = Path(args.script).resolve()
    if not script_path.is_file():
        raise SystemExit(f"[manager] Pipeline betigi bulunamadi: {script_path}")
    local_out = Path(args.local_out).resolve()
    remote_out = args.remote_out.rstrip("/")
    hf_token = _read_hf_token()
    secrets = [hf_token]

    if not args.skip_new:
        print(f"[manager] Yeni Colab oturumu aciliyor: session={args.session} gpu={args.gpu}", flush=True)
        res = _run_cmd(["colab", "new", "-s", args.session, "--gpu", args.gpu], timeout=180, secrets=secrets)
        if res.returncode != 0:
            print((res.stdout or "") + "\n" + (res.stderr or ""), flush=True)
            raise SystemExit(f"[manager] colab new basarisiz (exit={res.returncode})")
        print((res.stdout or "").strip(), flush=True)

    # Create remote directories
    mkdir_code = f"from pathlib import Path; Path({remote_out + '/cache'!r}).mkdir(parents=True, exist_ok=True)"
    res = _run_cmd(["colab", "exec", "-s", args.session, "--timeout", "30"], timeout=50, stdin_text=mkdir_code, secrets=secrets)
    if res.returncode != 0:
        raise SystemExit(f"[manager] Remote klasor olusturulamadi: {(res.stderr or res.stdout).strip()}")

    # Upload pipeline script
    print(f"[manager] Yukleniyor: {script_path} -> {REMOTE_SCRIPT}", flush=True)
    res = _run_cmd(["colab", "upload", "-s", args.session, str(script_path), REMOTE_SCRIPT], timeout=120, secrets=secrets)
    if res.returncode != 0:
        raise SystemExit(f"[manager] Script upload basarisiz: {(res.stderr or res.stdout).strip()}")

    # Upload local resume state if present
    uploaded_resume = _upload_resume_artifacts(args.session, local_out, remote_out)
    if uploaded_resume:
        print(f"[manager] {len(uploaded_resume)} adet resume dosyasi yuklendi.", flush=True)

    # Prepare detached launch via uploaded 0600 JSON env file (avoids --env hanging & keeps HF_TOKEN out of argv)
    env_data = {
        "HF_TOKEN": hf_token,
        "CLOUD_OUT_DIR": remote_out,
        "STAGES": args.stages,
        "TRAIN_LIMIT": str(args.train_limit),
        "AUTO_UNASSIGN": "1",
        "UNASSIGN_GRACE_SEC": str(args.grace_sec),
    }
    if args.mirror_drive_dir:
        env_data["MIRROR_DRIVE_DIR"] = args.mirror_drive_dir

    remote_env_stage = "/content/.bilge_run_env.json"
    tmp_env_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(env_data, tf)
            tmp_env_path = Path(tf.name)
        os.chmod(tmp_env_path, 0o600)
        res = _run_cmd(["colab", "upload", "-s", args.session, str(tmp_env_path), remote_env_stage], timeout=60, secrets=secrets)
        if res.returncode != 0:
            raise SystemExit(f"[manager] Env JSON upload basarisiz: {(res.stderr or res.stdout).strip()}")
    finally:
        if tmp_env_path is not None:
            try:
                tmp_env_path.unlink()
            except OSError:
                pass

    launch_code = f"""
import os, shutil, subprocess, sys, time
from pathlib import Path

src_env = Path({remote_env_stage!r})
env_path = Path("/tmp/.bilge_run_env.json")
if not src_env.exists():
    raise RuntimeError(f"Env JSON bulunamadi: {{src_env}}")
shutil.move(str(src_env), str(env_path))
os.chmod(env_path, 0o600)

out_root = Path({remote_out!r})
out_root.mkdir(parents=True, exist_ok=True)
stdout_f = open(out_root / "stdout.log", "ab")
child_env = dict(os.environ)
child_env.pop("HF_TOKEN", None)
child_env.pop("HUGGING_FACE_HUB_TOKEN", None)
child_env["BILGE_ENV_FILE"] = str(env_path)
child_env["PYTHONUNBUFFERED"] = "1"

proc = subprocess.Popen(
    [sys.executable, "-u", {REMOTE_SCRIPT!r}, "--stages", {args.stages!r}],
    start_new_session=True,
    stdin=subprocess.DEVNULL,
    stdout=stdout_f,
    stderr=subprocess.STDOUT,
    env=child_env,
    close_fds=True,
)
stdout_f.close()
(out_root / "runner.pid").write_text(str(proc.pid) + "\\n", encoding="utf-8")
time.sleep(2)
alive = proc.poll() is None
if not alive:
    tail = ""
    sp = out_root / "stdout.log"
    if sp.exists():
        tail = sp.read_text(encoding="utf-8", errors="replace")[-2000:]
    raise RuntimeError(f"Detached runner erken cikti (rc={{proc.returncode}}): {{tail}}")
print(f"STARTED_PID={{proc.pid}}")
"""
    print(f"[manager] Arka plan isi baslatiliyor (stages={args.stages}, train_limit={args.train_limit})...", flush=True)
    res = _run_cmd(
        ["colab", "exec", "-s", args.session, "--timeout", "30"],
        timeout=60,
        stdin_text=launch_code,
        secrets=secrets,
    )
    if res.returncode != 0:
        print((res.stdout or "") + "\n" + (res.stderr or ""), flush=True)
        raise SystemExit(f"[manager] Detached launch basarisiz (exit={res.returncode})")
    print((res.stdout or "").strip(), flush=True)

    if args.no_watch:
        print(f"[manager] --no-watch secildi. Izlemek icin: python3 {Path(__file__).name} watch --session {args.session}", flush=True)
        return 0
    return _watch_loop(
        session=args.session,
        remote_out=remote_out,
        local_out=local_out,
        interval=args.interval,
        caffeinate=not args.no_caffeinate,
        stop_on_done=not args.no_stop_on_done,
    )


def cmd_watch(args: argparse.Namespace) -> int:
    _check_colab_bin()
    return _watch_loop(
        session=args.session,
        remote_out=args.remote_out.rstrip("/"),
        local_out=Path(args.local_out).resolve(),
        interval=args.interval,
        caffeinate=not args.no_caffeinate,
        stop_on_done=not args.no_stop_on_done,
    )


def cmd_status(args: argparse.Namespace) -> int:
    _check_colab_bin()
    probe, err = _remote_probe(args.session, args.remote_out.rstrip("/"), log_offset=0, timeout=45)
    if probe is None:
        print(f"[manager] Probe basarisiz: {err}", flush=True)
        _print_sessions_and_usage()
        return 1
    st = probe.get("status") or {}
    print(f"Session : {args.session}", flush=True)
    print(f"PID     : {probe.get('pid')} (alive={probe.get('pid_alive')})", flush=True)
    print(f"Complete: {probe.get('complete')}", flush=True)
    print(f"Status  : state={st.get('state')} stage={st.get('stage')} detail={st.get('detail')} updated={st.get('updated_at')}", flush=True)
    print(f"GPU     : {probe.get('gpu_line')}", flush=True)
    files = probe.get("files") or {}
    print(f"Files   : {len(files)}", flush=True)
    for rel, sz in sorted(files.items()):
        print(f"  - {rel} ({sz:,} B)", flush=True)
    lines = (probe.get("log_delta") or "").splitlines()
    if lines:
        print("--- Last 25 log lines ---", flush=True)
        for ln in lines[-25:]:
            print(ln, flush=True)
    _print_sessions_and_usage()
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    _check_colab_bin()
    remote_out = args.remote_out.rstrip("/")
    local_out = Path(args.local_out).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    probe, err = _remote_probe(args.session, remote_out, log_offset=0, timeout=45)
    if probe is None:
        print(f"[manager] Probe basarisiz: {err}", flush=True)
        return 1
    files = probe.get("files") or {}
    n = _sync_files(args.session, remote_out, local_out, files, seen_sizes={}, include_binary=True)
    print(f"[manager] Toplam indirilen dosya: {n} -> {local_out}", flush=True)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    _check_colab_bin()
    return _stop_and_verify(args.session)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BILGE Med Lab detached Colab GPU manager")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Oturum ac, yukle, arka planda baslat ve izle")
    p_start.add_argument("--session", default="bilge-v3")
    p_start.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "A100", "H100"])
    p_start.add_argument("--stages", default="all", help="all | 1,1b | 2,3 | 4")
    p_start.add_argument("--script", default=str(DEFAULT_SCRIPT))
    p_start.add_argument("--local-out", default=str(DEFAULT_LOCAL_OUT))
    p_start.add_argument("--remote-out", default=DEFAULT_REMOTE_OUT)
    p_start.add_argument("--train-limit", type=int, default=1200)
    p_start.add_argument("--grace-sec", type=int, default=300)
    p_start.add_argument("--interval", type=int, default=60)
    p_start.add_argument("--mirror-drive-dir", default="", help="Opsiyonel: /content/drive/MyDrive/...")
    p_start.add_argument("--skip-new", action="store_true", help="Mevcut oturumu yeniden kullan")
    p_start.add_argument("--no-watch", action="store_true")
    p_start.add_argument("--no-caffeinate", action="store_true")
    p_start.add_argument("--no-stop-on-done", action="store_true")
    p_start.set_defaults(func=cmd_start)

    p_watch = sub.add_parser("watch", help="Calisan detached isi izle ve senkronize et")
    p_watch.add_argument("--session", default="bilge-v3")
    p_watch.add_argument("--local-out", default=str(DEFAULT_LOCAL_OUT))
    p_watch.add_argument("--remote-out", default=DEFAULT_REMOTE_OUT)
    p_watch.add_argument("--interval", type=int, default=60)
    p_watch.add_argument("--no-caffeinate", action="store_true")
    p_watch.add_argument("--no-stop-on-done", action="store_true")
    p_watch.set_defaults(func=cmd_watch)

    p_status = sub.add_parser("status", help="Tek seferlik durum ve GPU kontrolu")
    p_status.add_argument("--session", default="bilge-v3")
    p_status.add_argument("--remote-out", default=DEFAULT_REMOTE_OUT)
    p_status.set_defaults(func=cmd_status)

    p_sync = sub.add_parser("sync", help="Tum uzak ciktilari yerele indir")
    p_sync.add_argument("--session", default="bilge-v3")
    p_sync.add_argument("--local-out", default=str(DEFAULT_LOCAL_OUT))
    p_sync.add_argument("--remote-out", default=DEFAULT_REMOTE_OUT)
    p_sync.set_defaults(func=cmd_sync)

    p_stop = sub.add_parser("stop", help="Oturumu kapat ve 0 aktif makine dogrula")
    p_stop.add_argument("--session", default="bilge-v3")
    p_stop.set_defaults(func=cmd_stop)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
