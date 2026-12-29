# ruff: noqa: E501
"""Run one DAG experiment against an Ollama server (e.g. the university GPU server).

Replaces the Kaggle notebook for server runs; the pipeline itself is the unchanged
`mats-stod translate` CLI (same checkpoints, cache, logging, --continue-on-error):

  1. records the execution environment -> <out-dir>/hardware.json
     (client machine, Ollama version, served model: digest, quantization, context
     length, parameters; with --ssh also the server's GPU/CPU/RAM/OS and OLLAMA_* settings);
  2. loads the model once (timed separately from document processing);
  3. runs `mats-stod translate` (resumes automatically when --run-id already exists),
     log -> <out-dir>/translate_<run-id>.log, session times -> <out-dir>/execution_timing.json;
  4. writes the report/Excel (scripts/dag_experiment_report.py) and copies the run
     directory and the LLM cache into <out-dir>.

Connection: OPENAI_BASE_URL (e.g. http://localhost:11434/v1 through the SSH tunnel) and
OPENAI_API_KEY (any value for Ollama) come from the environment; nothing is hardcoded.

  uv run python scripts/run_server_experiment.py \
      --experiment configs/experiments/M4_sequential_raw_bilingual_si_ta.yaml \
      --data data/graft_pairs --source si --target ta --portion all \
      --model gemma4-12b-ctx16k --run-id M4_sequential_raw_bilingual-si-ta-all \
      --out-dir outputs/M4_sequential_raw_bilingual/M4_sequential_raw_bilingual-si-ta-all \
      --expect sequential_only [--ssh user@server] [--max-docs 3 --cache-path .cache/x.sqlite]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ["mats-stod", "langgraph", "networkx", "numpy", "openai", "openpyxl", "pydantic",
            "sacrebleu", "scikit-learn"]
REMOTE_SCRIPT = r"""
echo '@@gpu'; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
echo '@@cuda'; nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*'
echo '@@cpu'; lscpu 2>/dev/null | sed -n 's/^Model name: *//p'
echo '@@nproc'; nproc
echo '@@mem_kb'; sed -n 's/^MemTotal: *\([0-9]*\).*/\1/p' /proc/meminfo
echo '@@os'; sed -n 's/^PRETTY_NAME=//p' /etc/os-release
echo '@@ollama'; (ollama --version 2>/dev/null || ~/ollama/bin/ollama --version 2>/dev/null) | tr '\n' ' '
echo; echo '@@ollama_env'; (systemctl show ollama --property=Environment --value 2>/dev/null | tr ' ' '\n';
  for p in $(pgrep -f 'ollama serve'); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null; done) | grep '^OLLAMA_' | sort -u
echo '@@ollama_service'; systemctl is-active ollama 2>/dev/null
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def http_json(url: str, payload: dict | None = None, timeout: float = 900) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - user-configured endpoint
        return json.loads(resp.read().decode("utf-8"))


def run_text(cmd: list[str], timeout: float = 120) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def client_info() -> dict:
    mem = None
    try:
        import psutil  # type: ignore
        mem = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        if Path("/proc/meminfo").exists():
            kb = int(Path("/proc/meminfo").read_text().split("MemTotal:")[1].split()[0])
            mem = round(kb / 2**20, 1)
        elif os.name == "nt":
            out = run_text(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
            mem = round(int(out) / 2**30, 1) if out.isdigit() else None
    cpu = platform.processor()
    if os.name == "nt":
        cpu = run_text(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Processor).Name"]) or cpu
    elif Path("/proc/cpuinfo").exists():
        cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                    if ln.startswith("model name")), cpu)
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"client_host_os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "client_cpu": cpu, "client_cpu_count": os.cpu_count(), "client_ram_gb": mem,
            "python": platform.python_version(), "packages": versions}


def server_info(ssh: str | None) -> dict:
    """Server hardware: over one SSH call (--ssh), else nvidia-smi on this machine."""
    if ssh:
        try:
            # Bytes, not text: text-mode stdin on Windows sends CRLF, and bash then sees a
            # trailing carriage return on every command line.
            proc = subprocess.run(["ssh", ssh, "bash", "-s"], input=REMOTE_SCRIPT.encode("utf-8"),
                                  capture_output=True, timeout=180)
            out = proc.stdout.decode("utf-8", "replace")
            err = proc.stderr.decode("utf-8", "replace").strip()
        except (OSError, subprocess.SubprocessError) as exc:
            out, err, proc = "", f"ssh failed: {exc}", None
        if "@@gpu" not in out or "@@nproc" not in out:
            error = f"ssh exit {proc.returncode}: {err[-300:]}" if proc is not None else err
            print(f"WARNING: server hardware not recorded ({error})", file=sys.stderr)
            return {"server": ssh.split("@")[-1], "gpu": "not recorded (ssh failed)",
                    "server_info_error": error}
    else:
        out = "@@gpu\n" + run_text(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                    "--format=csv,noheader"])
    sections: dict[str, list[str]] = {}
    key = None
    for line in out.splitlines():
        if line.startswith("@@"):
            key = line[2:].strip()
            sections[key] = []
        elif key and line.strip():
            sections[key].append(line.strip())
    gpus = sections.get("gpu", [])
    info = {
        "gpu": "\n".join(gpus) or ("nvidia-smi returned nothing on the server" if ssh
                                   else "not recorded (pass --ssh user@server)"),
        "gpu_count": len(gpus) or None,
        "gpu_memory": ", ".join(g.split(",")[1].strip() for g in gpus if "," in g) or None,
        "gpu_driver": gpus[0].split(",")[2].strip() if gpus and gpus[0].count(",") >= 2 else None,
    }
    if ssh:
        mem_kb = (sections.get("mem_kb") or [""])[0]
        info.update({
            "server": ssh.split("@")[-1],
            "cuda_version": (sections.get("cuda") or [None])[0],
            "server_cpu": (sections.get("cpu") or [None])[0],
            "server_cpu_count": int(sections["nproc"][0]) if sections.get("nproc") else None,
            "server_ram_gb": round(int(mem_kb) / 2**20, 1) if mem_kb.isdigit() else None,
            "server_os": (sections.get("os") or [None])[0],
            "ollama_version_cli": (sections.get("ollama") or [None])[0],
            "ollama_service": (sections.get("ollama_service") or ["not a systemd service"])[0],
            # Empty = no OLLAMA_* variable found in the service or readable process environment.
            "ollama_server_env": sections.get("ollama_env") or "no OLLAMA_* variables found (server defaults)",
        })
    return info


def ollama_info(base: str, model: str) -> dict:
    out: dict = {"serving": "Ollama (OpenAI-compatible endpoint), llm.provider openai_compat",
                 "endpoint_host": base.split("//")[-1].split("/")[0]}
    try:
        out["ollama_version"] = http_json(f"{base}/api/version", timeout=30).get("version")
        show = http_json(f"{base}/api/show", {"model": model}, timeout=60)
        det = show.get("details", {})
        mi = show.get("model_info", {})
        out.update({
            "model": model,
            "model_family": det.get("family"), "model_parameter_size": det.get("parameter_size"),
            "model_format": det.get("format"), "model_quantization": det.get("quantization_level"),
            "parent_model": det.get("parent_model") or None,
            "model_parameters": show.get("parameters"),
            "model_native_context_length": next((v for k, v in mi.items() if k.endswith(".context_length")), None),
        })
        tags = http_json(f"{base}/api/tags", timeout=30).get("models", [])
        out["model_digest"] = next((t.get("digest") for t in tags if t.get("name") in (model, f"{model}:latest")), None)
    except Exception as exc:  # noqa: BLE001 - record, do not hide
        out["ollama_info_error"] = repr(exc)
    return out


def load_model(base: str, model: str) -> tuple[float, dict]:
    """Load the model once (empty prompt) so loading is not counted as document time."""
    t0 = time.perf_counter()
    http_json(f"{base}/api/generate", {"model": model, "prompt": "", "keep_alive": "60m"})
    load_s = round(time.perf_counter() - t0, 2)
    try:
        ps = http_json(f"{base}/api/ps", timeout=30).get("models", [])
        entry = next((m for m in ps if m.get("name") in (model, f"{model}:latest")), {})
        loaded = {"loaded_context_length": entry.get("context_length"),
                  "loaded_size_vram_gb": round(entry["size_vram"] / 2**30, 2) if entry.get("size_vram") else None}
    except Exception as exc:  # noqa: BLE001
        loaded = {"ollama_ps_error": repr(exc)}
    return load_s, loaded


def inference_settings(args) -> dict:
    sys.path.insert(0, str(REPO / "src"))
    from mats_stod.config import load_settings
    overlays = [args.experiment] + ([args.cache_overlay] if args.cache_overlay else [])
    s = load_settings(overlays=overlays, overrides={"llm": {"model": args.model}})
    return {
        "config": args.experiment,
        "translation_condition": s.translation.condition,
        "relation_method": s.relation.method,
        "inference": {
            "temperature": s.llm.temperature, "max_output_tokens": s.llm.max_output_tokens,
            "top_p": s.llm.top_p if s.llm.top_p is not None else "server default (not sent)",
            "top_k": "server default (not sent)", "seed": "not sent", "stop": "none",
            "response_format": "json_object", "thinking": "off (reasoning_effort=none)",
            "timeout_s": s.llm.timeout_s, "provider_max_retries": s.llm.max_retries,
            "retry_on_parse_failure": s.translation.retry_on_parse_failure,
            "request_capacity_limit_tokens_est": s.memory.request_token_limit,
        },
        "cache": {"llm_cache_path": s.llm.cache_path, "use_cache": s.llm.use_cache,
                  "checkpoints": f"runs/{args.run_id}/checkpoints.sqlite"},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--model", required=True, help="Ollama model name served for this run")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--portion", default="all")
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--expect", default=None, help="passed to dag_experiment_report.py")
    ap.add_argument("--ssh", default=None, help="user@server: record the server's GPU/CPU/RAM/OS in one SSH call")
    ap.add_argument("--cache-path", default=None,
                    help="separate LLM cache file (e.g. for a smoke test, so the full run does not reuse it)")
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args()

    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if not base_url or not (os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")):
        sys.exit("Set OPENAI_BASE_URL (e.g. http://localhost:11434/v1) and OPENAI_API_KEY (any value for Ollama).")
    ollama = base_url.rstrip("/").removesuffix("/v1")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    args.cache_overlay = None
    if args.cache_path:
        args.cache_overlay = str(out / "cache_overlay.yaml")
        Path(args.cache_overlay).write_text(f"llm:\n  cache_path: {args.cache_path}\n", encoding="utf-8")

    # 1. environment
    hw = {"platform": "Ollama server reached through OPENAI_BASE_URL; translation client, graph construction "
                      "and evaluation run on this machine",
          **server_info(args.ssh), **ollama_info(ollama, args.model), **client_info(),
          "repo_commit": run_text(["git", "-C", str(REPO), "rev-parse", "HEAD"]),
          "branch": run_text(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"]),
          "git_dirty": bool(run_text(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])),
          **inference_settings(args)}
    hw_path = out / "hardware.json"
    if hw_path.exists():  # a resumed run keeps the first session's record and adds this one
        prev = json.loads(hw_path.read_text(encoding="utf-8"))
        hw = {**prev, "resume_sessions": [*prev.get("resume_sessions", []),
                                          {k: hw.get(k) for k in ("gpu", "ollama_version", "model_digest",
                                                                   "repo_commit", "client_host_os")}]}
    hw_path.write_text(json.dumps(hw, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: hw.get(k) for k in ("gpu", "ollama_version", "model", "model_quantization",
                                              "model_parameters", "repo_commit")}, indent=1))

    # 2. model load (not document time)
    load_s, loaded = load_model(ollama, args.model)
    print(f"Model loaded in {load_s} s: {loaded}")

    # 3. translation (the same CLI; an existing run-id resumes from its checkpoints)
    exe = Path(sys.executable).parent / ("mats-stod.exe" if os.name == "nt" else "mats-stod")
    cmd = [str(exe), "translate", "--experiment", args.experiment,
           *(["--experiment", args.cache_overlay] if args.cache_overlay else []),
           "--data", args.data, "--source", args.source, "--target", args.target,
           "--portion", args.portion, "--model", args.model, "--run-id", args.run_id,
           "--skip-evaluation", "--continue-on-error",
           *(["--max-docs", str(args.max_docs)] if args.max_docs else [])]
    timing_path = out / "execution_timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    session = {"start_utc": now(), "model_load_s": load_s, **loaded, "command": " ".join(cmd[1:])}
    t0 = time.perf_counter()
    rc = None
    with (out / f"translate_{args.run_id}.log").open("a", encoding="utf-8") as log:
        log.write(f"\n=== session start {session['start_utc']} ===\n")
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
                log.flush()
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            rc = "interrupted"
    session.update({"end_utc": now(), "translation_wall_s": round(time.perf_counter() - t0, 1), "exit": rc})
    sessions = [*timing.get("sessions_detail", []), session]
    timing = {
        "execution_start_utc": sessions[0]["start_utc"], "execution_end_utc": session["end_utc"],
        "model_load_s": sessions[0]["model_load_s"],
        "session_model_load_s": [s_["model_load_s"] for s_ in sessions],
        "session_translation_wall_s": [s_["translation_wall_s"] for s_ in sessions],
        "translation_wall_s": round(sum(s_["translation_wall_s"] for s_ in sessions), 1),
        "sessions": len(sessions), "time_guard_fired": False, "sessions_detail": sessions,
    }
    timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    if rc == "interrupted":
        sys.exit("Interrupted. Resume by running the same command again (same --run-id and --out-dir).")

    # 4. report, then copy the run directory and the cache next to it
    run_dir = REPO / "runs" / args.run_id
    if not args.skip_report:
        report = [sys.executable, str(REPO / "scripts" / "dag_experiment_report.py"), "--run", str(run_dir),
                  "--out", str(out / f"{args.run_id}.xlsx"), "--hardware", str(hw_path), "--timing", str(timing_path),
                  *(["--expect", args.expect] if args.expect else [])]
        subprocess.run(report, cwd=REPO, check=False)
    shutil.copytree(run_dir, out / "run", dirs_exist_ok=True)
    cache_rel = inference_settings(args)["cache"]["llm_cache_path"]
    if (REPO / cache_rel).exists():
        (out / "cache").mkdir(exist_ok=True)
        shutil.copy2(REPO / cache_rel, out / "cache" / Path(cache_rel).name)
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
