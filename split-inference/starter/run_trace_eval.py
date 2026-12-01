#!/usr/bin/env python3
from __future__ import annotations

"""
Trace-driven Split Inference Evaluator (Oracle & Fixed Splits).

Chỉ cần chỉnh phần CONFIG ở ngay đầu file (hoặc truyền tham số CLI),
sau đó chạy 1 lệnh duy nhất:
    $SPLIT_VENV/bin/python run_trace_eval.py

Kết quả sẽ tự động in ra màn hình và lưu log + CSV vào thư mục LOG_DIR.
"""
import argparse
import csv
import datetime
import io
import os
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splitlib as S
from split_serve import _nodelay, recv_msg, send_msg

# ==============================================================================
# 1. CONFIG — CHỈNH CÁC THÔNG SỐ CỦA BẠN TẠI ĐÂY
# ==============================================================================
CONFIG = {
    # Danh sách file trace CSV (có thể chạy 1 hoặc nhiều file cùng lúc, hỗ trợ cả glob như "../traces/report_car_*.csv")
    #   - Bộ 6 phương tiện Belgian 4G/LTE (>500 mẫu mỗi file):
    #       bicycle (658), bus (758), car (581), foot (619), train (532), tram (659)
    #   - Bộ tự sinh 10,000 mẫu ngẫu nhiên [0.1, 100.0] Mbps
    "TRACE_FILES": [
        "../traces/report_bicycle_0002.csv",
        "../traces/report_bus_0003.csv",
        "../traces/report_car_0004.csv",
        "../traces/report_foot_0002.csv",
        "../traces/report_train_0003.csv",
        "../traces/report_tram_0002.csv",
        "../traces/random_0_100_10k.csv",
    ],

    # Giới hạn số bước đọc từ mỗi trace (đặt None nếu muốn chạy hết cả file)
    "MAX_STEPS": 50,

    # Mô hình & layout bộ nhớ
    "MODEL": "mobilenet_v3_large",          # "resnet18" hoặc "mobilenet_v3_large"
    "CHANNELS_LAST": False,       # False = NCHW, True = NHWC (--channels-last)
    "PRETRAINED": False,

    # Danh sách RTT (ms) muốn thử — có thể đặt 1 giá trị [20.0] hoặc nhiều [5.0, 20.0, 50.0]
    "RTTS_MS": [5.0, 20.0, 50.0],

    # Chế độ chạy:
    #   "oracle" : chỉ chạy Oracle (biết trước bw_mbps của từng bước)
    #   "fix"    : chạy lần lượt từng điểm cắt cố định
    #   "both"   : chạy cả từng điểm cắt cố định lẫn Oracle để so sánh trực tiếp
    "MODE": "both",

    # Nếu MODE là "fix" hoặc "both":
    #   "all" -> chạy TẤT CẢ các điểm cắt của mô hình (input, từng stage, all_local)
    #   hoặc liệt kê cụ thể, ví dụ: ["all_local", "layer2", "layer3", "input"]
    "FIX_SPLITS": "all",

    # Testbed thực thi:
    #   "live"     -> Chạy thật qua 2 tiến trình Client-Server TCP socket (1x/1x)
    #   "scenario" -> Chạy trên Scenario Model (dùng hằng số profile + slowdown/speedup)
    #   "both"     -> Chạy cả Live Harness (1x/1x) và Scenario Model (8x/20x)
    "TESTBED": "live",

    # Hệ số kịch bản (chỉ dùng khi TESTBED là "scenario" hoặc "both")
    "DEVICE_SLOWDOWN": 25.0,
    "TAIL_SPEEDUP": 40.0,

    # Cấu hình hệ thống cho Live Harness
    "PORT": 8472,
    "THREADS": 4,                 # Ghim 4 thread cho mỗi process client/server (giống --selftest của split_serve.py)
    "PROFILE_REPEATS": 15,        # Số lần lặp (lấy median) để profile hằng số mỗi điểm cắt cho Oracle

    # Thư mục lưu log và CSV kết quả
    "LOG_DIR": "../logs",
}
# ==============================================================================


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def load_trace(trace_path: Path, max_steps: int | None) -> list[tuple[int, float, float]]:
    steps = []
    with trace_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_steps is not None and i >= max_steps:
                break
            steps.append((i, float(row["elapsed_s"]), float(row["bw_mbps"])))
    if not steps:
        raise ValueError(f"Trace file {trace_path} is empty.")
    return steps


class LiveClientSession:
    """Giữ kết nối TCP liên tục tới server của split_serve.py."""

    def __init__(self, model_name: str, pretrained: bool, channels_last: bool,
                 port: int, threads: int):
        import torch
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.model_name = model_name
        self.pretrained = pretrained
        self.channels_last = channels_last
        self.port = port
        self.threads = threads

        self.stage_names, mods = S.build_model(model_name, pretrained, channels_last)
        S.set_split_index(self.stage_names)
        self.mods = list(mods)
        self.points = S.split_points(self.stage_names)

        self.x = torch.randn(*S.INPUT_SHAPE)
        if channels_last:
            self.x = self.x.to(memory_format=torch.channels_last)

        self.srv_proc = None
        self.sock = None

    def start(self):
        env = dict(os.environ)
        if self.threads:
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(self.threads)
        serve_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_serve.py")
        self.srv_proc = subprocess.Popen(
            [sys.executable, serve_script, "--role", "server",
             "--port", str(self.port), "--threads", str(self.threads)],
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env,
        )
        for _ in range(50):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect(("127.0.0.1", self.port))
                _nodelay(sock)
                self.sock = sock
                return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("Could not connect to split_serve.py server.")

    def close(self):
        if self.sock is not None:
            try:
                send_msg(self.sock, pickle.dumps({"op": "bye"}))
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self.srv_proc is not None:
            self.srv_proc.terminate()
            self.srv_proc.wait(timeout=5)
            self.srv_proc = None

    def run_step(self, split: str, bw_mbps: float, rtt_ms: float) -> dict:
        torch = self.torch
        if split == "all_local":
            t0 = time.perf_counter()
            with torch.no_grad():
                h = self.x
                for mod in self.mods:
                    h = mod(h)
            dev_s = time.perf_counter() - t0
            return {
                "split": split, "tx_bytes": 0,
                "dev_ms": dev_s * 1000.0, "ser_ms": 0.0,
                "transfer_ms": 0.0, "rtt_actual_ms": 0.0,
                "deser_ms": 0.0, "remote_ms": 0.0,
                "total_ms": dev_s * 1000.0, "effective_bw_mbps": 0.0,
            }

        k = -1 if split == "input" else S.SPLIT_INDEX[split]
        t_start = time.perf_counter()
        with torch.no_grad():
            h = self.x
            for mod in self.mods[: k + 1]:
                h = mod(h)
        t_dev = time.perf_counter()

        buf = io.BytesIO()
        torch.save(h.contiguous(), buf)
        payload = buf.getvalue()
        t_ser = time.perf_counter()

        req_bytes = pickle.dumps({
            "model": self.model_name,
            "pretrained": self.pretrained,
            "channels_last": self.channels_last,
            "start_index": k + 1,
            "tensor": payload,
            "rtt_ms": rtt_ms,
        })
        send_msg(self.sock, req_bytes, bandwidth_mbps=bw_mbps)
        resp = pickle.loads(recv_msg(self.sock))
        t_end = time.perf_counter()

        dev_s = t_dev - t_start
        ser_s = t_ser - t_dev
        wire_s = t_end - t_ser
        remote_s = resp.get("compute_s", 0.0)
        deser_s = resp.get("deser_s", 0.0)
        rtt_actual_s = resp.get("rtt_actual_s", rtt_ms / 1000.0)
        transfer_s = max(1e-9, wire_s - rtt_actual_s - remote_s - deser_s)
        eff_bw = (len(req_bytes) * 8.0) / transfer_s / 1e6

        return {
            "split": split, "tx_bytes": len(req_bytes),
            "dev_ms": dev_s * 1000.0, "ser_ms": ser_s * 1000.0,
            "transfer_ms": transfer_s * 1000.0, "rtt_actual_ms": rtt_actual_s * 1000.0,
            "deser_ms": deser_s * 1000.0, "remote_ms": remote_s * 1000.0,
            "total_ms": (t_end - t_start) * 1000.0, "effective_bw_mbps": eff_bw,
        }

    def profile_all_splits(self, repeats: int = 15) -> dict[str, dict]:
        """Đo các hằng số nội tại (dev, ser, deser, remote, tx_bytes) cho từng điểm cắt (lấy median)."""
        profile = {}
        for sp in self.points:
            samples = []
            for i in range(repeats + 1):
                res = self.run_step(sp, bw_mbps=50.0, rtt_ms=0.0)
                if i > 0:
                    samples.append(res)
            mid = len(samples) // 2
            profile[sp] = {
                "tx_bytes": samples[0]["tx_bytes"],
                "dev_ms": sorted(r["dev_ms"] for r in samples)[mid],
                "ser_ms": sorted(r["ser_ms"] for r in samples)[mid],
                "deser_ms": sorted(r["deser_ms"] for r in samples)[mid],
                "remote_ms": sorted(r["remote_ms"] for r in samples)[mid],
            }
        return profile


def estimate_split_ms(prof_entry: dict, split: str, bw_mbps: float, rtt_ms: float,
                      device_slowdown: float = 1.0, tail_speedup: float = 1.0) -> float:
    """Công thức tính độ trễ cho mọi điểm cắt với bất kỳ bandwidth lẻ & RTT nào."""
    dev = prof_entry["dev_ms"] * device_slowdown
    if split == "all_local":
        return dev
    link = (prof_entry["tx_bytes"] * 8.0) / (max(bw_mbps, 1e-6) * 1e6) * 1000.0 + rtt_ms
    remote = prof_entry["remote_ms"] / max(tail_speedup, 1e-6)
    return dev + prof_entry["ser_ms"] + link + prof_entry["deser_ms"] + remote


def pick_oracle_split(profile: dict[str, dict], bw_mbps: float, rtt_ms: float,
                      device_slowdown: float = 1.0, tail_speedup: float = 1.0) -> tuple[str, float]:
    best_sp, best_ms = None, float("inf")
    for sp, entry in profile.items():
        t_ms = estimate_split_ms(entry, sp, bw_mbps, rtt_ms, device_slowdown, tail_speedup)
        if t_ms < best_ms:
            best_ms, best_sp = t_ms, sp
    return best_sp, best_ms


def summarize_results(rows: list[dict]) -> dict:
    totals = sorted(r["total_ms"] for r in rows)
    eff_bws = [r["effective_bw_mbps"] for r in rows if r["tx_bytes"] > 0]
    splits_used = {}
    for r in rows:
        splits_used[r["split"]] = splits_used.get(r["split"], 0) + 1
    return {
        "steps": len(rows),
        "mean_ms": sum(totals) / len(totals),
        "p50_ms": percentile(totals, 50),
        "p95_ms": percentile(totals, 95),
        "p99_ms": percentile(totals, 99),
        "total_sum_s": sum(totals) / 1000.0,
        "mean_eff_bw": (sum(eff_bws) / len(eff_bws)) if eff_bws else 0.0,
        "splits_used": splits_used,
    }


def main():
    ap = argparse.ArgumentParser(description="Trace-driven Oracle & Fixed Split Evaluator.")
    ap.add_argument("--trace", default=",".join(CONFIG["TRACE_FILES"]),
                    help="Comma-separated trace CSV paths")
    ap.add_argument("--max-steps", type=int, default=CONFIG["MAX_STEPS"])
    ap.add_argument("--model", default=CONFIG["MODEL"])
    ap.add_argument("--channels-last", action="store_true", default=CONFIG["CHANNELS_LAST"])
    ap.add_argument("--rtts", default=",".join(str(x) for x in CONFIG["RTTS_MS"]),
                    help="Comma-separated RTTs in ms, e.g. 5,20,50")
    ap.add_argument("--mode", choices=["oracle", "fix", "both"], default=CONFIG["MODE"])
    ap.add_argument("--testbed", choices=["live", "scenario", "both"], default=CONFIG["TESTBED"])
    ap.add_argument("--device-slowdown", type=float, default=CONFIG["DEVICE_SLOWDOWN"])
    ap.add_argument("--tail-speedup", type=float, default=CONFIG["TAIL_SPEEDUP"])
    ap.add_argument("--port", type=int, default=CONFIG["PORT"])
    args = ap.parse_args()

    rtts = [float(x.strip()) for x in args.rtts.split(",") if x.strip()]
    base_dir = Path(__file__).resolve().parent
    trace_paths = []
    for raw_t in args.trace.split(","):
        t = raw_t.strip()
        if not t:
            continue
        if any(ch in t for ch in "*?["):
            matched = sorted(base_dir.glob(t))
            if not matched:
                raise FileNotFoundError(f"No trace files matched pattern: {t}")
            trace_paths.extend(p.resolve() for p in matched)
        else:
            p = (base_dir / t).resolve() if not Path(t).is_absolute() else Path(t)
            trace_paths.append(p)
    log_dir = (base_dir / CONFIG["LOG_DIR"]).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"eval_{args.model}_{ts}.log"
    steps_csv = log_dir / f"eval_{args.model}_{ts}_steps.csv"
    summary_csv = log_dir / f"eval_{args.model}_{ts}_summary.csv"

    threads = CONFIG["THREADS"] or max(1, min(4, (os.cpu_count() or 4) // 2))
    traces = [(tp.name, load_trace(tp, args.max_steps)) for tp in trace_paths]

    log_lines = []

    def log(msg: str = ""):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"=== Trace Evaluation ({ts}) ===")
    log(f"Traces: {', '.join(f'{name} ({len(st)} steps)' for name, st in traces)}")
    log(f"Model: {args.model} | Layout: {'NHWC' if args.channels_last else 'NCHW'}")
    tb_desc = "live (1.0x/1.0x)" if args.testbed == "live" else (
        f"scenario ({args.device_slowdown}x/{args.tail_speedup}x)" if args.testbed == "scenario"
        else f"both [live 1.0x/1.0x + scenario {args.device_slowdown}x/{args.tail_speedup}x]"
    )
    log(f"RTTs: {rtts} ms | Mode: {args.mode} | Testbed: {tb_desc}")

    session = LiveClientSession(args.model, CONFIG["PRETRAINED"], args.channels_last, args.port, threads)
    session.start()

    step_rows = []
    summary_rows = []
    try:
        log("\n[1] Profiling all split points on live harness...")
        profile = session.profile_all_splits(repeats=CONFIG["PROFILE_REPEATS"])
        log(f"  {'split':<16}{'tx_bytes':>12}{'dev_ms':>10}{'ser_ms':>10}{'deser_ms':>10}{'remote_ms':>11}")
        for sp, e in profile.items():
            log(f"  {sp:<16}{e['tx_bytes']:>12,}{e['dev_ms']:>10.2f}{e['ser_ms']:>10.2f}"
                f"{e['deser_ms']:>10.2f}{e['remote_ms']:>11.2f}")

        if CONFIG["FIX_SPLITS"] == "all":
            fix_list = list(session.points)
        else:
            fix_list = list(CONFIG["FIX_SPLITS"])

        policies = []
        if args.mode in ("fix", "both"):
            for sp in fix_list:
                policies.append(("fix", sp))
        if args.mode in ("oracle", "both"):
            policies.append(("oracle", None))

        testbeds = ["live", "scenario"] if args.testbed == "both" else [args.testbed]

        for trace_name, steps in traces:
            if trace_name.startswith("report_") and len(trace_name.split("_")) >= 3:
                mobility_mode = trace_name.split("_")[1]
            elif trace_name.startswith("random_"):
                mobility_mode = "random"
            else:
                mobility_mode = "custom"
            log(f"\n============================================================")
            log(f"DATASET: {trace_name} | mode={mobility_mode} ({len(steps)} steps)")
            log(f"============================================================")
            for tb in testbeds:
                ds = 1.0 if tb == "live" else args.device_slowdown
                ts_up = 1.0 if tb == "live" else args.tail_speedup

                for rtt_ms in rtts:
                    log(f"\n[2] Testbed={tb.upper()} ({ds}x/{ts_up}x) · RTT={rtt_ms} ms")
                    log(f"  {'policy':<20}{'mean_ms':>10}{'p50_ms':>10}{'p95_ms':>10}{'p99_ms':>10}"
                        f"{'sum_s':>10}{'eff_bw':>10}  splits_used")

                    for p_type, fixed_sp in policies:
                        p_name = f"fix:{fixed_sp}" if p_type == "fix" else "oracle"
                        cur_rows = []
                        for step_idx, elapsed_s, bw_mbps in steps:
                            if p_type == "oracle":
                                chosen_sp, est_ms = pick_oracle_split(profile, bw_mbps, rtt_ms, ds, ts_up)
                            else:
                                chosen_sp = fixed_sp
                                est_ms = estimate_split_ms(profile[chosen_sp], chosen_sp, bw_mbps, rtt_ms, ds, ts_up)

                            if tb == "live":
                                res = session.run_step(chosen_sp, bw_mbps, rtt_ms)
                            else:
                                res = {
                                    "split": chosen_sp,
                                    "tx_bytes": profile[chosen_sp]["tx_bytes"],
                                    "dev_ms": profile[chosen_sp]["dev_ms"] * ds,
                                    "ser_ms": 0.0 if chosen_sp == "all_local" else profile[chosen_sp]["ser_ms"],
                                    "transfer_ms": 0.0 if chosen_sp == "all_local"
                                                   else (profile[chosen_sp]["tx_bytes"] * 8.0) / (bw_mbps * 1e6) * 1000.0,
                                    "rtt_actual_ms": 0.0 if chosen_sp == "all_local" else rtt_ms,
                                    "deser_ms": 0.0 if chosen_sp == "all_local" else profile[chosen_sp]["deser_ms"],
                                    "remote_ms": 0.0 if chosen_sp == "all_local" else profile[chosen_sp]["remote_ms"] / ts_up,
                                    "total_ms": est_ms,
                                    "effective_bw_mbps": bw_mbps,
                                }

                            row = {
                                "trace": trace_name, "mobility_mode": mobility_mode,
                                "testbed": tb, "rtt_ms": rtt_ms, "policy": p_name,
                                "step_idx": step_idx, "elapsed_s": elapsed_s, "target_bw_mbps": bw_mbps,
                                **res,
                            }
                            cur_rows.append(row)
                            step_rows.append(row)

                        st = summarize_results(cur_rows)
                        log(f"  {p_name:<20}{st['mean_ms']:>10.2f}{st['p50_ms']:>10.2f}{st['p95_ms']:>10.2f}"
                            f"{st['p99_ms']:>10.2f}{st['total_sum_s']:>10.2f}{st['mean_eff_bw']:>9.1f}  {st['splits_used']}")
                        summary_rows.append({
                            "trace": trace_name, "mobility_mode": mobility_mode,
                            "testbed": tb, "rtt_ms": rtt_ms, "policy": p_name,
                            "steps": st["steps"], "mean_ms": round(st["mean_ms"], 3),
                            "p50_ms": round(st["p50_ms"], 3), "p95_ms": round(st["p95_ms"], 3),
                            "p99_ms": round(st["p99_ms"], 3), "total_sum_s": round(st["total_sum_s"], 4),
                            "mean_eff_bw_mbps": round(st["mean_eff_bw"], 2),
                            "splits_used": str(st["splits_used"]),
                        })
    finally:
        session.close()

    with log_file.open("w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    with steps_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        w.writeheader()
        w.writerows(step_rows)
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nSaved:\n  - Log:     {log_file}\n  - Summary: {summary_csv}\n  - Steps:   {steps_csv}")


if __name__ == "__main__":
    main()
