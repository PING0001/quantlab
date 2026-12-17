# -*- coding: utf-8 -*-
"""run_daily：预测流水线一键调用（四步串联 + 终检 + 人话摘要）。

数据更新标准四步（AGENTS 契约）的一体化入口，供人 / Agent / 定时任务调用：

    cd /Users/cui/Projects/quantlab-dev && .venv/bin/python run_daily.py

无参数。exit 0 = 当天（最新开市日）L1 完整报告已产出；其余一律 exit 1。
stdout 输出人话摘要（日期/级别/只数/卖出零点/前五榜/报告路径/各步耗时），
可直接转发；失败时给出卡点与输出尾部。

行为（2026-09-17 用户裁定：极简，不做防御性堆砌）：
  - 顺序 subprocess 四步：data.pull → factors.update → factors.build_gb_gap1d
    → forecast_display.generate_lgb（模块路径即契约）
  - pull 的 exit 1 不阻断——新鲜交易日完整性门属预期时序噪声（AGENTS 记载）；
    pull 真实故障同为 exit 1，由终检兜底（数据未到则报告落回旧日期/降级）
  - 后三步任何非零退出立即停
  - 终检（唯一成功判定）：报告 [L1 完整] 且 date == pull 的 latest open day
  - 全程四步输出追加 data/pipeline_run.log（失败取证）
  - 不做：通知发送、重试、并发预检（DuckDB 单写者锁天然互斥，撞锁响亮
    失败并被退出码暴露）、membership/integrity 独立步骤（不属四步契约）
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "data" / "pipeline_run.log"
PY = sys.executable
TAIL_LINES = 15

# 四步契约（AGENTS）：顺序与模块路径即生产流程
STEPS = [
    ("data.pull", [PY, "-m", "data.pull"]),
    ("factors.update", [PY, "-m", "factors.update"]),
    ("factors.build_gb_gap1d", [PY, "-m", "factors.build_gb_gap1d"]),
    ("report", [PY, "-m", "forecast_display.generate_lgb"]),
]


def parse_open_day(pull_stdout: str) -> str | None:
    """pull 必打印的最新开市日（日历口径，与完整性门同源；起步即崩则无）。"""
    m = re.search(r"latest open day: (\d{4}-\d{2}-\d{2})", pull_stdout)
    return m.group(1) if m else None


def parse_report(rep: str) -> dict:
    """解析 generate_lgb 输出：级别 / 日期 / 只数 / 卖出零点 / 前五榜 / 报告路径。"""
    out: dict = {"level": None, "date": None, "stocks": None,
                 "sell_zero": None, "top5": [], "html": None}
    m = re.search(r"\[(L1 完整|L2 DOWNGRADED|L3)\]", rep)
    if m:
        out["level"] = m.group(1)
    m = re.search(r"\[(?:L1 完整|L2 DOWNGRADED)\] date=(\S+) stocks=(\d+) sell_zero=(\S+)", rep)
    if m:
        out["date"], out["stocks"], out["sell_zero"] = m.groups()
    m = re.search(r"Top 5 by blended score:\n((?:[ \t]+\d+\..+\n?)+)", rep)
    if m:
        out["top5"] = [ln.strip() for ln in m.group(1).strip().splitlines()]
    m = re.search(r"HTML written to: (\S+)", rep)
    if m:
        out["html"] = m.group(1)
    return out


def check_success(open_day: str | None, rep: dict) -> tuple[bool, str]:
    """终检：L1 完整且报告日 = 最新开市日。返回 (是否成功, 失败原因)。"""
    if open_day is None:
        return False, "pull 输出解析不出最新开市日（pull 是否起步即崩）"
    if rep["level"] is None:
        return False, "报告输出解析不出级别标记"
    if rep["level"] != "L1 完整":
        return False, f"终检不过：报告级别 {rep['level']}（非 L1 完整）"
    if rep["date"] != open_day:
        return False, (f"终检不过：报告 date={rep['date']} ≠ 最新开市日 {open_day}"
                       "（当日数据未到位或上游失败）")
    return True, ""


def tail(text: str, n: int = TAIL_LINES) -> str:
    lines = (text or "").strip().splitlines()
    return "\n".join(lines[-n:])


def append_log(text: str) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text)
        f.flush()


def finish(ok: bool, head: str, body: str, durs: dict, total: float) -> int:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = "成功" if ok else "失败"
    dur_s = " | ".join(f"{k} {v:.0f}s" for k, v in durs.items())
    lines = [f"[run_daily] {stamp} {status} | {head} | 合计 {total:.0f}s（{dur_s}）"]
    if body:
        lines.append(body)
    if not ok:
        lines.append(f"完整日志: {LOG_PATH}")
    print("\n".join(lines))
    append_log(f"\n[run_daily] {stamp} {status} | {head}\n")
    return 0 if ok else 1


def main() -> int:
    t0 = time.time()
    append_log(f"\n{'=' * 70}\n[run_daily] start {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    results: dict[str, subprocess.CompletedProcess] = {}
    durs: dict[str, float] = {}

    for name, cmd in STEPS:
        ts = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        durs[name] = time.time() - ts
        results[name] = r
        blob = (r.stdout or "") + (("\n" + r.stderr) if (r.stderr or "").strip() else "")
        append_log(f"{'-' * 70}\n$ {' '.join(cmd)}  (exit {r.returncode}, {durs[name]:.0f}s)\n{blob}")
        # pull 的 exit 1 不阻断（新鲜交易日完整性门属预期噪声；真实故障由终检兜底）
        if name != "data.pull" and r.returncode != 0:
            return finish(False, f"卡在 {name}（exit {r.returncode}）",
                          f"---- {name} 输出尾部 ----\n{tail(blob)}",
                          durs, time.time() - t0)

    open_day = parse_open_day(results["data.pull"].stdout or "")
    rep = parse_report(results["report"].stdout or "")
    ok, reason = check_success(open_day, rep)
    if not ok:
        last_out = results["report"].stdout or ""
        return finish(False, reason, f"---- report 输出尾部 ----\n{tail(last_out)}",
                      durs, time.time() - t0)

    head = f"报告 {rep['date']} L1 完整 | {rep['stocks']} 只 | 卖出零点 {rep['sell_zero']}"
    body_lines = list(rep["top5"])
    if rep["html"]:
        body_lines.append(f"报告: {rep['html']}")
    return finish(True, head, "\n".join(body_lines), durs, time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
