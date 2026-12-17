# -*- coding: utf-8 -*-
"""gb_gap1d：boost 族机器学习因子——XGBoost 预测 T+1 隔夜跳空 open(T+1)/close(T)−1
（2026-08-23 用户口述规格）。

命名约定（用户裁定）：gb_ 前缀 = gradient boosting 族（XGBoost/LightGBM），
mlp_ 前缀保留给深度学习族；列所有权归本脚本。

规格：
  输入  = 11 个公式因子（无原始 OHLCV 列）：
            Volatility(波动率) / WinnerRate(筹码) / Return_5d(动量) /
            Reversal_60d(反转) / GZ2000_return_5d(国证2000) /
            Turnover_3d_rank + Return_1d_rank(排序横截面) /
            Bollinger_width(布林带) + Stochastic_K(KDJ) /
            Gap_pct(当日跳空) + Intraday_return(当日日内收益)
  目标  = open(T+1) / close(T) − 1（后复权口径，除权日不失真；次日停牌样本剔除）
  模型  = XGBoost 回归（reg:squarederror，保守小树；1000 树上限 + 早停 50 轮
          无改善，训练尾段 10% 交易日验证——2026-09-04 用户裁定，原 300 树固定）
  管道  = expanding walk-forward OOF：2015 起，≥960 交易日出 OOS，每 120 交易日
          重训，训练尾段截 label_buffer=6（目标最远引用 T+1，1+5 安全边际）
  产出  = 池因子表（spec.factor_table）列 gb_gap1d（本脚本拥有列所有权；全历史重建覆盖旧值）
          + 权重档 models/{pool}/gb_gap1d.joblib = 全局终段缓存
            {model, features, seg_start}（增量流水线用；删除即触发全量重建）

日更行为（2026-09-14 用户裁定：无 CLI 参数、无校验）：
  全局模式默认走权重档——档在 → 只补表内 gb 为 NULL 的日期（date >= 档内
  seg_start，即终段覆盖域，与全量重建同模型同特征逐位等价），秒级；档无 /
  旧格式（scoped 时代无 seg_start 字段）→ 全量重建并落档。想强制重建 =
  手动删 models/{pool}/gb_gap1d.joblib 再跑。已知取舍：段滚动（约半年一次）
  或历史数据重述后档会陈旧，不检测不报错，删档即愈。

验收基准（过去实测）：最强单因子 Gap_pct 的 IC 0.089；gap1d 主模型
（35 因子 LightGBM）IC ~0.19；早期带 OHLCV 的迭代版（100 列 + 9 因子）
IC 0.1912（已归档删除）。

Usage:
    python -m factors.build_gb_gap1d                     # 默认池（env/现役=mainboard_all）；档在=增量，档无=全量+落档
    python -m factors.build_gb_gap1d --pool mainboard_all
    rm models/<pool>/gb_gap1d.joblib                      # 想强制全量重建 = 删档（档本身就是开关）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DB_PATH
from pools.spec import get_pool, PoolSpec
from pools.membership import union_codes
from factors import store
from strategies.lgb import buffered_train_end

TRAIN_START = "2015-01-01"
MIN_TRAIN_DAYS = 960
CADENCE = 120
LABEL_BUFFER = 6               # 目标最远引用 T+1，1+5 安全边际
COL = "gb_gap1d"
FORMULA_FACTORS = [
    "Volatility", "WinnerRate", "Return_5d", "Reversal_60d",
    "GZ2000_return_5d", "Turnover_3d_rank", "Return_1d_rank",
    "Bollinger_width", "Stochastic_K",
    "Gap_pct", "Intraday_return",              # 用户裁定加入
]

XGB_PARAMS = dict(
    # 2026-09-04 用户裁定：n_estimators 300→1000 + 早停范式（原 300 树固定无早停）；
    # 耐心轮数终值 50（同日裁定：先 10 后 50，与主模型 LGB 早停同容忍度）。
    # 验证集 = fit_segment 尾段 10% 交易日
    objective="reg:squarederror", max_depth=4, n_estimators=1000,
    learning_rate=0.06, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=1.0, tree_method="hist",
    random_state=42, n_jobs=-1, early_stopping_rounds=50,
)


def fit_segment(X: pd.DataFrame, yt: pd.Series, ok: np.ndarray):
    """单段拟合：训练行尾段 10% 交易日做早停验证集（时序切分，与主模型
    validation_fraction=0.10 同约定；eval 指标 rmse）。early stopping 触发时
    xgboost ≥1.6 的 predict 自动用 best_iteration，无需显式传 iteration_range。"""
    X_tr, y_tr = X.loc[ok], yt[ok]
    dts = X_tr.index.get_level_values("date")
    uniq = dts.unique().sort_values()
    n_val = max(1, int(len(uniq) * 0.10))
    val_mask = np.asarray(dts.isin(set(uniq[-n_val:])))
    m = xgb.XGBRegressor(**XGB_PARAMS)
    m.fit(X_tr[~val_mask].values, y_tr[~val_mask].values,
          eval_set=[(X_tr[val_mask].values, y_tr[val_mask].values)], verbose=False)
    return m


def load_panel(spec: PoolSpec) -> tuple[pd.DataFrame, pd.Series]:
    # kline 仅用于构造目标：次行开盘 / 当日收盘 − 1（后复权）
    con = duckdb.connect(str(DB_PATH), read_only=True)
    codes = union_codes(con=con, pool=spec.name)   # 池时点化：快照全历史成员并集
    ph = ",".join(["?"] * len(codes))
    k = con.execute(
        f"SELECT code, date, open, close, adj_factor "
        f"FROM daily_raw WHERE code IN ({ph}) AND date >= ? ORDER BY code, date",
        [*codes, TRAIN_START]).fetchdf()
    k["date"] = pd.to_datetime(k["date"])
    for c in ("open", "close"):
        k[c] = k[c] * k["adj_factor"]
    g = k.groupby("code", sort=False)
    nxt_open = g["open"].shift(-1)
    kidx = pd.MultiIndex.from_arrays([k["code"], k["date"]], names=["code", "date"])
    y = pd.Series(nxt_open.to_numpy() / k["close"].to_numpy() - 1.0, index=kidx)
    y = y.where(nxt_open.notna().to_numpy())   # 次日停牌剔除
    y.name = "target"

    # 输入 = 11 个公式因子列，无原始 OHLCV（因子表 SQL 走 store 单点）
    fv = store.load_panel(con, spec, codes=codes, cols=FORMULA_FACTORS,
                          start=TRAIN_START)
    con.close()
    fv["date"] = pd.to_datetime(fv["date"])
    X = fv.set_index(["code", "date"]).sort_index()
    return X, y


def walk_forward_oof(X: pd.DataFrame, y: pd.Series,
                     cutoff: str | None = None,
                     through: str | None = None) -> tuple[pd.Series, object | None,
                                                          pd.Timestamp | None]:
    """cutoff=None：全局 OOF（行为不变）。scoped 模式（fold_cv 折同步）：
    段起点 >= cutoff 不再重训；跨 cutoff 首段做满量冻结拟合（数据 <
    cutoff − LABEL_BUFFER，复用 buffered_train_end 单源），冻结模型推理到
    through——折测试窗特征零测试期信息。返回 (预测 Series, 终态模型, 终段首日)；
    终段首日 = 最后一次迭代的段起点，权重档补值范围与段滚动共用此口径。"""
    dates = X.index.get_level_values("date")
    uniq_all = dates.unique().sort_values()
    cutoff_ts = pd.Timestamp(cutoff) if cutoff else None
    uniq = uniq_all if through is None else uniq_all[uniq_all <= pd.Timestamp(through)]
    n = len(uniq)
    preds_parts = []
    last = None
    seg_start = None          # 终段首日（每次迭代覆盖；终值 = 最后一段起点）
    frozen = False
    i = MIN_TRAIN_DAYS
    while i < n:
        cut_ts = uniq[max(i - LABEL_BUFFER, 0)]
        seg_dates = set(uniq[i:i + CADENCE])
        seg_mask = dates.isin(seg_dates)
        yt = y.reindex(X.index)
        if cutoff_ts is None or uniq[i] < cutoff_ts:
            train_mask = np.asarray(dates < cut_ts)
            ok = train_mask & yt.notna().to_numpy()
            if ok.sum() > 10000:
                m = fit_segment(X, yt, ok)
                last = m
        elif not frozen:
            # 满量冻结拟合：用尽截止前全部安全数据，此后模型冻结
            cut_safe = buffered_train_end(list(uniq_all), cutoff_ts, LABEL_BUFFER)
            ok = np.asarray(dates < cut_safe) & yt.notna().to_numpy()
            if ok.sum() > 10000:
                m = fit_segment(X, yt, ok)
                last = m
            frozen = True
        seg_start = uniq[i]
        if last is not None:
            Xs = X.loc[seg_mask]
            if len(Xs):
                preds_parts.append(pd.Series(last.predict(Xs.values), index=Xs.index))
        i += CADENCE
    preds = pd.concat(preds_parts) if preds_parts else pd.Series(dtype=float)
    return preds, last, seg_start


def frontier_fill(spec: PoolSpec, cache_path: Path) -> bool:
    """权重档增量路径（全局模式）：档在 → 只补表内 gb 为 NULL 的日期。

    补值范围 = date >= 档内 seg_start 的 NULL 行——与全量重建对终段的
    覆盖同模型同特征逐位等价；更早日期的 NULL（如 2018-12 前设计性缺失、
    旧段内部缺口）不补，留给全量重建。无校验（2026-09-14 用户裁定）：
    段滚动/数据重述导致的陈旧不检测，删档即愈。返回 False 仅当档缺
    seg_start 字段（scoped 时代旧格式）——调用方转全量重建完成迁移。
    """
    t0 = time.time()
    cache = joblib.load(cache_path)
    seg_start = cache.get("seg_start")
    if seg_start is None:
        return False
    model, feats = cache["model"], cache["features"]

    con = duckdb.connect(str(DB_PATH), read_only=True)
    null_dates = [r[0] for r in con.execute(
        f"SELECT DISTINCT date FROM {spec.factor_table} "
        f"WHERE {COL} IS NULL AND date >= ? ORDER BY date", [seg_start]).fetchall()]
    if not null_dates:
        con.close()
        print(f"[{COL}] 池 {spec.name} 权重档在（段起点 {seg_start}），前沿无缺口，跳过"
              f" | 耗时 {time.time() - t0:.1f}s")
        return True
    fv = store.load_panel(con, spec, cols=feats, start=null_dates[0])
    con.close()
    fv = fv[fv["date"].isin(set(null_dates))]
    X = fv.set_index(["code", "date"])[feats]
    pdf = pd.DataFrame({"code": fv["code"].to_numpy(),
                        "date": fv["date"].to_numpy(),
                        "value": model.predict(X.values)})

    con_w = duckdb.connect(str(DB_PATH))
    matched = store.fill_column_nulls(con_w, spec, COL, pdf)
    con_w.execute("CHECKPOINT")
    con_w.close()
    print(f"[{COL}] 池 {spec.name} 增量补值（权重档段起点 {seg_start}）：{len(null_dates)} 个日期"
          f"（{null_dates[0]} ~ {null_dates[-1]}），提交 {len(pdf):,} 行 / matched {matched:,} 行"
          f" | 耗时 {time.time() - t0:.1f}s")
    return True


def main():
    ap = argparse.ArgumentParser(description="gb_gap1d 构建XGBoost 隔夜跳空因子")
    ap.add_argument("--pool", default=None,
                    help="目标池（默认 env QUANTLAB_POOL / mainboard_all）")
    ap.add_argument("--cutoff", default=None,
                    help="折同步 scoped 模式：训练截止（折 test_start）；缺省=全局 OOF")
    ap.add_argument("--through", default=None,
                    help="scoped 模式产出上界（折 test_end）")
    args = ap.parse_args()
    if (args.cutoff is None) != (args.through is None):
        ap.error("--cutoff 与 --through 必须成对使用")
    spec = get_pool(args.pool)

    # 权重档开关（仅全局模式）：档在=增量补值；档无/旧格式=落全量重建
    cache_path = spec.model_dir() / f"{COL}.joblib"
    if args.cutoff is None and cache_path.exists():
        if frontier_fill(spec, cache_path):
            return
        print(f"[{COL}] 池 {spec.name} 权重档为旧格式（缺段起点），转全量重建并落新档")

    t0 = time.time()
    print(f"[{COL}] 池 {spec.name} 加载面板（{len(FORMULA_FACTORS)} 公式因子，无原始 OHLCV）...")
    X, y = load_panel(spec)
    print(f"  面板 {len(X):,} 行 × {X.shape[1]} 列；有效目标 {y.notna().sum():,} 行")

    preds, final_model, seg_start = walk_forward_oof(X, y, cutoff=args.cutoff, through=args.through)
    print(f"  OOS 预测 {len(preds):,} 行，训练耗时 {(time.time() - t0) / 60:.1f} 分钟"
          f"{'（scoped: cutoff=' + args.cutoff + ' through=' + args.through + '）' if args.cutoff else ''}")

    # 评估：日均横截面 rank IC，剔除次日开盘 ±10% 板样本（近似口径，
    # 与 gap1d 主模型的过滤同族；ST ±5% 未细分）
    yv = y.reindex(preds.index)
    ratio_next_open = None
    ok = preds.notna() & yv.notna()
    df_ok = pd.DataFrame({"p": preds[ok], "y": yv[ok]})
    ics_all, ics_safe = [], []
    for _, ch in df_ok.groupby(level="date", sort=True):
        if len(ch) <= 30:
            continue
        ic = spearmanr(ch["p"].values, ch["y"].values).statistic
        if not np.isnan(ic):
            ics_all.append(ic)
        safe = ch[(ch["y"] > -0.095) & (ch["y"] < 0.095)]   # y 即跳空，±10% 板近似
        if len(safe) > 30:
            ic2 = spearmanr(safe["p"].values, safe["y"].values).statistic
            if not np.isnan(ic2):
                ics_safe.append(ic2)
    for tag, ics in (("全样本", ics_all), ("剔±10%板", ics_safe)):
        a = np.asarray(ics)
        print(f"  OOS rank IC[{tag}]: mean={a.mean():+.4f} "
              f"IC IR={a.mean() / a.std():.2f} t={a.mean() / (a.std() / np.sqrt(len(a))):.1f} "
              f"({len(a)} 日)")

    con_w = duckdb.connect(str(DB_PATH))
    s = preds.dropna().copy()
    s.name = "value"
    pdf = s.reset_index()
    pdf["date"] = pdf["date"].astype(str).str[:10]
    pdf = pdf.rename(columns={"value": COL})
    n_match = store.update_columns(con_w, spec, pdf)
    con_w.execute("CHECKPOINT")
    con_w.close()
    print(f"  写入 {COL}@{spec.factor_table}: matched {n_match:,} rows | "
          f"总耗时 {(time.time() - t0) / 60:.1f} 分钟")
    if args.cutoff is None and final_model is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": final_model, "features": FORMULA_FACTORS,
                     "seg_start": str(seg_start)[:10]}, cache_path)
        print(f"  权重档已写入: {cache_path}（段起点 {str(seg_start)[:10]}；"
              f"日常增量补值用，删除即触发全量重建）")


if __name__ == "__main__":
    main()
