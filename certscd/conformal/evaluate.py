"""Evaluation of conformal change certification on held-out pairs (numpy only).

``pair_stats`` collects, for one pair, every count the feasibility report needs; counts of many
pairs are summed by ``add_stats`` and turned into rates and curves by ``summarize``.

Ground truth per pair: the change map (H, W), 1 changed / 0 unchanged (a bool map works too; any
other value, 255, is an unlabeled pixel and is left out of every count), and class maps y1, y2 (H, W)
with values 0..N-1 on changed pixels and -1 elsewhere (land cover is labelled on changed pixels only).

Two families of change detectors from the SAME teacher are compared as precision-recall curves:
  * certification, swept over the offset lam (LAM_GRID); lam = -1 is post-classification
    comparison (PCC) of the top-1 classes;
  * PCC with a confidence threshold t: "changed" where the argmax classes differ and both top-1
    probabilities reach t (PCC_T).
Operating points: the offsets lam_hat chosen by risk control for each alpha.

Certified no-change (both dates' sets = the same single class) is evaluated the same way: a curve
over its offset and one operating point per no-change level; its baseline at lam = -1 is "top-1
classes agree". Errors are truly changed pixels certified unchanged (same-class rebuilds included).
"""

from __future__ import annotations

import numpy as np

from certscd.conformal.cp import (LAM_GRID, certified_counts, disjoint_threshold, prediction_sets,
                                   singleton_agreement_threshold)

PCC_T = np.round(np.linspace(0.0, 1.0, 101), 4)   # confidence thresholds of the PCC curve
_OP = ("cert", "tp", "fp", "tp_diff", "trans_cover", "trans_n", "single", "single_ok")


def _member(sets: np.ndarray, y: np.ndarray, known: np.ndarray) -> np.ndarray:
    out = np.zeros(y.shape, dtype=bool)
    idx = np.where(known, y, 0)
    out[known] = np.take_along_axis(sets, idx[None], 0)[0][known]
    return out


def _ge_counts(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """#{values >= g} for every g of the grid."""
    v = np.sort(np.asarray(values, dtype=np.float64).ravel())
    return v.size - np.searchsorted(v, grid, side="left")


def pair_stats(p1: np.ndarray, p2: np.ndarray, y1: np.ndarray, y2: np.ndarray, changed: np.ndarray,
               t: np.ndarray, lam_hats, lam_ncs=()) -> dict:
    n_cls = p1.shape[0]
    ch = np.asarray(changed)
    changed, unch = ch == 1, ch == 0
    valid = changed | unch                       # labelled pixels
    known1, known2 = y1 >= 0, y2 >= 0
    s1, s2 = prediction_sets(p1, t, 0.0), prediction_sets(p2, t, 0.0)   # class sets (offset 0)
    in1, in2 = _member(s1, y1, known1), _member(s2, y2, known2)
    both = changed & known1 & known2
    diff = both & (y1 != y2)
    same = both & (y1 == y2)
    size1, size2 = s1.sum(0), s2.sum(0)
    single = (size1 == 1) & (size2 == 1)
    a1, a2 = p1.argmax(0), p2.argmax(0)
    lam_star = disjoint_threshold(p1, p2, t)

    st = {
        "pixels": int(valid.sum()), "changed": int(changed.sum()), "unchanged": int(unch.sum()),
        "changed_diff_class": int(diff.sum()), "changed_same_class": int(same.sum()),
        "cov_n": int(known1.sum() + known2.sum()), "cov_hit": int(in1.sum() + in2.sum()),
        "cov_n_class": np.bincount(np.concatenate([y1[known1], y2[known2]]), minlength=n_cls),
        "cov_hit_class": np.bincount(np.concatenate([y1[in1], y2[in2]]), minlength=n_cls),
        "setsize_changed": int(size1[changed].sum() + size2[changed].sum()),
        "setsize_all": int(size1[valid].sum() + size2[valid].sum()),
        "top1_hit": int((a1 == y1)[known1].sum() + (a2 == y2)[known2].sum()),
        # certification curve over the offset lam
        "curve_tp": certified_counts(lam_star[changed]), "curve_fp": certified_counts(lam_star[unch]),
        "curve_tp_diff": certified_counts(lam_star[diff]),
    }
    op = np.zeros((len(lam_hats), len(_OP)), dtype=np.int64)
    fc = np.full(len(lam_hats), np.nan)
    for k, lam in enumerate(lam_hats):
        cert = (lam_star > lam) & valid if np.isfinite(lam) else np.zeros_like(changed)
        cb = cert & both
        op[k] = [cert.sum(), (cert & changed).sum(), (cert & unch).sum(), (cert & diff).sum(),
                 (cb & in1 & in2).sum(), cb.sum(), (cb & single).sum(),
                 (cb & single & (a1 == y1) & (a2 == y2)).sum()]
        if unch.any():
            fc[k] = (cert & unch).sum() / unch.sum()
    st["op"] = op
    st["fc"] = [fc]                      # per-pair rates (a list, concatenated by add_stats)
    # certified no-change: curve over its offset and one operating point per no-change level
    mu = singleton_agreement_threshold(p1, p2, t)
    st["nc_curve_unch"] = certified_counts(mu[unch])
    st["nc_curve_ch"] = certified_counts(mu[changed])
    st["nc_curve_same"] = certified_counts(mu[same])
    nc_op = np.zeros((len(lam_ncs), 4), dtype=np.int64)
    nc_fr = np.full(len(lam_ncs), np.nan)
    for k, lam in enumerate(lam_ncs):
        cert = (mu > lam) & valid if np.isfinite(lam) else np.zeros_like(changed)
        nc_op[k] = [cert.sum(), (cert & unch).sum(), (cert & changed).sum(), (cert & same).sum()]
        if changed.any():
            nc_fr[k] = (cert & changed).sum() / changed.sum()
    st["nc_op"] = nc_op
    st["nc_fr"] = [nc_fr]
    # PCC curve: argmax differs and min(top-1 probability) >= t
    pcc = a1 != a2
    m = np.minimum(p1.max(0), p2.max(0))
    st["pcc_tp"] = _ge_counts(m[pcc & changed], PCC_T)
    st["pcc_fp"] = _ge_counts(m[pcc & unch], PCC_T)
    return st


def add_stats(total: dict | None, st: dict) -> dict:
    if total is None:
        return {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v)
                for k, v in st.items()}
    for k, v in st.items():
        total[k] = total[k] + v          # lists concatenate, arrays and ints add
    return total


def _div(a, b) -> float:
    return float(a) / float(b) if b else float("nan")


def _curve(tp: np.ndarray, fp: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    recall = tp / max(n_pos, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    return recall, precision


def precision_at_recall(recall: np.ndarray, precision: np.ndarray, r: float) -> float:
    """Interpolated precision: the best precision among operating points with recall >= r."""
    ok = (recall >= r) & np.isfinite(precision)
    return float(precision[ok].max()) if ok.any() else float("nan")


def matched_pcc(t: dict, recall: float) -> dict:
    """The most selective PCC threshold whose recall still reaches ``recall``."""
    r, p = _curve(t["pcc_tp"], t["pcc_fp"], t["changed"])
    ok = np.nonzero(r >= recall)[0]
    j = int(ok[-1]) if ok.size else 0
    return {"t": float(PCC_T[j]), "recall": float(r[j]), "precision": float(p[j]),
            "false_change_rate_pooled": _div(t["pcc_fp"][j], t["unchanged"])}


def summarize(t: dict, class_names: list[str], alphas, lam_hats,
              recall_levels=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5), alphas_nc=(), lam_ncs=()) -> dict:
    fc = np.stack(t["fc"]) if t["fc"] else np.zeros((0, len(alphas)))
    out = {
        "coverage": _div(t["cov_hit"], t["cov_n"]),
        "coverage_per_class": {nm: _div(h, n) for nm, h, n in zip(class_names, t["cov_hit_class"], t["cov_n_class"])},
        "mean_set_size_changed": _div(t["setsize_changed"], 2 * t["changed"]),
        "mean_set_size_all": _div(t["setsize_all"], 2 * t["pixels"]),
        "teacher_top1_accuracy_changed": _div(t["top1_hit"], t["cov_n"]),
        "share_same_class_changes": _div(t["changed_same_class"], t["changed_same_class"] + t["changed_diff_class"]),
        "operating_points": {},
    }
    for k, (alpha, lam) in enumerate(zip(alphas, lam_hats)):
        cert, tp, fp, tp_diff, tr_cov, tr_n, single, single_ok = t["op"][k]
        rec = _div(tp, t["changed"])
        out["operating_points"][str(alpha)] = {
            "alpha": float(alpha), "lam_hat": float(lam),
            "recall": rec, "recall_diff_class": _div(tp_diff, t["changed_diff_class"]),
            "precision": _div(tp, cert),
            "false_cert_rate_mean_image": float(np.nanmean(fc[:, k])) if fc.size else float("nan"),
            "false_cert_rate_pooled": _div(fp, t["unchanged"]),
            "transition_coverage": _div(tr_cov, tr_n), "singleton_share": _div(single, tr_n),
            "singleton_accuracy": _div(single_ok, single),
            "pcc_matched_recall": matched_pcc(t, rec) if np.isfinite(rec) else None,
        }
    rc, pc = _curve(t["curve_tp"], t["curve_fp"], t["changed"])
    rp, pp = _curve(t["pcc_tp"], t["pcc_fp"], t["changed"])
    grid_r = np.round(np.arange(0.05, 0.5001, 0.01), 4)
    mean_p = lambda r, p: float(np.nanmean([precision_at_recall(r, p, x) for x in grid_r]))
    out["precision_at_recall"] = {f"{x:g}": {"certified": precision_at_recall(rc, pc, x),
                                             "pcc": precision_at_recall(rp, pp, x)} for x in recall_levels}
    out["mean_precision_recall_5_50"] = {"certified": mean_p(rc, pc), "pcc": mean_p(rp, pp)}
    out["curves"] = {"certified": {"lam": LAM_GRID.tolist(), "recall": rc.tolist(), "precision": pc.tolist()},
                     "pcc": {"t": PCC_T.tolist(), "recall": rp.tolist(), "precision": pp.tolist()}}
    out["pcc_plain"] = {"recall": float(rp[0]), "precision": float(pp[0]),
                        "false_change_rate_pooled": _div(t["pcc_fp"][0], t["unchanged"])}
    # certified no-change
    nfr = np.stack(t["nc_fr"]) if t["nc_fr"] else np.zeros((0, len(alphas_nc)))
    n_same = t["changed_same_class"]
    out["nochange_points"] = {}
    for k, (alpha, lam) in enumerate(zip(alphas_nc, lam_ncs)):
        cert, tp, fp, fp_same = t["nc_op"][k]
        out["nochange_points"][str(alpha)] = {
            "alpha": float(alpha), "lam_hat": float(lam),
            "false_nochange_rate_mean_image": float(np.nanmean(nfr[:, k])) if nfr.size else float("nan"),
            "false_nochange_rate_pooled": _div(fp, t["changed"]),
            "unchanged_recall": _div(tp, t["unchanged"]), "precision": _div(tp, cert),
            "rebuilds_certified_unchanged": _div(fp_same, n_same),
        }
    u, c = t["nc_curve_unch"], t["nc_curve_ch"]
    out["nochange_top1_agree"] = {"unchanged_recall": _div(u[0], t["unchanged"]), "precision": _div(u[0], u[0] + c[0]),
                                  "false_nochange_rate_pooled": _div(c[0], t["changed"])}
    out["curves"]["nochange"] = {"lam": LAM_GRID.tolist(), "unchanged_recall": (u / max(t["unchanged"], 1)).tolist(),
                                 "false_nochange_rate": (c / max(t["changed"], 1)).tolist()}
    return out


__all__ = ["PCC_T", "pair_stats", "add_stats", "summarize", "precision_at_recall", "matched_pcc"]
