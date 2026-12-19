"""Triangulate the 3D liver centroid from the 2D liver masks of the two imagers XR1 and XR2.

Chain, per scan:
    pCT_liver           -> 3D centroid                      -> anchor A
    project A to the detector                               -> a_rc
    pDRR_label          -> 2D centroid                      -> pct_ref
    offset = a_rc - pct_ref                                 (the calibration, a constant per imager)
    mask of a phase     -> 2D centroid                      -> r
    triangulate(r_XR1 + offset, r_XR2 + offset)             -> the estimate

The geometry is the dictionary of config.load_geometry():
    P[imager] (3x4), detector_origin, detector_spacing.

Writes to results/analysis/:
    liver_com_triangulation_perphase.csv   one row per model, scan and phase
    cte3d_seg_com_perphase.csv             CTE_3D,seg of every model against the GT masks

The `patient` column of both CSVs holds the scan folder name, kept from the article's code. The model
column of `cte3d_seg_com_perphase.csv` is named `source`.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import csv  # noqa: E402

import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402

from liver_com import com2d, com3d  # noqa: E402
from utilities import list_images  # noqa: E402

VIEWS = tuple(config.imagers)


def px2world(rc, geometry):
    rc = np.atleast_2d(np.asarray(rc, float))
    w = rc * geometry["detector_spacing"][:2] - np.abs(geometry["detector_origin"][:2])
    return np.stack([w[:, 1], w[:, 0]], 1)


def proj3d(X, view, geometry):
    ORIG, SP = geometry["detector_origin"], geometry["detector_spacing"]
    h = geometry["P"][view] @ np.array([X[0], X[1], X[2], 1.0])
    x, y = h[0] / h[2], h[1] / h[2]
    return np.array([(y + abs(ORIG[0])) / SP[0], (x + abs(ORIG[1])) / SP[1]])


def triangulate(p1, p2, geometry):
    """DLT on detector world coords."""
    P = geometry["P"]
    x1, y1 = p1
    x2, y2 = p2
    A = np.array([x1 * P["XR1"][2] - P["XR1"][0], y1 * P["XR1"][2] - P["XR1"][1],
                  x2 * P["XR2"][2] - P["XR2"][0], y2 * P["XR2"][2] - P["XR2"][1]])
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    return (Xh / Xh[3])[:3]


def calibrate(pCT_liver, pDRR_labels, geometry):
    """pCT stage: 3D liver-centroid anchor and the constant per-view offset, or None."""
    C3 = com3d(sitk.GetArrayFromImage(pCT_liver) > 0, pCT_liver)
    if C3 is None:
        return None
    offset = {}
    for v in VIEWS:
        pct_ref = com2d(pDRR_labels[v])
        if pct_ref is None:
            return None
        offset[v] = proj3d(C3, v, geometry) - pct_ref
    return {"offset": offset}


def run_phase(labels, cal, geometry, G3=None):
    """One phase: 3D reference G (or None), the calibrated estimate and the raw estimate."""
    r = {}
    for v in VIEWS:
        c = com2d(labels[v])
        if c is None:
            return None
        r[v] = c
    raw = triangulate(px2world(r["XR1"], geometry)[0], px2world(r["XR2"], geometry)[0], geometry)
    est = triangulate(px2world(r["XR1"] + cal["offset"]["XR1"], geometry)[0],
                      px2world(r["XR2"] + cal["offset"]["XR2"], geometry)[0], geometry)
    return {"G": None if G3 is None else np.array(G3, float), "est": est, "raw": raw}


def _read_label(path):
    return np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(path))) > 0.5


def _row(model, scan, phase, o):
    row = dict(model=model, patient=scan, phase=phase)
    nan = float("nan")
    G = o["G"]
    for i, a in enumerate("xyz"):
        row[f"gt_{a}"] = nan if G is None else G[i]
    for i, a in enumerate("xyz"):
        row[f"est_{a}"] = o["est"][i]
    if G is None:
        row.update(err_3d=nan, err_lat=nan, err_si=nan, err_ap=nan, err_3d_raw=nan)
    else:
        row.update(err_3d=float(np.linalg.norm(o["est"] - G)),
                   err_lat=abs(o["est"][0] - G[0]), err_si=abs(o["est"][1] - G[1]),
                   err_ap=abs(o["est"][2] - G[2]),
                   err_3d_raw=float(np.linalg.norm(o["raw"] - G)))
    return row


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}  ({len(rows)} rows)", flush=True)


def main():
    geometry = config.load_geometry()
    per, seg = [], []
    for scan in config.scans():
        folder = os.path.join(config.path_project_data, scan)
        cal = calibrate(sitk.ReadImage(os.path.join(folder, "pCT_liver.mha")),
                        {v: _read_label(os.path.join(folder, v, "pDRR_label.mha")) for v in config.imagers},
                        geometry)
        if cal is None:
            print(f"{scan}: pCT centroid failed, skipped", flush=True)
            continue
        sources = [("GT", lambda v, f: os.path.join(folder, v, "tDRR_label", f))]
        for m in config.models:
            d = os.path.join(config.path_results_inference, m, scan)
            if os.path.isdir(d):
                sources.append((m, lambda v, f, d=d: os.path.join(d, v, f)))
        files = [os.path.basename(p) for p in list_images(os.path.join(folder, VIEWS[0], "tDRR_label"))]
        for f in files:
            phase = int(os.path.splitext(f)[0].split("-")[-1])
            p3 = os.path.join(folder, "4DCT_liver", f)
            G3 = None
            if os.path.exists(p3):
                img = sitk.ReadImage(p3)
                G3 = com3d(sitk.GetArrayFromImage(img) > 0, img)
            out = {}
            for name, path in sources:
                paths = {v: path(v, f) for v in config.imagers}
                if not all(os.path.exists(p) for p in paths.values()):
                    continue
                o = run_phase({v: _read_label(p) for v, p in paths.items()}, cal, geometry, G3)
                if o is None:
                    continue
                out[name] = o
                per.append(_row(name, scan, phase, o))
            if "GT" in out:
                gt_row = _row("GT", scan, phase, out["GT"])
                for name, o in out.items():
                    if name != "GT":
                        r = _row(name, scan, phase, o)
                        seg.append(dict(source=name, patient=scan, phase=phase,
                                        cte3d_seg=float(np.linalg.norm(o["est"] - out["GT"]["est"])),
                                        cte3d_cal=r["err_3d"], cte3d_cal_gtmask=gt_row["err_3d"]))
        print(f"{scan}: done", flush=True)
    os.makedirs(config.path_results_analysis, exist_ok=True)
    if per:
        _write(os.path.join(config.path_results_analysis, "liver_com_triangulation_perphase.csv"), per)
    if seg:
        _write(os.path.join(config.path_results_analysis, "cte3d_seg_com_perphase.csv"), seg)


if __name__ == "__main__":
    main()
