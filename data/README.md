# Data

This folder holds one synthetic dummy 4DCT scan so that the pipeline can be tried without patient data (see the README for which scripts run on it). It is not patient data. The data of the article cannot be shared publicly; they are available from the authors on reasonable request.

## Layout

One folder per 4DCT scan:

```
data/
├── README.md
├── geometry_dummy.json            synthetic stereoscopic geometry, not an imaging system's
└── <centre>-<patient>-<site>-<scan>/        e.g. Dummy-00001-Liver-00
    ├── pCT_liver.mha              3D liver mask of the pCT
    ├── 4DCT_liver/Phase-XX.mha    3D liver mask per 4DCT phase
    ├── XR1/                       XR1 = left imager
    │   ├── pDRR.mha               planning DRR
    │   ├── pDRR_label.mha         liver label of the pDRR
    │   ├── tDRR/Phase-XX.mha      target images: tDRRs, or X-rays
    │   └── tDRR_label/Phase-XX.mha   ground-truth liver labels of the targets
    └── XR2/                       XR2 = right imager, same files
```

Phase-XX is the 4DCT phase (the dummy scan has Phase-00, Phase-10, Phase-20). The file names of an image must be the same in `tDRR/` and `tDRR_label/` of both imagers. The frames in `tDRR/` are processed in sorted file-name order, and SAM2 treats them as one video, so use zero-padded names such as `Phase-00` or `0001`.

Before adding your own scans, remove or move `Dummy-00001-Liver-00`: `config.scans()` takes every folder in this folder.

Folder names follow `<centre>-<patient>-<site>-<scan>`. Repeat 4DCTs of one patient share `<centre>-<patient>`, which is how `perMetricWilcoxonHolm.py` pools them per patient. `config.patient_of` holds the rule.

## Image conventions

- All 2D images are 768 x 768 px, because the networks were trained at that size.
- `pDRR`, `pDRR_label` and the tDRRs of one imager must have the same size and spacing, and the header spacing must be correct, because nnU-Net resamples from it.
- The X-rays (or DRRs) of one imager must have the same in-plane orientation as that imager's `pDRR` and `pDRR_label`.
- Labels are uint8 (0 background, 1 liver). The 3D masks are uint8 with the origin, spacing and direction set so that the centroid of the mask is in world mm.
- Real X-rays go into `tDRR/`, the target channel of the networks (called tDRR). Set `hist_match = True` in `config.py` so that every target image is histogram-matched to the pDRR.

## Which script needs which files

| Script | Files |
|---|---|
| `inference/main_infer_*.py` | `XR1/` and `XR2/`: `pDRR.mha`, `pDRR_label.mha`, `tDRR/` |
| `analysis/evaluate_experiment.py` | `tDRR_label/` (and the inference results); the geometry file (`pixel_spacing_isocenter` and `P`, the latter for the SI direction of HD95 at the diaphragm) |
| `analysis/evaluateLiverCOMTriangulation.py` | `pCT_liver.mha`, `XR1/` and `XR2/`: `pDRR_label.mha`, `tDRR_label/`, the geometry file; `4DCT_liver/` only for CTE_cal (CTE_seg needs no `4DCT_liver/`) |
| `analysis/perMetricWilcoxonHolm.py`, `baselineDiscrepancyCorrelation.py` | the CSVs of the analysis scripts |

## Geometry file

`geometry_dummy.json` (`config.path_geometry`) holds:

- `P`: per imager (`XR1`, `XR2`) the 3 x 4 projection matrix, which maps world mm to detector mm in homogeneous coordinates.
- `detector_origin` and `detector_spacing` (mm): detector pixel (row, col) maps to detector mm through these, as `px2world` and `proj3d` in `evaluateLiverCOMTriangulation.py` define.
- `pixel_spacing_isocenter` (mm): the pixel size at the isocentre, used for all metrics in mm.

`evaluate_experiment.py` uses `pixel_spacing_isocenter` and `P`; `P` gives the SI direction for HD95 at the diaphragm (`HD95_diaphragm`).

The shipped geometry is synthetic (two views at -45 and +45 degrees about the SI axis). Replace it with your system's geometry to use your own data (keep the same keys).
