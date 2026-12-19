"""Per-frame segmentation metrics of every model that has an inference folder: results/analysis/metrics_results.csv."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import pandas as pd  # noqa: E402

from diaphragmOnlyAnalysis import compute_projected_SI_vector  # noqa: E402
from metrics import compute_case_metrics  # noqa: E402
from utilities import list_images, read_image  # noqa: E402


def main():
    geometry = config.load_geometry()
    pixel_spacing = geometry['pixel_spacing_isocenter']
    rows = []
    for model in config.models + [v for v in config.nnUNet_variants if v not in config.models]:
        for scan in config.scans():
            for imager in config.imagers:
                pred_dir = os.path.join(config.path_results_inference, model, scan, imager)
                if not os.path.isdir(pred_dir):
                    continue
                si_vector = compute_projected_SI_vector(geometry['P'][imager])
                for pred_file in list_images(pred_dir):
                    name = os.path.basename(pred_file)
                    stem = os.path.splitext(name)[0]
                    pred, _ = read_image(pred_file)
                    label, _ = read_image(os.path.join(config.path_project_data, scan, imager, 'tDRR_label', name))
                    row = {'model': model, 'patient': config.patient_of(scan), 'scan': scan, 'imager': imager,
                           'case': f"{scan}-{imager}-{stem}"}
                    row.update(compute_case_metrics(pred, label, pixel_spacing, si_vector))
                    rows.append(row)
    columns = ['model', 'patient', 'scan', 'imager', 'case', 'Dice', 'HD95', 'COMdiff', 'NSD_3mm', 'HD95_diaphragm']
    os.makedirs(config.path_results_analysis, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(os.path.join(config.path_results_analysis, 'metrics_results.csv'), index=False)


if __name__ == '__main__':
    main()
