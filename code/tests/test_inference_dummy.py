import os
import numpy as np
import config
import main_infer_NoRegRef
from utilities import read_image


def test_no_Reg_ref_copies_the_pDRR_label_to_every_tDRR():
    main_infer_NoRegRef.main()
    scan = config.scans()[0]
    data = os.path.join(config.path_project_data, scan, "XR1")
    pDRR_label = read_image(os.path.join(data, "pDRR_label.mha"))[0] > 0.5
    out = os.path.join(config.path_results_inference, "NoRegRef", scan, "XR1")
    assert sorted(os.listdir(out)) == sorted(os.listdir(os.path.join(data, "tDRR")))
    for f in os.listdir(out):
        assert np.array_equal(read_image(os.path.join(out, f))[0] > 0.5, pDRR_label)
