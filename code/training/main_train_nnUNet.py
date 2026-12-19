"""Train the article's nnU-Net: 3-channel 2D ResEnc-L network (Dataset602) on pDRR, pDRR_label and tDRR.

Steps (config.nnUNet_steps):
  convert  data/ -> $nnUNet_raw/Dataset602_...  (one case per scan, imager and phase; both imagers in one dataset)
  plan     nnUNetv2_extract_fingerprint, the article's plans.json copied into nnUNet_preprocessed, nnUNetv2_preprocess
  train    nnUNetv2_train, 2D configuration, all training data in one model ("all")
The plans of the article ship in results/training/nnUNet/.../nnUNetTrainer__nnUNetResEncUNetLPlans__2d/.

config.nnUNet_variant selects an input-channel ablation variant (Supplementary B) instead: its own dataset (603, 604
or 605) with a subset of the channels. The article planned each variant with the ResEnc-L planner on its own
fingerprint; those plans equal the 3-channel plans except for the per-channel entries, so the plan step writes the
3-channel plans with the per-channel entries of the variant (one ZScoreNormalization per channel, the intensity
properties of the variant's fingerprint).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

from utilities import list_images  # noqa: E402

DATASET, CHANNELS = config.nnUNet_variants[config.nnUNet_variant]
DATASET_ID = DATASET[len('Dataset'):len('Dataset') + 3]  # e.g. '602'


def convert_dataset(scans, out_dir, channels=('pDRR', 'pDRR_label', 'tDRR')):
    """Write the nnU-Net raw dataset (imagesTr, labelsTr, dataset.json) into out_dir; returns the number of cases.

    Channels in the given order (default: _0000 = pDRR, _0001 = pDRR_label, _0002 = tDRR). Label: tDRR_label.
    Files are copied unchanged.
    """
    out_dir = str(out_dir)
    os.makedirs(os.path.join(out_dir, 'imagesTr'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'labelsTr'), exist_ok=True)
    n = 0
    for scan in scans:
        for imager in config.imagers:
            folder = os.path.join(config.path_project_data, scan, imager)
            for target in list_images(os.path.join(folder, 'tDRR')):
                phase = os.path.splitext(os.path.basename(target))[0]
                stem = f'{scan}-{imager}-{phase}'
                files = {'pDRR': os.path.join(folder, 'pDRR.mha'), 'pDRR_label': os.path.join(folder, 'pDRR_label.mha'),
                         'tDRR': target}
                sources = [files[c] for c in channels]
                for ch, src in enumerate(sources):
                    shutil.copyfile(src, os.path.join(out_dir, 'imagesTr', f'{stem}_{ch:04d}.mha'))
                shutil.copyfile(os.path.join(folder, 'tDRR_label', phase + '.mha'),
                                os.path.join(out_dir, 'labelsTr', f'{stem}.mha'))
                n += 1
    with open(os.path.join(out_dir, 'dataset.json'), 'w') as f:
        # channel names have no functional effect: all channels use ZScoreNormalization
        json.dump({'channel_names': {str(i): c for i, c in enumerate(channels)},
                   'labels': {'background': 0, 'LIVER': 1},
                   'numTraining': n, 'file_ending': '.mha'}, f, indent=4)
    return n


def variant_plans(plans_path, dataset, fingerprint):
    """The 3-channel plans with the per-channel entries of a variant: what the ResEnc-L planner wrote for it."""
    with open(plans_path) as f:
        plans = json.load(f)
    n = len(fingerprint['foreground_intensity_properties_per_channel'])
    plans['dataset_name'] = dataset
    plans['configurations']['2d']['normalization_schemes'] = ['ZScoreNormalization'] * n
    plans['configurations']['2d']['use_mask_for_norm'] = [False] * n
    plans['foreground_intensity_properties_per_channel'] = fingerprint['foreground_intensity_properties_per_channel']
    return plans


def main():
    steps = config.nnUNet_steps
    if 'convert' in steps:
        n = convert_dataset(config.scans(), os.path.join(os.environ['nnUNet_raw'], DATASET), CHANNELS)
        print(f'converted {n} cases')
    if 'plan' in steps:
        # the article's plans (2d batch size 16) are used instead of newly planned ones
        subprocess.run(['nnUNetv2_extract_fingerprint', '-d', DATASET_ID, '--verify_dataset_integrity'],
                       check=True, env=os.environ.copy())
        out = os.path.join(os.environ['nnUNet_preprocessed'], DATASET)
        os.makedirs(out, exist_ok=True)
        if config.nnUNet_variant == 'nnU-Net':  # the deployed model: the article's plans as they are
            shutil.copyfile(os.path.join(config.path_weights_nnUNet, 'plans.json'),
                            os.path.join(out, 'nnUNetResEncUNetLPlans.json'))
            shutil.copyfile(os.path.join(config.path_weights_nnUNet, 'dataset.json'), os.path.join(out, 'dataset.json'))
        else:
            with open(os.path.join(out, 'dataset_fingerprint.json')) as f:
                fingerprint = json.load(f)
            with open(os.path.join(out, 'nnUNetResEncUNetLPlans.json'), 'w') as f:
                json.dump(variant_plans(os.path.join(config.path_weights_nnUNet, 'plans.json'), DATASET, fingerprint),
                          f, indent=4)
            shutil.copyfile(os.path.join(os.environ['nnUNet_raw'], DATASET, 'dataset.json'),
                            os.path.join(out, 'dataset.json'))
        subprocess.run(['nnUNetv2_preprocess', '-d', DATASET_ID, '-plans_name', 'nnUNetResEncUNetLPlans', '-c', '2d', '-np', '8'],
                       check=True, env=os.environ.copy())
    if 'train' in steps:
        subprocess.run(['nnUNetv2_train', DATASET_ID, '2d', 'all', '-p', 'nnUNetResEncUNetLPlans', '-tr', 'nnUNetTrainer'],
                       check=True, env=os.environ.copy())


if __name__ == '__main__':
    main()
