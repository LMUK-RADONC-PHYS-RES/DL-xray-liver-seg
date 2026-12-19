# Trained weights

The weights of the article are not yet published; they will be released on Zenodo (doi:10.5281/zenodo.22676614 or a later version). Put them into this folder as below; the paths are `config.path_weights_nnUNet`, `config.path_weights_TransMorph` and `config.path_weights_SAM2`.

```
results/training/
├── nnUNet/Dataset602_DRR-4DCT-3-channel-combined-768-largeDataset/nnUNetTrainer__nnUNetResEncUNetLPlans__2d/
│   ├── plans.json, dataset.json     already in the repository
│   └── fold_all/checkpoint_final.pth
├── TransMorph2D/best_model_epoch_433_val_mtrc_35.090000.pth
└── SAM2/sam2_hiera_large.pt
```

- **nnU-Net**: the full trained-model folder (`config.path_weights_nnUNet`). `plans.json` and `dataset.json` are already shipped there; add `fold_all/checkpoint_final.pth`.
- **TransMorph**: the file `best_model_epoch_433_val_mtrc_35.090000.pth`. It is the best model of the supervised stage, run `2025-08-24-21:19:17_supervised_2025-09-12-00:17:47` of the article's training (stage 1 run `2025-08-24-21:19:17`).
- **SAM2**: the official checkpoint of Meta's SAM2 (Apache-2.0), downloaded with
  ```
  curl -L -o results/training/SAM2/sam2_hiera_large.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
  ```
  sha256: `7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b`

### nnU-Net ablation variants (Supplementary B)
No weights of the three reduced-channel variants are shipped. Train them with `training/main_train_nnUNet.py` after
setting `config.nnUNet_variant` to `'nnU-Net-1ch'`, `'nnU-Net-2ch-pDRR'` or `'nnU-Net-2ch-pCT-liver'`; training writes
to `results/training/nnUNet_retrained/<dataset>/`. Inference reads a variant's weights from
`results/training/nnUNet/<dataset>/nnUNetTrainer__nnUNetResEncUNetLPlans__2d/` (plans.json, dataset.json,
fold_all/checkpoint_final.pth), so copy or link the trained folder there. The datasets are named in
`config.nnUNet_variants`. The article's variants were trained like the 3ch model: nnUNetTrainer, ResEnc-L plans with
batch size 16 and 768 x 768 patches, fold `all`, the same training patients.
