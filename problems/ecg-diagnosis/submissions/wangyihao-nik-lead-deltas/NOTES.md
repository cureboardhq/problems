# Lead differences and gated residual models

Yihao WANG

This entry builds on the short-window ensemble recipe in the notes for gregorybartolo-resnet1d-ensemble. The implementation is independent. Each member centers a 12-lead window and predicts five logits. Selected members concatenate scaled first differences of the raw signal, which preserve rapid changes. One configuration uses sigmoid gates to rescale residual channels. The convolutions run along time only, using a singleton spatial axis for channels-last CPU execution.

## Development split

Use PTB-XL folds 1–8 for fitting and hold out all of fold 9. The official test fold was excluded from development. For validation, score each recording by averaging logits at seven equally spaced window positions, then average across networks. These are ranking scores, without calibration.

| Configuration in order | Fold 9 mean AUROC |
| --- | ---: |
| 256 samples, extra residual block, raw and first differences | 0.93589 |
| 256 samples, extra block, raw only | 0.93523 |
| 240 samples, channel gates, raw and first differences | 0.93503 |
| 240 samples, wider temporal kernels and signal perturbations | 0.93384 |
| 256 samples, extra block, channel gates and first differences | 0.93400 |

The first two networks averaged 0.93720, the first three 0.93766 and the first four 0.93792. This is a model-selection split. Small differences here may be selection noise. Combining gates and an extra residual block did not improve the strongest single fit. A useful follow-up would compare each input representation across more folds with matched seeds.

## Execution

For the submitted model, retrain from scratch with all training recordings. A time budget determines how many full members will fit, preserving their order and dropping any unfinished additional fit. CPU speeds, numerical libraries and thread counts can affect the result. No recordings, individual outputs or weights are included.

Wagner et al., PTB-XL, a large publicly available electrocardiography dataset, Scientific Data (2020). [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) is distributed under CC BY 4.0. Research benchmark only. No clinical use.
