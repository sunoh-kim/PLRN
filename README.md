# Position-aware Location Regression Network for Temporal Video Grounding


This repository contains an official PyTorch implementation of Position-aware Location Regression Network (PLRN) for temporal video grounding, which is presented in the paper [Position-aware Location Regression Network for Temporal Video Grounding](https://arxiv.org/abs/2204.05499).


### Position-aware Location Regression Network (PLRN)

![model_overview](./imgs/framework-PLRN.png)
The overall architecture of the proposed network (PLRN). To understand comprehensive contexts with only one semantic phrase, PLRN exploits position-aware features of a query and a video. Specifically, PLRN first encodes both the video and query using positional information of words and video segments. Then, a semantic phrase feature is extracted from an encoded query with attention. The semantic phrase feature and encoded video are merged and made into a context-aware feature by reflecting local and global contexts. Finally, PLRN predicts start, end, center, and width values of a grounding boundary.

## Requirement

 - Ubuntu 16.04
 - Anaconda 3
 - Python 3.6
 - Cuda 10.1
 - Cudnn 7.6.5
 - PyTorch 1.1.0
 
## Preparing Data

We downloaded all data including annotations, video features (I3D for Charades-STA, C3D for ActivityNet Captions), pre-processed annotation information from [here](https://github.com/JonghwanMun/LGI4temporalgrounding).

## Training

```
conda activate plrn
cd PLRN
bash scripts/train_model.sh PLRN plrn charades 0 4 0
```

## Evaluation

```
conda activate plrn
cd PLRN
bash scripts/eval_model.sh PLRN plrn charades 0
```

We used the same [checkpoint selection metric as LGI](https://github.com/JonghwanMun/LGI4temporalgrounding/blob/199e7ab855c30ff25347d15c828473bae929b053/src/utils/eval_utils.py#L29-L30), R@1 at tIoU 0.5, computed on the evaluation set itself (the test split for Charades-STA); no separate validation split is used.
For ActivityNet Captions, the `val_1`, `val_2`, and `val_1` + `val_2` results come from three separate training runs, each with its checkpoint selected by the highest R@0.5 on its own evaluation set.

All four numbers in each reported row (R@0.3, R@0.5, R@0.7, and mIoU) are measured with that single selected checkpoint (`best.pkl`).
The per-metric "New best score" lines printed during training by `renew_best_score` are for monitoring.

## Acknowledgement
[Local-Global Video-Text Interactions for Temporal Grounding](https://github.com/JonghwanMun/LGI4temporalgrounding) was very helpful for our implementation.

## Citation
If you have found our implementation useful, please cite our paper:

	@inproceedings{kim2021position,
			title={Position-aware Location Regression Network for Temporal Video Grounding},
			author={Kim, Sunoh and Yun, Kimin and Choi, Jin Young},
			booktitle={2021 17th IEEE International Conference on Advanced Video and Signal Based Surveillance (AVSS)},
			year={2021}
	}


