"""Full original-vertex ScanNet scoring; abstentions remain errors on valid GT."""
import numpy as np
import torch
from script.eval_scannet import nyu40_dict, calculate_metrics

TARGET_IDS = [1,2,3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36]
POLICY = 'strict_full_scene_abstain_v1'


def validate_gt_alignment(xyz, gt_xyz):
    if xyz.shape != gt_xyz.shape or not np.array_equal(xyz,gt_xyz):
        raise ValueError('GT coordinates/order do not match original Gaussian IDs; equal lengths are insufficient')


def full_scene_predictions(features, support, keep, text_features):
    n=features.shape[0]
    pred=torch.zeros(n,dtype=torch.int64,device=features.device)
    if keep.dtype != torch.int64 or keep.ndim != 1 or (keep<0).any() or (keep>=n).any() or len(keep.unique())!=len(keep):
        raise ValueError('Invalid semantic IDs')
    selected=features[keep]
    valid=(support[keep]>0) & torch.isfinite(selected).all(dim=1) & (selected.norm(dim=1)>0)
    if valid.any():
        text=torch.nn.functional.normalize(text_features,dim=1)
        selected=torch.nn.functional.normalize(selected[valid],dim=1)
        pred[keep[valid]]=(selected @ text.T).argmax(dim=1)+1
    return pred


def score_full_scene(labels, opacity, predictions):
    if labels.shape!=predictions.shape or opacity.shape!=labels.shape:
        raise ValueError('Full-scene prediction, opacity and GT sizes differ')
    gt=torch.zeros_like(labels)
    for new,old in enumerate(TARGET_IDS,1): gt[labels==old]=new
    gt[opacity<.1]=0 # Existing protocol; never additionally mask by keep or support.
    if not (gt>0).any(): raise ValueError('No evaluable GT vertices')
    ious,miou,accuracy,macc=calculate_metrics(gt,predictions.clone(),len(TARGET_IDS)+1)
    return dict(policy=POLICY,miou=miou,point_accuracy=accuracy,mean_class_accuracy=macc,
                per_class_iou=ious.tolist(),valid_gt_vertices=int((gt>0).sum()),
                missing_predictions_on_valid_gt=int(((gt>0)&(predictions==0)).sum()),
                label_ids=TARGET_IDS,unpredicted_label=0,opacity_ignore_threshold=.1)
