"""Full original-vertex ScanNet scoring; abstentions remain errors on valid GT."""
import numpy as np
import torch
from script.eval_scannet import nyu40_dict, calculate_metrics

TARGET_IDS = [1,2,3,4,5,6,7,8,9,10,11,12,14,16,24,28,33,34,36]
CLASS_SETS = {
    19: TARGET_IDS,
    15: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 33, 34],
    10: [1, 2, 4, 5, 6, 7, 8, 9, 10, 33],
}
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

@torch.no_grad()
def protocol_scores(features, ids, labels, opacity, text_embeddings):
    """Score OpenGaussian class subsets and retain exact bootstrap counts."""
    from utils.dara_semantics import validate_indices

    validate_indices(ids, len(labels))
    if (labels.ndim != 1 or opacity.shape != labels.shape or
            features.shape != (len(ids), text_embeddings.shape[1]) or
            len(text_embeddings) != len(TARGET_IDS) or
            not torch.isfinite(text_embeddings).all() or
            not torch.isfinite(features).all() or not torch.isfinite(opacity).all()):
        raise ValueError("Invalid ScanNet feature, text or geometry inputs")
    vectors = torch.nn.functional.normalize(features.float(), dim=1)
    text = torch.nn.functional.normalize(text_embeddings.float(), dim=1)
    similarities = vectors @ text.T
    observed = vectors.norm(dim=1) > 0
    result = {}
    for classes, target in CLASS_SETS.items():
        mapped_gt = torch.zeros_like(labels)
        for label, nyu_id in enumerate(target, 1):
            mapped_gt[labels == nyu_id] = label
        mapped_gt[opacity < .1] = 0
        valid = mapped_gt > 0
        predictions = torch.zeros_like(labels)
        columns = [TARGET_IDS.index(nyu_id) for nyu_id in target]
        predictions[ids[observed]] = similarities[observed][:, columns].argmax(dim=1) + 1
        n = classes + 1
        confusion = torch.bincount(mapped_gt[valid] * n + predictions[valid], minlength=n*n).reshape(n, n)
        inter = confusion.diagonal()[1:]
        gt_count = confusion.sum(dim=1)[1:]
        pred_count = confusion.sum(dim=0)[1:]
        union = gt_count + pred_count - inter
        present = gt_count > 0
        if not present.any():
            raise ValueError(f"No evaluable GT vertices in the {classes}-class protocol")
        result[str(classes)] = dict(
            mIoU=float((inter[present] / union[present]).mean()),
            mAcc=float((inter[present] / gt_count[present]).mean()),
            overall_accuracy=float(inter.sum() / gt_count.sum()),
            label_ids=target, valid_points=int(valid.sum()),
            abstentions=int(confusion[:, 0].sum()),
            intersection=inter.tolist(), union=union.tolist(),
            correct=inter.tolist(), total=gt_count.tolist(),
            predicted=pred_count.tolist(), confusion_matrix=confusion.tolist(),
        )
    return result
