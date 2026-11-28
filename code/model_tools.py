"""Use the two-class order and the same score definitions for every model."""
import numpy as np

from course_data import LABELS


def evaluate(truth,predicted):
    counts=np.bincount(2*np.asarray(truth,dtype=int)+np.asarray(predicted,dtype=int),minlength=4).reshape(2,2)
    return evaluate_counts(counts)


def evaluate_counts(counts):
    counts=np.asarray(counts,dtype=np.int64)
    correct=counts.diagonal()
    precision=correct/np.maximum(counts.sum(0),1)
    recall=correct/np.maximum(counts.sum(1),1)
    f1=2*correct/np.maximum(counts.sum(0)+counts.sum(1),1)
    return dict(accuracy=float(correct.sum()/counts.sum()), macro_f1=float(f1.mean()),
                balanced_accuracy=float(recall.mean()), confusion=counts.tolist(),
                by_class={k:dict(precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),
                                 support=int(counts[i].sum())) for i,k in enumerate(LABELS)})
