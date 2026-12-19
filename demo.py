"""Synthetic emotion waveforms -> MFCC features -> softmax classifier.
Writes results.json with accuracy + confusion matrix."""
import json, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from ser.data import make_dataset, EMOTIONS, augment_waveform
from ser.features import extract_dataset, prosody_summary
from ser.model import SoftmaxClassifier, confusion_matrix, accuracy, per_class_metrics

def main():
    X,y=make_dataset(90,seed=1)
    rng=np.random.default_rng(0); idx=rng.permutation(len(y))
    tr,te=idx[:280],idx[280:]
    F=extract_dataset(X)
    clf=SoftmaxClassifier(F.shape[1],4).fit(F[tr],y[tr])
    pred=clf.predict(F[te]); cm=confusion_matrix(y[te],pred,4)
    per={EMOTIONS[i]:round(float(cm[i,i]/max(cm[i].sum(),1)),4) for i in range(4)}
    rng_aug=np.random.default_rng(5)
    X_aug=np.stack([augment_waveform(x,rng_aug) for x in X[te]])
    aug_acc=accuracy(y[te],clf.predict(extract_dataset(X_aug)))
    results={"dataset":"SYNTHETIC emotion-like waveforms (formant/pitch/energy recipes), not recorded speech",
      "classes":EMOTIONS,"n_train":int(len(tr)),"n_test":int(len(te)),
      "feature_dim":int(F.shape[1]),
      "features":"13 MFCC mean/std + delta mean/std + energy/pitch/ZCR, from-scratch mel+DCT",
      "train_loss_first_last":[round(clf.history[0],4),round(clf.history[-1],4)],
      "test_accuracy":round(accuracy(y[te],pred),4),
      "per_class_recall":per,"confusion_matrix_rows_true":cm.tolist(),
      "chance_accuracy":0.25,"augmented_test_accuracy":round(aug_acc,4),
      "per_class_metrics":{EMOTIONS[i]:m for i,m in enumerate(per_class_metrics(y[te],pred,4))},
      "prosody_by_class_synthetic_recipes":prosody_summary(X,y,EMOTIONS)}
    pathlib.Path("results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2)); return results
if __name__=="__main__": main()
