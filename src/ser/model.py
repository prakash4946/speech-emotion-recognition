"""Softmax regression trained by full-batch gradient descent (numpy)."""
import numpy as np

class SoftmaxClassifier:
    def __init__(self, n_feat, n_classes, seed=0):
        rng=np.random.default_rng(seed)
        self.W=rng.normal(0,0.01,(n_feat,n_classes)); self.b=np.zeros(n_classes)
    def fit(self,X,y,epochs=300,lr=0.3,l2=1e-4):
        self.mu=X.mean(0); self.sd=X.std(0)+1e-9; Xs=(X-self.mu)/self.sd
        n=len(y); Y=np.eye(len(np.unique(y)))[y]; self.history=[]
        for ep in range(epochs):
            logits=Xs@self.W+self.b; logits-=logits.max(1,keepdims=True)
            p=np.exp(logits); p/=p.sum(1,keepdims=True)
            grad=(p-Y)/n
            self.W-=lr*(Xs.T@grad+l2*self.W); self.b-=lr*grad.sum(0)
            if ep%50==0 or ep==epochs-1:
                self.history.append(float(-np.mean(np.log(p[np.arange(n),y]+1e-12))))
        return self
    def predict(self,X):
        Xs=(X-self.mu)/self.sd
        return np.argmax(Xs@self.W+self.b,axis=1)

def confusion_matrix(y_true,y_pred,n_classes):
    cm=np.zeros((n_classes,n_classes),int)
    for t,p in zip(y_true,y_pred): cm[t,p]+=1
    return cm
def accuracy(y_true,y_pred): return float(np.mean(np.asarray(y_true)==np.asarray(y_pred)))

def per_class_metrics(y_true, y_pred, n_classes):
    """Precision/recall/F1 per class from the confusion matrix."""
    cm=confusion_matrix(y_true,y_pred,n_classes); out=[]
    for c in range(n_classes):
        tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c,:].sum()-tp
        prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
        f1=2*prec*rec/max(prec+rec,1e-12)
        out.append({"precision":round(float(prec),4),"recall":round(float(rec),4),
                    "f1":round(float(f1),4),"support":int(cm[c].sum())})
    return out
