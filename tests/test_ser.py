import sys, pathlib, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from ser.features import mel_filterbank, mfcc, extract_features, hz_to_mel, mel_to_hz
from ser.data import synth_utterance, EMOTIONS
from ser.model import SoftmaxClassifier, confusion_matrix
class TestSER(unittest.TestCase):
    def test_mel_roundtrip(self):
        for f in [100,500,1000,4000]: self.assertAlmostEqual(mel_to_hz(hz_to_mel(f)),f,places=4)
    def test_filterbank_shape_nonnegative(self):
        fb=mel_filterbank(); self.assertEqual(fb.shape,(26,257)); self.assertTrue((fb>=0).all())
    def test_mfcc_and_feature_shapes(self):
        x=synth_utterance(np.random.default_rng(0),"happy")
        self.assertEqual(mfcc(x).shape[1],13); self.assertEqual(extract_features(x).shape,(56,))
    def test_classes_differ_in_pitch_proxy(self):
        rng=np.random.default_rng(1)
        from ser.features import estimate_pitch
        sad=np.mean([estimate_pitch(synth_utterance(rng,"sad")) for _ in range(5)])
        happy=np.mean([estimate_pitch(synth_utterance(rng,"happy")) for _ in range(5)])
        self.assertGreater(happy,sad)
    def test_softmax_learns_separable(self):
        rng=np.random.default_rng(0); X=np.vstack([rng.normal(-2,0.5,(40,4)),rng.normal(2,0.5,(40,4))])
        y=np.array([0]*40+[1]*40); clf=SoftmaxClassifier(4,2).fit(X,y,epochs=200)
        self.assertGreater(np.mean(clf.predict(X)==y),0.95)
        self.assertEqual(confusion_matrix(y,y,2).sum(),80)
if __name__=="__main__": unittest.main()
