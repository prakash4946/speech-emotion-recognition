"""Synthetic emotion-like waveforms — NOT recorded speech.

Each class is defined by pitch range/contour, energy envelope, formant
emphasis and noise level, so MFCC-style features have real (but
synthetic) structure to separate. 1s at 8kHz.
"""
import numpy as np
EMOTIONS=["neutral","happy","sad","angry"]
# base_f0, f0_slope, vibrato_hz, energy, formants(Hz), noise
PARAMS={
 "neutral":(120, 0.0, 4, 0.45,(500,1500),0.010),
 "happy":  (210, 60.0,6, 0.65,(700,2200),0.012),
 "sad":    (95, -25.0,3, 0.28,(400,1100),0.008),
 "angry":  (165, 20.0, 9, 0.95,(600,1800),0.045),
}
SR=8000

def synth_utterance(rng, emotion, sr=SR, dur=1.0):
    f0,slope,vib,energy,formants,noise=PARAMS[emotion]
    f0*=rng.uniform(0.9,1.1); energy*=rng.uniform(0.85,1.15)
    t=np.arange(int(sr*dur))/sr
    inst_f0=f0+slope*t+6*np.sin(2*np.pi*vib*t)
    phase=2*np.pi*np.cumsum(inst_f0)/sr
    # harmonic source with formant weighting
    sig=np.zeros_like(t)
    for h in range(1,16):
        freq=f0*h
        gain=sum(np.exp(-0.5*((freq-f)/350)**2) for f in formants)+0.15
        sig+=gain/h*np.sin(h*phase+rng.uniform(0,0.3))
    envelope=np.sin(np.pi*t/dur)**1.5  # attack/decay
    if emotion=="angry": envelope=np.clip(envelope*1.6,0,1)
    sig=sig*envelope*energy
    sig+=rng.normal(0,noise,len(t))
    return (sig/np.max(np.abs(sig)+1e-9)*0.9).astype(float)

def make_dataset(n_per_class=90, seed=0):
    rng=np.random.default_rng(seed); X=[]; y=[]
    for label,emo in enumerate(EMOTIONS):
        for _ in range(n_per_class):
            X.append(synth_utterance(rng,emo)); y.append(label)
    return np.array(X),np.array(y)

def augment_waveform(x, rng, gain_range=(0.8,1.2), noise_sd=0.01, shift=400):
    """Simple waveform augmentation: gain, additive noise, time shift.
    Used to check classifier robustness, not in main training."""
    y=x*rng.uniform(*gain_range)
    y=y+rng.normal(0,noise_sd,len(y))
    s=int(rng.integers(-shift,shift+1))
    y=np.roll(y,s)
    if s>0: y[:s]=0
    if s<0: y[s:]=0
    return np.clip(y,-1,1)
