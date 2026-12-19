"""MFCC-style features from scratch: framing, STFT magnitude,
mel filterbank, log, DCT. Plus pitch/energy summary features."""
import numpy as np

def hz_to_mel(f): return 2595*np.log10(1+f/700)
def mel_to_hz(m): return 700*(10**(m/2595)-1)

def mel_filterbank(n_filters=26, n_fft=512, sr=8000, fmin=50, fmax=4000):
    mels=np.linspace(hz_to_mel(fmin),hz_to_mel(fmax),n_filters+2)
    hz=mel_to_hz(mels); bins=np.floor((n_fft+1)*hz/sr).astype(int)
    fb=np.zeros((n_filters,n_fft//2+1))
    for i in range(n_filters):
        lo,mid,hi=bins[i],bins[i+1],bins[i+2]
        for j in range(lo,mid):
            if mid>lo: fb[i,j]=(j-lo)/(mid-lo)
        for j in range(mid,hi):
            if hi>mid: fb[i,j]=(hi-j)/(hi-mid)
    return fb

def dct_matrix(n_out=13, n_in=26):
    n=np.arange(n_in); k=np.arange(n_out)[:,None]
    M=np.cos(np.pi*k*(n+0.5)/n_in); M[0]*=np.sqrt(1/n_in); M[1:]*=np.sqrt(2/n_in)
    return M

_FB=mel_filterbank(); _DCT=dct_matrix()

def frame_signal(x, frame=400, hop=200):
    if len(x)<frame: x=np.pad(x,(0,frame-len(x)))
    n=1+(len(x)-frame)//hop
    idx=np.arange(frame)[None]+hop*np.arange(n)[:,None]
    return x[idx]*np.hamming(frame)

def mfcc(x, sr=8000, n_fft=512):
    frames=frame_signal(x)
    spec=np.abs(np.fft.rfft(frames,n=n_fft))**2/n_fft  # power spectrum
    mel_energy=spec@_FB.T
    log_mel=np.log(mel_energy+1e-10)
    return log_mel@_DCT.T  # (frames,13)

def estimate_pitch(x, sr=8000, fmin=60, fmax=400):
    """Autocorrelation pitch on the loudest 0.25s window."""
    win=int(0.25*sr); starts=range(0,max(1,len(x)-win),win//2)
    seg=max((x[s:s+win] for s in starts),key=lambda s:np.sum(s**2))
    seg=seg-seg.mean(); corr=np.correlate(seg,seg,"full")[len(seg)-1:]
    lo,hi=int(sr/fmax),int(sr/fmin)
    if hi>=len(corr) or corr[0]<=0: return 0.0
    lag=lo+int(np.argmax(corr[lo:hi]))
    return sr/lag if lag>0 else 0.0

def extract_features(x, sr=8000):
    """Mean/std of MFCCs + deltas, log-energy stats, pitch. -> (56,)"""
    m=mfcc(x,sr); delta=np.gradient(m,axis=0)
    frames=frame_signal(x); energy=np.log(np.mean(frames**2,axis=1)+1e-10)
    feats=np.concatenate([m.mean(0),m.std(0),delta.mean(0),delta.std(0),
                          [energy.mean(),energy.std(),np.log1p(estimate_pitch(x,sr)),
                           float(np.mean(np.abs(np.diff(np.sign(x)))) )]])
    return feats

def extract_dataset(X):
    return np.stack([extract_features(x) for x in X])

def spectral_centroid(x, sr=8000):
    """Energy-weighted mean frequency — a brightness proxy."""
    spec=np.abs(np.fft.rfft(x*np.hamming(len(x))))**2
    freqs=np.fft.rfftfreq(len(x),1/sr)
    return float(np.sum(freqs*spec)/max(np.sum(spec),1e-12))

def prosody_summary(X, y, class_names):
    """Per-class mean pitch / RMS energy / spectral centroid, so the
    synthetic class recipes can be inspected directly."""
    out={}
    for label,name in enumerate(class_names):
        rows=X[y==label]
        out[name]={
            "mean_pitch_hz":round(float(np.mean([estimate_pitch(r) for r in rows[:20]])),1),
            "mean_rms":round(float(np.sqrt(np.mean(rows**2))),4),
            "mean_spectral_centroid_hz":round(float(np.mean([spectral_centroid(r) for r in rows[:20]])),1)}
    return out
