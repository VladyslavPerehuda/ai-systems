import json, sys, time, warnings
import numpy as np, librosa, mir_eval, pretty_midi
warnings.filterwarnings('ignore')
from collections import Counter
from piano_transcription_inference import PianoTranscription, sample_rate, load_audio
from music21 import corpus
D='D:/pa/data/'
def pm_music21():
    s=corpus.parse('bach/bwv846'); pm=pretty_midi.PrettyMIDI(initial_tempo=60); inst=pretty_midi.Instrument(0)
    for n in s.recurse().notes:
        for x in (n.notes if n.isChord else [n]):
            o=float(n.getOffsetInHierarchy(s)); d=float(n.duration.quarterLength); inst.notes.append(pretty_midi.Note(90,x.pitch.midi,o,o+max(d,0.05)))
    pm.instruments.append(inst); return pm
def pm_midi(path):
    pm=pretty_midi.PrettyMIDI(path); inst=pretty_midi.Instrument(0)
    for i in pm.instruments:
        if not i.is_drum: inst.notes.extend(i.notes)
    out=pretty_midi.PrettyMIDI(); out.instruments.append(inst); return out
def align_map(y,sr,pm,hop=512):
    syn=pm.synthesize(fs=sr).astype(np.float32)
    c1=librosa.feature.chroma_cqt(y=syn,sr=sr,hop_length=hop); c2=librosa.feature.chroma_cqt(y=y,sr=sr,hop_length=hop)
    _,wp=librosa.sequence.dtw(X=c1,Y=c2,metric='cosine'); wp=wp[::-1]; ts=wp[:,0]*hop/sr; tr=wp[:,1]*hop/sr
    u,idx=np.unique(ts,return_inverse=True); m=np.bincount(idx,weights=tr)/np.bincount(idx)
    return lambda t: np.interp(t,u,m)
pieces={'BWV846 Prelude 1 (C)':('p01_bwv846.ogg',pm_music21),'BWV860 Prelude 15 (G)':('p15_bwv860.ogg',lambda:pm_midi(D+'p15_bwv860.mid')),'BWV861 Prelude 16 (g)':('p16_bwv861.ogg',lambda:pm_midi(D+'p16_bwv861.mid'))}
tr=PianoTranscription(device='cpu',checkpoint_path='D:/pa/models/note_F1=0.9677_pedal_F1=0.9186.pth')
res={}
for name,(fn,mk) in pieces.items():
    path=D+fn; pm=mk(); y22,_=librosa.load(path,sr=22050,mono=True)
    audio,_=librosa.load(path,sr=sample_rate,mono=True); t0=time.time(); out=tr.transcribe(audio,None); dt=time.time()-t0
    ev=out['est_note_events']; e_iv=np.array([[e['onset_time'],max(e['offset_time'],e['onset_time']+0.05)] for e in ev]); e_p=np.array([e['midi_note'] for e in ev])
    f=align_map(y22,22050,pm); ref=sorted([(n.start,n.end,n.pitch) for n in pm.instruments[0].notes])
    r_iv=np.array([[f(a),f(b)] for a,b,p in ref]); r_iv[:,1]=np.maximum(r_iv[:,1],r_iv[:,0]+0.05); r_p=np.array([p for a,b,p in ref])
    r={'n_ref':len(ref),'n_est':len(e_p),'seconds':round(dt,1),'audio_s':round(len(audio)/sample_rate,1)}
    for tol in (0.05,0.1,0.2):
        P,R,F,_=mir_eval.transcription.precision_recall_f1_overlap(r_iv,librosa.midi_to_hz(r_p),e_iv,librosa.midi_to_hz(e_p),onset_tolerance=tol,offset_ratio=None); r[str(tol)]=(round(P,3),round(R,3),round(F,3))
    cr,ce=Counter(r_p),Counter(e_p); inter=sum(min(cr[k],ce[k]) for k in cr); r['pitch_recall']=round(inter/len(r_p),3); r['pitch_prec']=round(inter/len(e_p),3)
    res[name]=r; print(name,r,flush=True)
json.dump(res,open('D:/pa/bytedance_results.json','w'),indent=1)
bp=json.load(open('D:/pa/multi_results.json'))
print('\ncomparison F1@100ms  (BasicPitch default | ByteDance):')
for k,r in res.items(): print(f"  {k}: {bp[k]['rows']['0.5|0.3|11']['0.1'][2]} | {r['0.1'][2]}   n_est {bp[k]['rows']['0.5|0.3|11']['n_est']} vs {r['n_est']} (ref {r['n_ref']})")
