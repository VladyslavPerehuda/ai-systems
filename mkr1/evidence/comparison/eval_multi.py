import json, itertools, sys, warnings
import numpy as np, librosa, mir_eval, pretty_midi
warnings.filterwarnings('ignore')
from basic_pitch.inference import predict
from basic_pitch.note_creation import model_output_to_notes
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
grid=list(itertools.product([0.5,0.6,0.7,0.8],[0.3,0.4,0.5],[11,20,30]))
res={}
for name,(fn,mk) in pieces.items():
    path=D+fn; pm=mk(); y,sr=librosa.load(path,sr=22050,mono=True)
    mo,_,_=predict(path); f=align_map(y,sr,pm)
    ref=sorted([(n.start,n.end,n.pitch) for n in pm.instruments[0].notes]); r_iv=np.array([[f(a),f(b)] for a,b,p in ref]); r_iv[:,1]=np.maximum(r_iv[:,1],r_iv[:,0]+0.05); r_p=np.array([p for a,b,p in ref])
    info=dict(n_ref=len(ref),rec_s=round(len(y)/sr,1),midi_s=round(pm.get_end_time(),1),map_end_s=round(float(f(pm.get_end_time())),1)); rows={}
    for on,fr,ml in grid:
        _,ev=model_output_to_notes(mo,onset_thresh=on,frame_thresh=fr,min_note_len=ml,melodia_trick=True)
        e_iv=np.array([[s,e] for s,e,p,a,b in ev]); e_p=np.array([p for s,e,p,a,b in ev]); e_iv[:,1]=np.maximum(e_iv[:,1],e_iv[:,0]+0.05)
        r={}
        for tol in (0.05,0.1,0.2):
            P,R,F,_=mir_eval.transcription.precision_recall_f1_overlap(r_iv,librosa.midi_to_hz(r_p),e_iv,librosa.midi_to_hz(e_p),onset_tolerance=tol,offset_ratio=None); r[str(tol)]=(round(P,3),round(R,3),round(F,3))
        from collections import Counter
        cr,ce=Counter(r_p),Counter(e_p); inter=sum(min(cr[k],ce[k]) for k in cr)
        r['n_est']=len(e_p); r['pitch_recall']=round(inter/len(r_p),3); r['pitch_prec']=round(inter/len(e_p),3); rows[f'{on}|{fr}|{ml}']=r
    res[name]=dict(info=info,rows=rows); print(name,info,flush=True)
json.dump(res,open('D:/pa/multi_results.json','w'),indent=1)
best846=max(res['BWV846 Prelude 1 (C)']['rows'].items(),key=lambda kv:kv[1]['0.1'][2])[0]
print('best params on 846:',best846)
for name,d in res.items():
    dflt=d['rows']['0.5|0.3|11']; tuned=d['rows'][best846]; bestown=max(d['rows'].items(),key=lambda kv:kv[1]['0.1'][2])
    print(f"{name}: default n_est={dflt['n_est']}/{d['info']['n_ref']} F1@100ms={dflt['0.1'][2]} (P {dflt['0.1'][0]} R {dflt['0.1'][1]}) pitchR={dflt['pitch_recall']} | tuned-on-846: n_est={tuned['n_est']} F1={tuned['0.1'][2]} (P {tuned['0.1'][0]} R {tuned['0.1'][1]}) | own-best {bestown[0]} F1={bestown[1]['0.1'][2]}")
