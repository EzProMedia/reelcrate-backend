import numpy as np
import render


def test_crowd_prefers_visible_face_over_larger_passing_head(monkeypatch):
    monkeypatch.setattr(render,'_flow_face_box',lambda *args:None)
    samples=[]
    for i in range(40):
        faces=[np.array([400.,100.,35.,40.])]
        if i<8:
            faces.append(np.array([80.,100.,70.,80.]))
        samples.append((i*.25,np.zeros((360,640),np.uint8),faces))
    observations,windows=render._track_crowd_shot(samples,640,.316,0,10)
    assert windows and windows[0][1]>9
    assert all(.6<x<.7 for _,x,_ in observations if x is not None)


def test_reaction_uses_clear_run_but_never_interpolates_blind_gap():
    observations=[(i*.25,.5,.07) for i in range(24)]
    observations.extend((i*.25,None,0) for i in range(24,44))
    observations.extend((i*.25,.75,.07) for i in range(44,64))
    direct=[t for t,x,_ in observations if x is not None]
    windows=render._reaction_windows(observations,direct,.316,0,16)
    assert len(windows)==2
    assert windows[0][1]<6 and windows[1][0]>=11
    assert all(hi-lo>=4 for lo,hi,_ in windows)


def test_optical_flow_without_repeated_face_detections_never_qualifies():
    observations=[(i*.25,.5,.07) for i in range(40)]
    assert render._reaction_windows(observations,[0],.316,0,10)==[]


def test_vertical_neighbours_do_not_steal_crowd_face_track(monkeypatch):
    monkeypatch.setattr(render,'_flow_face_box',lambda *args:None)
    face=np.array([200.,50.,35.,40.])
    lower=np.array([200.,210.,35.,40.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),[face] if i<4 else [lower]) for i in range(30)]
    observations,direct=render._track_face_seed(samples,640,0,face,crowd=True)
    assert len(direct)==4
    assert all(x is None for t,x,_ in observations if t>=2)
