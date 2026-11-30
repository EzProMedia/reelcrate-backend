import numpy as np
import render
import pytest


def test_one_uncertain_camera_shot_does_not_discard_other_closeups():
    observations=[(i*.25,.4,.08) for i in range(12)]
    observations.extend((i*.25,None,0.) for i in range(12,24))
    observations.extend((i*.25,.7,.08) for i in range(24,36))
    windows=render._shot_crop_windows(observations,9,.316,[3,6])
    assert [(lo,hi) for lo,hi,_ in windows]==[(0,3),(6,9)]
    assert all(t<3 for t,_ in windows[0][2])
    assert all(t>=6 for t,_ in windows[1][2])


def test_central_dj_keeps_anchor_with_comparable_side_guest(monkeypatch):
    monkeypatch.setattr(render,'_flow_face_box',lambda *args:None)
    # Multi-camera mix regression: central DJ looking down has a slightly
    # smaller detectable face than the person standing beside the decks.
    dj=np.array([298.,104.,23.,31.]);guest=np.array([426.,97.,29.,36.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),[guest,dj]) for i in range(24)]
    observations=render._track_shot(samples,640)
    assert all(abs(x-(298+23/2)/640)<.01 for _,x,_ in observations)


def test_large_edge_guest_with_separate_dj_keeps_shot_wide():
    dj=np.array([100.,100.,65.,70.]);guest=np.array([480.,80.,100.,120.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),[guest,dj]) for i in range(12)]
    for centered in [True,False]:
        assert all(x is None for _,x,_ in render._track_shot(samples,640,centered))


def test_comparable_people_that_cannot_fit_are_not_misidentified_as_dj():
    dj=np.array([105.,75.,62.,89.]);guest=np.array([352.,22.,60.,73.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),[dj,guest]) for i in range(12)]
    assert all(x is None for _,x,_ in render._track_shot(samples,640,crop_width=.316))


def test_bending_dj_does_not_hand_crop_to_smaller_guest(monkeypatch):
    monkeypatch.setattr(render,'_flow_face_box',lambda *args:None)
    dj=np.array([300.,120.,25.,32.])
    guest=np.array([315.,97.,17.,22.])
    bystander=np.array([200.,100.,15.,20.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),
              [guest,bystander] if i<4 else [dj,guest]) for i in range(12)]
    for centered in [True,False]:
        assert all(x is None for _,x,_ in render._track_shot(samples,640,centered,.316))


def test_single_subject_can_move_and_change_scale(monkeypatch):
    monkeypatch.setattr(render,'_flow_face_box',lambda *args:None)
    small=np.array([315.,97.,17.,22.]);large=np.array([300.,120.,25.,32.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),
              [small] if i<4 else [large]) for i in range(12)]
    assert all(x is not None for _,x,_ in render._track_shot(samples,640,crop_width=.316))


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


@pytest.mark.parametrize('crowd',[True,False])
def test_vertical_neighbours_do_not_steal_crowd_face_track(monkeypatch,crowd):
    monkeypatch.setattr(render,'_flow_face_box',lambda *args:None)
    face=np.array([200.,50.,35.,40.])
    lower=np.array([200.,210.,35.,40.])
    samples=[(i*.25,np.zeros((360,640),np.uint8),[face] if i<4 else [lower]) for i in range(30)]
    observations,direct=render._track_face_seed(samples,640,0,face,crowd=crowd)
    assert len(direct)==4
    assert all(x is None for t,x,_ in observations if t>=2)
