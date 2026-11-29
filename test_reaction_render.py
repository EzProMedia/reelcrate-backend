"""Render through real FFmpeg: uncertain intervals must show the selected view."""
import subprocess
import numpy as np
import render
import pytest


@pytest.mark.parametrize('mode,framing,applied',[
    ('crowd','reaction','reaction_mixed'),('transitions','crop','crop_mixed')])
def test_reaction_video_switches_back_to_wide_during_tracking_gap(tmp_path,monkeypatch,mode,framing,applied):
    monkeypatch.setattr(render,'W',108)
    monkeypatch.setattr(render,'H',192)
    monkeypatch.setattr(render,'_visualizer_filter',lambda *args:('[amain]showwaves=s=108x10:mode=line:colors=yellow:draw=full,format=rgba[wave]',10))
    monkeypatch.setattr(render,'_face_crop_plan',lambda *args,**kw: ([(0,.25),(3,.25)],{'closeup_windows':[[1,2]],'coverage':.4}))
    source=tmp_path/'source.mp4';output=tmp_path/'result.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i',
        'color=red:s=640x360:r=24000/1001:d=3,drawbox=x=320:y=0:w=320:h=360:color=blue:t=fill',
        '-f','lavfi','-i','sine=frequency=440:duration=3',
        '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',str(source)],check=True)
    clip={'selection_mode':mode,'start_sec':0,'end_sec':3,'peak_sec':1.5}
    assert render.render_clip(str(source),clip,str(output),hide_logo=True,show_caption=False,framing=framing)
    assert clip['framing_applied']==applied
    pixels=subprocess.check_output(['ffmpeg','-v','error','-i',str(output),'-an','-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(pixels,np.uint8).reshape(-1,192,108,3)
    assert len(frames)==90
    # Padding at the top proves the uncertain sections show the full wide shot.
    assert frames[15,:20].mean()<5 and frames[75,:20].mean()<5
    assert frames[45,:20,:,0].mean()>200
    # Both sides of the crowd remain visible when the face cannot be tracked.
    assert frames[15,96,20,0]>200 and frames[15,96,90,2]>200
