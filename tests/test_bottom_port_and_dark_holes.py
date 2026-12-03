"""Rounded-rectangle port hit beside stickers; local-contrast holes on dark colours."""
import numpy as np
import pytest
from phone_texture import bottom_rectify as br
from port_source_fixture import fixture


def port_center(a):
    return br.measure(a,'ip17pro')['port'][0]


@pytest.mark.parametrize('model',['ip17pro','ip17promax'])
def test_sticker_beside_port_does_not_move_port(model):
    clean,_=fixture(model)
    labelled,_=fixture(model,label_edge=True)
    assert abs(br.measure(labelled,model)['port'][0]-br.measure(clean,model)['port'][0])<=.5
    _,proof,_,_=br.rectify(labelled,model)
    assert abs(proof['port_holdout_error_px'])<=1 and proof['hole_contrast']=='raw'


def test_sticker_over_port_end_is_rejected_not_miscorrected():
    labelled,_=fixture('ip17pro',label_occlusion=True)
    with pytest.raises(br.Rejected,match='port_independent_holdout_failed'):
        br.rectify(labelled,'ip17pro')


def dark_uneven(a):
    """Dark metal lit from one side: holes only ~20 levels darker than local metal."""
    h,w=a.shape[:2];out=a.copy();gray=a[...,0].astype(float)
    metal=np.linspace(50,130,w)[None,:].repeat(h,0)
    dark=gray<128
    value=np.where(dark,metal-20,metal+(gray-210)*.3)
    out[...,:3]=np.clip(value,0,255).astype('uint8')[...,None]
    return out


def test_dark_uneven_metal_falls_back_to_local_contrast():
    a,_=fixture('ip17pro');dark=dark_uneven(a)
    with pytest.raises(br.Rejected,match='independent_hole_consensus_failed'):
        br.measure(dark,'ip17pro')
    local=br.measure(dark,'ip17pro','local');raw=br.measure(a,'ip17pro')
    assert local['hole_contrast']=='local'
    assert np.abs(local['holes'][:,:2]-raw['holes'][:,:2]).max()<=1
    _,proof,_,_=br.rectify(dark,'ip17pro')
    assert proof['hole_contrast']=='local' and abs(proof['port_holdout_error_px'])<=1


def test_raw_contrast_success_never_uses_fallback(monkeypatch):
    a,_=fixture('ip17pro');calls=[]
    original=br.measure
    def spy(image,model,contrast='raw'):
        calls.append(contrast);return original(image,model,contrast)
    monkeypatch.setattr(br,'measure',spy)
    br.rectify(a,'ip17pro')
    assert set(calls)=={'raw'}


def test_nested_port_rim_with_sticker_keeps_concentric_centre():
    """Pro Max style: dark opening inside a lighter chamfer rim, sticker against the rim."""
    plain,_=fixture('ip17promax',inner_shift=0,outer_gray=235)
    labelled,_=fixture('ip17promax',inner_shift=0,outer_gray=235,label_edge=True)
    assert abs(br.measure(labelled,'ip17promax')['port'][0]-br.measure(plain,'ip17promax')['port'][0])<=1


def _perspective_fixture(model, scale_factor=1.04, center_x=528.0, skew=0.005, *, split_ring_screw=False, screw_shift=0.0, no_screw=False):
    from PIL import Image, ImageDraw
    p = br.PROFILES[model]
    w, h = 1030, 140
    y, x = np.mgrid[:h, :w]
    texture = (210 + 9 * np.sin(x * .17) + 6 * np.cos(y * .31)).astype('uint8')
    a = np.dstack([texture, texture, texture, np.full((h, w), 255, dtype='uint8')])
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    params = [scale_factor * (w - 1), center_x, skew]
    loc = lambda mm: float(br.project(params, mm / p['width'] - .5))
    for mm in p['holes']:
        xx = loc(mm)
        d.ellipse((round(xx - 10), 60, round(xx + 10), 80), fill='#252525')
    px = loc(p['center'])
    d.rounded_rectangle((round(px - 65), 48, round(px + 65), 92), radius=18, fill='#202020')
    if not no_screw:
        sx = loc(p['screws'][1]) + screw_shift
        if split_ring_screw:
            # Hollow dark ring with shiny center and top/bottom specular gaps
            d.ellipse((round(sx - 11), 59, round(sx + 11), 81), fill='#282828')
            d.ellipse((round(sx - 6), 64, round(sx + 6), 76), fill='#d2d2d2')
            d.rectangle((round(sx - 2), 57, round(sx + 2), 83), fill='#d2d2d2')
        else:
            d.ellipse((round(sx - 11), 59, round(sx + 11), 81), fill='#353535')
    return np.asarray(im)


def test_promax_preserves_central_perspective_scale_while_centering_port():
    a = _perspective_fixture('ip17promax', scale_factor=1.04, center_x=528.0, skew=0.004)
    out, proof, mx, _ = br.rectify(a, 'ip17promax')
    assert proof['action'] == 'corrected_needs_visual_review'
    assert proof['preserve_source_scale'] is True
    assert abs(proof['target_central_scale_px'] / (a.shape[1] - 1) - 1.04) < 0.004
    assert abs(proof['final_port_center_error_px']) <= 1.0
    # Sticker column at u=0.40 should move by nearly the same translation as the
    # port center rather than being pulled ~4 px inward by 4% scale compression.
    c_mid = a.shape[1] // 2
    c_stk = int(round(0.40 * (a.shape[1] - 1)))
    shift_mid = c_mid - float(mx[0, c_mid])
    shift_stk = c_stk - float(mx[0, c_stk])
    assert abs(shift_stk - shift_mid) < 1.0
    assert abs(proof['port_width_change_fraction']) < 0.03
    # ip17pro retains its existing orthogonal target behavior.
    _, pro_proof, _, _ = br.rectify(_perspective_fixture('ip17pro', scale_factor=1.04, center_x=528.0, skew=0.004), 'ip17pro')
    assert pro_proof['preserve_source_scale'] is False


def test_dark_split_ring_screw_recovered_while_missing_or_shifted_still_rejected():
    dark_split = dark_uneven(_perspective_fixture('ip17promax', scale_factor=1.04, center_x=526.0, skew=0.0, split_ring_screw=True))
    out, proof, _, _ = br.rectify(dark_split, 'ip17promax')
    assert proof['hole_contrast'] == 'local'
    assert proof['screw_measurement'] == 'local_closed_ring'
    assert abs(proof['screw_holdout_errors_px'][0]) <= 2.0
    assert abs(proof['final_port_center_error_px']) <= 1.5

    dark_missing = dark_uneven(_perspective_fixture('ip17promax', scale_factor=1.04, center_x=526.0, skew=0.0, no_screw=True))
    with pytest.raises(br.Rejected, match='independent_screw_missing_or_ambiguous'):
        br.rectify(dark_missing, 'ip17promax')

    dark_shifted = dark_uneven(_perspective_fixture('ip17promax', scale_factor=1.04, center_x=526.0, skew=0.0, split_ring_screw=True, screw_shift=9.0))
    with pytest.raises(br.Rejected, match='screw_independent_holdout_failed'):
        br.rectify(dark_shifted, 'ip17promax')
