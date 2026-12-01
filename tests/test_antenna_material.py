import numpy as np
import pytest
from PIL import Image, ImageDraw
from phone_texture.antenna_material import ENDPOINT_EXTENSION_MAX_PX, trace_boundaries
from phone_texture import auto_material, auto_structure, lighting, lighting_review


def crossover_photo():
    h,w=500,100;x=np.arange(w);metal=np.full(w,180.)
    metal[:18]=np.linspace(45,180,18);metal[-18:]=np.linspace(180,45,18)
    a=np.full((h,w,4),255,np.uint8);a[...,:3]=metal[None,:,None]
    a[42:51,:,:3]=90;a[450:459,:,:3]=90
    # Same-sign distractors cannot replace a jointly reversed material pair.
    a[443:446,-9:,:3]=135;a[461:464,:9,:3]=135
    return Image.fromarray(a)


def test_reversed_rim_requires_both_edges_and_preserves_band_width():
    image=crossover_photo();before=np.asarray(image).copy()
    rows,_,_=auto_structure.antenna_rows(image,[40,60]);lines,proof=trace_boundaries(image,rows)
    for index,target in enumerate((41.5,50.5,449.5,458.5)):
        assert np.max(abs(lines[index]-target))<1.5
    assert min(len(b['opposite_polarity_columns']) for b in proof['bands'])>5
    assert np.max(abs((lines[3]-lines[2])-9))<1.5
    np.testing.assert_array_equal(image,before)


@pytest.mark.parametrize('width',[12,23])
def test_missing_endpoint_is_rejected_instead_of_extrapolated_from_center(width):
    a=np.array(crossover_photo());a[:,:width,:3]=80
    with pytest.raises(ValueError,match='endpoint.*evidence'):
        trace_boundaries(Image.fromarray(a),[42,51,450,459])


@pytest.mark.parametrize('width',[1,3,8])
def test_shaded_end_cap_within_bound_holds_the_last_measured_pair(width):
    # User decision 2026-11-05: a dark end cap of <= ENDPOINT_EXTENSION_MAX_PX
    # columns follows the supported curve (last measured rows held).
    a=np.array(crossover_photo());a[:,:width,:3]=80
    lines,proof=trace_boundaries(Image.fromarray(a),[42,51,450,459])
    for band in proof['bands']:
        assert band['endpoint_extended_columns']==list(range(width))
        assert band['endpoint_extension_max_px']==ENDPOINT_EXTENSION_MAX_PX
    np.testing.assert_allclose(lines[:,:width],lines[:,[width]].repeat(width,axis=1),atol=1.)
    assert abs(lines[0,0]-41.5)<1.5 and abs(lines[3,0]-458.5)<1.5


def test_old_hash_bound_but_wrong_endpoint_material_is_rejected(tmp_path):
    image=crossover_photo();p=tmp_path/'right.png';image.save(p)
    rows,signs,proof=auto_structure.antenna_rows(image,[40,60]);lines,_=trace_boundaries(image,rows)
    lines[2,-10:]-=6
    cfg={'right':dict(source_sha256=auto_material.digest(p),source_lines=lines.tolist(),antenna_indices=[0,1,2,3],source_detection=proof)}
    with pytest.raises(ValueError,match='Frozen antenna boundaries disagree'):
        auto_material.propose_job(p,'right',tmp_path/'materials',landmarks=cfg)


def test_one_translucent_edge_cannot_hide_an_unsupported_opaque_endpoint():
    a=np.array(crossover_photo());a[:,:12,:3]=80;a[448:453,:12,3]=239
    with pytest.raises(ValueError,match='endpoint.*evidence'):
        trace_boundaries(Image.fromarray(a),[42,51,450,459],bands=(1,))


def test_normal_auto_scope_rejects_a_narrow_endpoint_block(tmp_path):
    im=crossover_photo();draw=ImageDraw.Draw(im)
    for lo,hi,color in [(150,240,(178,178,178,255)),(300,390,(75,75,75,255))]:
        draw.rounded_rectangle((34,lo,66,hi),radius=16,fill=color,outline=(35,35,35,255),width=2)
    path=tmp_path/'right.png';im.save(path)
    job,_,allowed,paper=auto_material.propose_job(path,'right',tmp_path/'materials')
    scope=auto_material.lighting_scope(path,'right',job,tmp_path/'scope')
    assert job['views'][0]['antenna_boundary_bands']==[0,1]
    assert {'antenna_1_left_metal','antenna_1_right_metal'}<=set(scope['local_checks'])
    engine=lighting.engine('aluminum');result,_,_,_=engine.process_view(job['views'][0],engine.target_color(job)[0],dict(job['defaults'],color_mode=job['color_mode']))
    output=tmp_path/'fixed.png';Image.fromarray(result).save(output)
    lighting_review.measure_local(scope,path,output,allowed,paper)
    result[435:444,2:8,:3]=np.maximum(0,result[435:444,2:8,:3].astype(int)-35)
    Image.fromarray(result).save(output)
    with pytest.raises(ValueError,match='antenna_1_left_metal'):
        lighting_review.measure_local(scope,path,output,allowed,paper)


def test_localized_scuff_inside_one_third_of_antenna_recovers_true_boundary():
    """A localized bright scuff inside <=1/3 of the central strip must not break
    the windowed search guide when >=6 disjoint metal windows stay linear and
    every column still passes full-width native paired-edge verification."""
    from scipy.ndimage import gaussian_filter1d
    from phone_texture.antenna_material import _windowed_edge_guide

    h, w = 1000, 120
    a = np.full((h, w, 4), 255, np.uint8)
    a[..., :3] = [78, 96, 124]  # Deep blue anodized metal rail.
    a[85:106, :, :3] = [66, 76, 94]
    a[890:911, :, :3] = [66, 76, 94]
    # Bright scuff inside the right third of center (windows 6..8, x=71..96):
    # windows 6..7 shift up onto the scuff and window 8 gets a double crossing,
    # while the true lower boundary at y=911 still has native contrast vs metal.
    a[905:909, 71:88, :3] = [88, 102, 126]
    a[905:909, 88:96, :3] = [115, 128, 150]
    # Slight 1px droop on windows 4..5 so naive degree-2 LOO pruning would drop
    # clean windows and keep scuff outliers; linear subset search recovers [0..5].
    a[911:912, 56:71, :3] = [66, 76, 94]
    before = a.copy()

    # Directly verify _windowed_edge_guide recovers the true ~911 edge (not 905).
    x = np.arange(w)
    center = (x >= int(w * 0.2)) & (x < int(w * 0.8))
    rgb = gaussian_filter1d(a[..., :3].astype(float), 1.0, axis=0)
    guide = _windowed_edge_guide(rgb, a[..., 3], x, center, np.array([890.0, 911.0]), 1)
    assert abs(float(np.median(guide[center])) - 911.0) <= 1.5
    assert np.min(guide) > 909.5

    im = Image.fromarray(a)
    rows, _, _ = auto_structure.antenna_rows(im, [48, 72], require_full_span=True)
    lines, proof = trace_boundaries(im, rows)
    assert np.max(abs(lines[2] - 889.5)) < 2.0
    assert np.max(abs(lines[3] - 910.5)) < 2.0
    assert proof['bands'][1]['supported_columns'] >= int(w * 0.85)
    np.testing.assert_array_equal(a, before)


def test_erased_one_third_span_of_antenna_still_fails_closed():
    """When a third of the central strip is truly erased (no native edge left),
    the linear guide fallback must never bypass the opaque-gap rejection."""
    h, w = 1000, 120
    a = np.full((h, w, 4), 255, np.uint8)
    a[..., :3] = [78, 96, 124]
    a[85:106, :, :3] = [66, 76, 94]
    a[890:911, :, :3] = [66, 76, 94]
    # Completely erase 26 columns (>12% of w=120) back to plain metal.
    a[885:916, 68:94, :3] = [78, 96, 124]
    with pytest.raises(ValueError, match='Unresolved opaque antenna span|Insufficient|Metal-window|Independent metal windows'):
        trace_boundaries(Image.fromarray(a), [85, 106, 890, 911])
