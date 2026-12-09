"""A central button edge must not prevent testing a real full-width strip."""
import numpy as np
import pytest
from PIL import Image
from phone_texture.auto_structure import antenna_rows


def source():
    a = np.full((700, 100, 4), 255, np.uint8)
    a[..., :3] = 180
    a[58:70, :, :3] = 140
    a[630:642, :, :3] = 140
    # A stronger, narrower central feature lies in the lower search window.
    a[585:590, 30:70, :3] = 15
    return a


def test_full_span_pair_disambiguates_stronger_button_cap():
    a = source()
    before = a.copy()
    raw, _, _ = antenna_rows(Image.fromarray(a), [40, 60])
    assert raw[2] < 600
    rows, _, proof = antenna_rows(Image.fromarray(a), [40, 60], require_full_span=True)
    assert abs(rows[2]-630) <= 1 and abs(rows[3]-642) <= 1
    assert proof['full_span_candidate_selection'][1]['rejected_candidates']
    np.testing.assert_array_equal(a, before)


def test_no_supported_alternative_still_rejects_missing_endpoint():
    a = source()
    a[:, :12, :3] = 80   # wider than the bounded end-cap extension
    with pytest.raises(ValueError, match='endpoint.*evidence'):
        antenna_rows(Image.fromarray(a), [40, 60], require_full_span=True)


def test_rear_narrow_sampling_keeps_its_independent_consensus_path():
    a = source()
    # Rear callers have a separate neighbouring-column consensus. They do not
    # claim full-frame side evidence from one narrow sample window.
    raw, _, proof = antenna_rows(Image.fromarray(a), [40, 60])
    assert raw[2] < 600
    assert 'full_span_candidate_selection' not in proof


def test_opposite_polarity_reflection_does_not_override_weak_same_polarity_antenna(monkeypatch):
    from phone_texture import antenna_material

    h, w = 1200, 80
    a = np.full((h, w, 4), 255, np.uint8)
    a[..., :3] = 105
    a[105:118, :, :3] = 80    # Band 0 dark antenna (-1, +1), width 13
    a[1080:1093, :, :3] = 80  # Band 1 real dark antenna (-1, +1), width 13
    a[1112:1126, :, :3] = 122  # Band 1 weaker bright reflection (+1, -1), width 14

    orig_trace = antenna_material.trace_boundaries

    def fake_trace(image, rows, bands=(0, 1), *, recover_center=True, **kw):
        if bands == (1,):
            lo, hi = int(rows[2]), int(rows[3])
            if abs(lo - 1080) <= 3 and abs(hi - 1093) <= 3:
                lines = np.vstack([np.full(w, float(lo)), np.full(w, float(hi))])
                return lines, dict(endpoint_shape_review_required=True,
                                   endpoint_shape_weak=[{'band': 1, 'side': 'right'}])
            if abs(lo - 1112) <= 3 and abs(hi - 1126) <= 3:
                lines = np.vstack([np.full(w, float(lo)), np.full(w, float(hi))])
                return lines, dict(endpoint_shape_review_required=False, endpoint_shape_weak=[])
            raise ValueError('Insufficient central paired antenna support')
        return orig_trace(image, rows, bands=bands, recover_center=recover_center, **kw)

    monkeypatch.setattr(antenna_material, 'trace_boundaries', fake_trace)
    rows, signs, proof = antenna_rows(Image.fromarray(a), [30, 50], expected_width=13.0, require_full_span=True)
    assert abs(rows[2] - 1080) <= 2 and abs(rows[3] - 1093) <= 2
    assert signs[:2] == signs[2:] == [-1, 1]
    sel1 = proof['full_span_candidate_selection'][1]
    assert sel1['endpoint_shape_review_required'] is True
    assert any(r['reason'] == 'opposite_polarity_deferred' for r in sel1['rejected_candidates'])


def test_overwide_traced_drift_candidate_is_rejected_even_when_seed_is_narrow(monkeypatch):
    from phone_texture import antenna_material

    h, w = 1200, 80
    a = np.full((h, w, 4), 255, np.uint8)
    a[..., :3] = 105
    a[105:118, :, :3] = 80    # Band 0 dark antenna, width 13
    a[1080:1093, :, :3] = 80  # Band 1 real dark antenna, width 13 (weak right end)
    a[1112:1129, :, :3] = 88  # Band 1 same-polarity weaker seed (17px) that drifts to 41px

    orig_trace = antenna_material.trace_boundaries

    def fake_trace(image, rows, bands=(0, 1), *, recover_center=True, **kw):
        if bands == (1,):
            lo, hi = int(rows[2]), int(rows[3])
            if abs(lo - 1080) <= 3 and abs(hi - 1093) <= 3:
                lines = np.vstack([np.full(w, float(lo)), np.full(w, float(hi))])
                return lines, dict(endpoint_shape_review_required=True,
                                   endpoint_shape_weak=[{'band': 1, 'side': 'right'}])
            if abs(lo - 1112) <= 3 and abs(hi - 1129) <= 3:
                # Simulates trace_boundaries expanding a 17px seed to 41px.
                lines = np.vstack([np.full(w, 1095.0), np.full(w, 1136.0)])
                return lines, dict(endpoint_shape_review_required=False, endpoint_shape_weak=[])
            raise ValueError('Insufficient central paired antenna support')
        return orig_trace(image, rows, bands=bands, recover_center=recover_center, **kw)

    monkeypatch.setattr(antenna_material, 'trace_boundaries', fake_trace)
    rows, _, proof = antenna_rows(Image.fromarray(a), [30, 50], expected_width=13.0, require_full_span=True)
    assert abs(rows[2] - 1080) <= 2 and abs(rows[3] - 1093) <= 2
    sel1 = proof['full_span_candidate_selection'][1]
    assert any('Traced antenna width' in r['reason'] for r in sel1['rejected_candidates'])
