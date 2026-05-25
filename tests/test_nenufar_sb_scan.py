"""
Tests for nenufar_sb_scan.py

No real NenuFAR data required. All tests use either:
- directory name strings (for pick_closest_calibrator / split_casa_candidates_relative_to_sun)
- tmp_path + monkeypatched _ms_center_freq_mhz (for scan_sb_freq)

Unit tests:     specific hand-picked scenarios
Hypothesis:     property-based — thousands of auto-generated inputs, grouped at the
                bottom of this file under TestSplit* / TestPickClosest*Hypothesis

Run: pytest tests/test_nenufar_sb_scan.py -v
"""
import json
import pytest
from pathlib import Path
from icontract import ViolationError

from nenufar_sb_scan import (
    pick_closest_calibrator,
    split_casa_candidates_relative_to_sun,
    scan_sb_freq,
)

# ---------------------------------------------------------------------------
# Shared path constants
# Path format: YYYYMMDD_HHMMSS_YYYYMMDD_HHMMSS_<TYPE>
# split("_")[1] = start HHMMSS (as int)
# split("_")[3] = end   HHMMSS (as int)
# ---------------------------------------------------------------------------
SUN   = "/data/20240310_120000_20240310_160000_SUN_TRACKING"
PRE1  = "/data/20240310_110000_20240310_115000_CAS_A_TRACKING"   # ends 11:50 — 10 min before sun
PRE2  = "/data/20240310_060000_20240310_070000_CAS_A_TRACKING"   # ends 07:00 — 5h before sun
POST1 = "/data/20240310_161000_20240310_200000_CAS_A_TRACKING"   # starts 16:10 — after sun
POST2 = "/data/20240310_120100_20240310_140000_CAS_A_TRACKING"   # starts 1 min after sun start
BAD   = "/data/unparseable_directory_name"


# ===========================================================================
# pick_closest_calibrator
# ===========================================================================

class TestPickClosestCalibrator:
    def test_picks_pre_over_post(self):
        result = pick_closest_calibrator(SUN, [PRE1, POST1])
        assert result == PRE1

    def test_falls_back_to_post_when_no_pre(self):
        result = pick_closest_calibrator(SUN, [POST1])
        assert result == POST1

    def test_picks_closer_of_two_pre_candidates(self):
        # PRE1 ends at 11:50 (10 min gap), PRE2 ends at 07:00 (5h gap) — PRE1 is closer
        result = pick_closest_calibrator(SUN, [PRE1, PRE2])
        assert result == PRE1

    def test_pre_always_beats_post_regardless_of_distance(self):
        # PRE1 ends 10 min before sun; POST2 starts 1 min after sun start.
        # POST2 is much closer in absolute time, but the strategy always prefers before-sun.
        result = pick_closest_calibrator(SUN, [PRE1, POST2])
        assert result == PRE1

    def test_unparseable_name_returned_as_only_candidate(self):
        result = pick_closest_calibrator(SUN, [BAD])
        assert result == BAD

    def test_unparseable_name_loses_to_valid_candidate(self):
        # Valid pre-sun candidate should beat an unparseable one
        result = pick_closest_calibrator(SUN, [BAD, PRE1])
        assert result == PRE1

    def test_result_is_always_one_of_the_inputs(self):
        candidates = [PRE1, PRE2, POST1, POST2, BAD]
        result = pick_closest_calibrator(SUN, candidates)
        assert result in candidates

    def test_single_valid_candidate_is_returned(self):
        result = pick_closest_calibrator(SUN, [PRE1])
        assert result == PRE1

    def test_picks_closest_post_when_multiple_post(self):
        # POST2 starts at 12:01 (1 min after sun), POST1 starts at 16:10 — POST2 is closer
        result = pick_closest_calibrator(SUN, [POST1, POST2])
        assert result == POST2


# ===========================================================================
# split_casa_candidates_relative_to_sun
# ===========================================================================

class TestSplitCasaCandidatesRelativeToSun:
    def test_basic_pre_and_post_split(self):
        before, after = split_casa_candidates_relative_to_sun(SUN, [PRE1, POST1])
        assert PRE1 in before
        assert POST1 in after

    def test_no_candidates_dropped(self):
        candidates = [PRE1, PRE2, POST1, POST2, BAD]
        before, after = split_casa_candidates_relative_to_sun(SUN, candidates)
        assert len(before) + len(after) == len(candidates)

    def test_unparseable_name_goes_to_after(self):
        before, after = split_casa_candidates_relative_to_sun(SUN, [BAD])
        assert BAD in after
        assert len(before) == 0

    def test_boundary_casa_end_equals_sun_start_goes_to_before(self):
        # CasA ends exactly when Sun starts: t2 == sun_start → inclusive, so "before"
        sun   = "/data/20240310_120000_20240310_160000_SUN_TRACKING"
        edge  = "/data/20240310_060000_20240310_120000_CAS_A_TRACKING"  # t2 == 120000
        before, after = split_casa_candidates_relative_to_sun(sun, [edge])
        assert edge in before
        assert len(after) == 0

    def test_empty_input_returns_two_empty_lists(self):
        before, after = split_casa_candidates_relative_to_sun(SUN, [])
        assert before == []
        assert after == []

    def test_all_pre_candidates(self):
        before, after = split_casa_candidates_relative_to_sun(SUN, [PRE1, PRE2])
        assert len(before) == 2
        assert len(after) == 0

    def test_all_post_candidates(self):
        before, after = split_casa_candidates_relative_to_sun(SUN, [POST1, POST2])
        assert len(before) == 0
        assert len(after) == 2

    def test_output_lists_are_sorted(self):
        candidates = [POST1, PRE1, PRE2, POST2]
        before, after = split_casa_candidates_relative_to_sun(SUN, candidates)
        assert before == sorted(before)
        assert after == sorted(after)


# ===========================================================================
# scan_sb_freq
# ===========================================================================

@pytest.fixture()
def patch_casacore(monkeypatch):
    """Replace _get_table and _ms_center_freq_mhz so no casacore installation is needed."""
    import nenufar_sb_scan

    monkeypatch.setattr(nenufar_sb_scan, "_get_table", lambda: (object(), "mock"))

    def _fake_freq(ms_path, table):
        name = Path(ms_path).name
        # encode frequency in the SB name: SB<freq>.MS where freq is in MHz * 10
        # e.g. SB750.MS → 75.0 MHz, SB820.MS → 82.0 MHz
        num = int(Path(name).stem[2:])
        return num / 10.0

    monkeypatch.setattr(nenufar_sb_scan, "_ms_center_freq_mhz", _fake_freq)


class TestScanSbFreq:
    def test_filters_by_frequency_range(self, tmp_path, patch_casacore):
        (tmp_path / "SB750.MS").mkdir()   # 75.0 MHz — inside (70, 80)
        (tmp_path / "SB820.MS").mkdir()   # 82.0 MHz — outside
        workdir = tmp_path / "work"

        df, meta = scan_sb_freq(tmp_path, workdir, freq_range_mhz=(70.0, 80.0))

        assert meta.n_total == 2
        assert meta.n_ok == 2
        assert meta.n_bad == 0
        assert len(df) == 1
        assert df.iloc[0]["sb"] == "SB750.MS"

    def test_freq_range_none_selects_all(self, tmp_path, patch_casacore):
        (tmp_path / "SB750.MS").mkdir()
        (tmp_path / "SB820.MS").mkdir()
        workdir = tmp_path / "work"

        df, meta = scan_sb_freq(tmp_path, workdir, freq_range_mhz=None)

        assert len(df) == 2

    def test_writes_csv_and_json(self, tmp_path, patch_casacore):
        (tmp_path / "SB750.MS").mkdir()
        workdir = tmp_path / "work"

        scan_sb_freq(tmp_path, workdir, freq_range_mhz=(70.0, 80.0))

        assert (workdir / "sb_freq_table_all.csv").exists()
        assert (workdir / "selected_sb_list.json").exists()

    def test_json_contains_selected_sb(self, tmp_path, patch_casacore):
        (tmp_path / "SB750.MS").mkdir()
        workdir = tmp_path / "work"

        scan_sb_freq(tmp_path, workdir, freq_range_mhz=(70.0, 80.0))

        payload = json.loads((workdir / "selected_sb_list.json").read_text())
        assert "SB750.MS" in payload["selected_sb"]
        assert payload["freq_range_mhz"] == [70.0, 80.0]

    def test_handles_read_error_crashes_on_empty_dataframe(self, tmp_path, monkeypatch):
        # When all MS reads fail the DataFrame has no columns, causing KeyError on
        # "ctr_mhz". iContract cannot guard against a mid-function read failure;
        # this test documents the current behaviour so any future fix is intentional.
        import nenufar_sb_scan

        def _raise(ms, table):
            raise RuntimeError("casacore read error")

        monkeypatch.setattr(nenufar_sb_scan, "_get_table", lambda: (object(), "mock"))
        monkeypatch.setattr(nenufar_sb_scan, "_ms_center_freq_mhz", _raise)

        (tmp_path / "SB750.MS").mkdir()
        workdir = tmp_path / "work"

        with pytest.raises(KeyError):
            scan_sb_freq(tmp_path, workdir, freq_range_mhz=(70.0, 80.0))

    def test_empty_directory_raises_violation(self, tmp_path, patch_casacore):
        # iContract @require catches this before any pandas code runs.
        workdir = tmp_path / "work"

        with pytest.raises(ViolationError, match="at least one matching MS file"):
            scan_sb_freq(tmp_path, workdir, freq_range_mhz=(70.0, 80.0))

    def test_result_sorted_by_frequency(self, tmp_path, patch_casacore):
        # SB numbers encode MHz*10; create them out of order
        (tmp_path / "SB790.MS").mkdir()   # 79.0 MHz
        (tmp_path / "SB720.MS").mkdir()   # 72.0 MHz
        (tmp_path / "SB750.MS").mkdir()   # 75.0 MHz
        workdir = tmp_path / "work"

        df, _ = scan_sb_freq(tmp_path, workdir, freq_range_mhz=(70.0, 80.0))

        freqs = df["ctr_mhz"].tolist()
        assert freqs == sorted(freqs)


# ===========================================================================
# icontract-hypothesis tests
#
# These verify *properties* that must hold for ALL valid inputs, not just
# hand-picked examples.  Hypothesis auto-generates thousands of inputs and
# shrinks any failure to the minimal counterexample.
#
# Two properties per function are tested:
#   split_casa_candidates_relative_to_sun:
#     P1 — no candidate is ever dropped (before + after == input)
#     P2 — before and after are disjoint (nothing appears in both)
#   pick_closest_calibrator:
#     P1 — result is always one of the input candidates (never invented)
#     P2 — if any pre-sun candidate exists, result ends before sun starts
# ===========================================================================
from hypothesis import given, settings
import hypothesis.strategies as st

# ---------------------------------------------------------------------------
# Shared strategies
# ---------------------------------------------------------------------------

# Valid HHMMSS string: hours 00-23, minutes/seconds 00-59.
# Constrained to real observation-time values (not arbitrary \d{6}) because
# pick_closest_calibrator uses a fixed penalty of 10^6 that only guarantees
# "pre beats post" when time values are in the valid HHMMSS range (max 235959).
_HHMMSS = st.builds(
    lambda h, m, s: f"{h:02d}{m:02d}{s:02d}",
    h=st.integers(0, 23),
    m=st.integers(0, 59),
    s=st.integers(0, 59),
)

# A well-formed CAS_A_TRACKING directory name with valid HHMMSS times
_CASA_DIR = st.builds(
    lambda t1, t2: f"/data/20240310_{t1}_20240310_{t2}_CAS_A_TRACKING",
    t1=_HHMMSS,
    t2=_HHMMSS,
)

# A well-formed SUN_TRACKING directory name with valid HHMMSS times
_SUN_DIR = st.builds(
    lambda t1, t2: f"/data/20240310_{t1}_20240310_{t2}_SUN_TRACKING",
    t1=_HHMMSS,
    t2=_HHMMSS,
)

# Mix of valid CAS_A names and deliberately malformed strings
_MIXED_DIR = st.one_of(_CASA_DIR, st.text(min_size=1, max_size=40))


# ---------------------------------------------------------------------------
# split_casa_candidates_relative_to_sun
# ---------------------------------------------------------------------------

class TestSplitCasaHypothesis:
    @given(
        sun=_SUN_DIR,
        casa_dirs=st.lists(_MIXED_DIR, min_size=0, max_size=20),
    )
    def test_no_candidate_is_dropped(self, sun, casa_dirs):
        """P1: every input appears in exactly one of before/after."""
        before, after = split_casa_candidates_relative_to_sun(sun, casa_dirs)
        assert len(before) + len(after) == len(casa_dirs)

    @given(
        sun=_SUN_DIR,
        casa_dirs=st.lists(_MIXED_DIR, min_size=0, max_size=20),
    )
    def test_before_and_after_are_disjoint(self, sun, casa_dirs):
        """P2: no candidate can appear in both lists."""
        before, after = split_casa_candidates_relative_to_sun(sun, casa_dirs)
        assert set(before).isdisjoint(set(after))


# ---------------------------------------------------------------------------
# pick_closest_calibrator
# ---------------------------------------------------------------------------

class TestPickClosestCalibratorHypothesis:
    @given(
        sun=_SUN_DIR,
        casa_dirs=st.lists(_CASA_DIR, min_size=1, max_size=10),
    )
    def test_result_is_always_a_known_candidate(self, sun, casa_dirs):
        """P1: result is never an invented path — always one of the inputs."""
        result = pick_closest_calibrator(sun, casa_dirs)
        assert result in casa_dirs

    @given(
        sun=_SUN_DIR,
        casa_dirs=st.lists(_CASA_DIR, min_size=1, max_size=10),
    )
    def test_pre_always_beats_post(self, sun, casa_dirs):
        """P2: when any pre-sun candidate exists, the result always ends before sun starts."""
        sun_start = int(Path(sun).name.split("_")[1])
        result = pick_closest_calibrator(sun, casa_dirs)
        result_end = int(Path(result).name.split("_")[3])
        has_pre = any(int(Path(c).name.split("_")[3]) <= sun_start for c in casa_dirs)
        if has_pre:
            assert result_end <= sun_start
