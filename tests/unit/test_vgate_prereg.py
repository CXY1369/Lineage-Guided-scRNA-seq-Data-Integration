"""Test the approved phase-0 V-gate preregistration implementation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lgi.vgate_prereg as prereg
from lgi import simstudy, vgates
from lgi.simstudy import CONFIGS, PAIR_COLUMNS, REPLICATE_COLUMNS, Scenario, summarize
from lgi.tables import write_tsv


def test_constants_match_the_approved_preregistration() -> None:
    """Check the frozen sets, indices, and seeds (K1)."""
    assert prereg.SMOKE_SEED == 20261111
    assert isinstance(prereg.STUDY_SEED, int)
    assert prereg.STUDY_SEED != prereg.SMOKE_SEED
    assert prereg.N_REP == 60
    assert prereg.N_BOOT == 100
    assert prereg.MIN_BOOT_OK == 50
    assert prereg.N_DRAWS == 2000
    assert prereg.SET_M == {
        "nominal": 0,
        "tintori_like": 27,
        "cole_counts_L47": 30,
        "cole_counts_L70": 31,
        "cole_counts_L110": 32,
    }
    assert prereg.SET_THETA == {
        "theta_0": 4,
        "theta_10": 5,
        "cole_counts_L70_theta10": 33,
    }
    assert prereg.SET_C == {"swap_0.5": 20, "shuffle": 21}
    assert prereg.SET_P == {
        "prior_shift_0.1": 23,
        "prior_width_0.5": 24,
        "prior_width_2": 25,
        "prior_speed_true": 26,
    }
    assert prereg.SET_B == {
        "L_half": 1,
        "L_double": 2,
        "L_200": 3,
        "theta_60": 6,
        "units_3": 7,
        "units_10": 8,
        "units_20": 9,
        "curv_0": 10,
        "curv_0.5": 11,
        "window_0.1": 12,
        "window_0.6": 13,
        "drop_0.2": 14,
        "nonprop": 15,
        "counts": 16,
        "counts_sigma_0.5": 17,
        "counts_zi_0.2": 18,
        "state_bias": 19,
        "contaminate_0.2": 22,
        "stress_counts_drop_curv": 28,
        "stress_units3_contaminate": 29,
    }
    assert prereg.VARIANT_CONFIG == {"within": 8, "next_generation": 10}
    assert prereg.V5_CONFIGS == {
        ("within", "euclid"): 20,
        ("next_generation", "euclid"): 21,
        ("within", "zscore"): 22,
        ("next_generation", "zscore"): 23,
    }
    assert prereg.SINGLE_CONFIGS_M == (0, 4, 8, 10, 20, 21, 22, 23)
    assert prereg.SINGLE_CONFIGS == (8, 10, 20, 21, 22, 23)
    assert prereg.PAIR_CONFIGS == (8, 10)
    assert prereg.FULL_CONFIGS == (0, 4)
    assert prereg.PLATFORMS == {
        "P47": (None, "cole_counts_L47"),
        "P70": (70.0, "cole_counts_L70"),
        "P110": (110.0, "cole_counts_L110"),
    }
    assert prereg.OFFSETS == (0.0, 0.10, 0.20, 0.25)
    assert prereg.INFO_MIN == 0.3
    assert prereg.COVER_MIN == (9, 10)
    assert prereg.BIAS_MARGIN == 0.10
    assert prereg.V5_MAX == 0.20
    assert prereg.NEAR == 0.05
    assert prereg.FAR == 0.25
    assert prereg.RATE_NEAR_MIN == (9, 10)
    assert prereg.RATE_FAR_MAX == (1, 5)
    assert prereg.ROW_FLOOR == 20
    assert prereg.SCALE_RATIO_FLAG == 2.0
    assert prereg.DELTA_BINS == (0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, np.inf)
    all_indices = (
        set(prereg.SET_M.values())
        | set(prereg.SET_THETA.values())
        | set(prereg.SET_C.values())
        | set(prereg.SET_P.values())
        | set(prereg.SET_B.values())
    )
    assert all_indices == set(range(34))
    assert prereg.PAIR_INDEX == {
        (platform, offset): 34 + platform_index * 4 + offset_index
        for platform_index, platform in enumerate(prereg.PLATFORMS)
        for offset_index, offset in enumerate(prereg.OFFSETS)
    }


def test_gate_state_prioritizes_failures() -> None:
    """Check the three verdict-state combinations and validation (K2)."""
    assert prereg.gate_state(("pass", "insufficient", "fail")) == "fail"
    assert prereg.gate_state(("pass", "insufficient")) == "insufficient"
    assert prereg.gate_state(("pass",)) == "pass"
    with pytest.raises(ValueError):
        prereg.gate_state(())
    with pytest.raises(ValueError):
        prereg.gate_state(("x",))


def test_finite_information_matches_the_preregistered_bound() -> None:
    """Check information pass/fail/insufficient values (K3)."""

    def frame(values: list[float], truth: list[float]) -> pd.DataFrame:
        """Build the minimum information table."""
        return pd.DataFrame({"estimate": values, "truth_pop": truth})

    finite = prereg._finite_info(frame([0, 1, 3, 2], [0, 1, 2, 3]))
    assert finite[0] == 4
    assert np.isfinite(finite[2])
    constant = prereg._finite_info(frame([0, 1, 2], [1, 1, 1]))
    assert np.isnan(constant[2])
    incomplete = prereg._finite_info(frame([0, 1, np.nan], [0, 1, 2]))
    assert incomplete[0] == 2
    assert np.isnan(incomplete[2])
    rows = pd.DataFrame(
        [_row("nominal", replicate, 8, "s") for replicate in range(3)],
    )
    result = prereg.evaluate(
        rows,
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(
            [
                {
                    "scenario": "nominal",
                    "variant": "within",
                    "metric": "noise_shrink",
                    "space": "fixed4",
                    "target": "s",
                    "info_lower_pop": np.nan,
                }
            ]
        ),
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    information = (
        result["rules"]
        .loc[
            (result["rules"]["gate"] == "V1")
            & (result["rules"]["rule"] == "information")
            & (result["rules"]["unit"] == "nominal")
            & (result["rules"]["variant"] == "within")
        ]
        .iloc[0]
    )
    assert information["state"] == "fail"

    def evaluate_information(bound: float, *, missing: bool = False) -> pd.Series:
        """Evaluate one information row with a controlled finite-row count."""
        rows = []
        for replicate in range(60):
            estimate = float(replicate + 0.01)
            if replicate == 0:
                estimate = 1.01
            elif replicate == 1:
                estimate = 0.01
            rows.append(
                _row(
                    "nominal",
                    replicate,
                    8,
                    "s",
                    estimate=estimate,
                )
            )
        if missing:
            rows.pop()
        summary = pd.DataFrame(
            [
                {
                    "scenario": "nominal",
                    "variant": "within",
                    "metric": "noise_shrink",
                    "space": "fixed4",
                    "target": "s",
                    "info_lower_pop": bound,
                }
            ]
        )
        result = prereg.evaluate(
            pd.DataFrame(rows, columns=REPLICATE_COLUMNS),
            pd.DataFrame(columns=PAIR_COLUMNS),
            summary,
            n_rep=60,
            seed=7,
            make_rng=np.random.default_rng,
        )
        return (
            result["rules"]
            .loc[
                (result["rules"]["gate"] == "V1")
                & (result["rules"]["rule"] == "information")
                & (result["rules"]["unit"] == "nominal")
                & (result["rules"]["variant"] == "within")
            ]
            .iloc[0]
        )

    assert evaluate_information(0.31)["state"] == "pass"
    assert evaluate_information(0.30)["state"] == "fail"
    assert evaluate_information(np.nan)["state"] == "fail"
    incomplete_information = evaluate_information(0.5, missing=True)
    assert incomplete_information["state"] == "insufficient"
    assert incomplete_information["descriptive"]
    assert np.isfinite(incomplete_information["value"])
    two_rows = pd.DataFrame(
        [_row("nominal", replicate, 8, "s") for replicate in range(2)],
        columns=REPLICATE_COLUMNS,
    )
    two_result = prereg.evaluate(
        two_rows,
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(
            [
                {
                    "scenario": "nominal",
                    "variant": "within",
                    "metric": "noise_shrink",
                    "space": "fixed4",
                    "target": "s",
                    "info_lower_pop": np.nan,
                }
            ]
        ),
        n_rep=60,
        seed=7,
        make_rng=np.random.default_rng,
    )
    two_information = (
        two_result["rules"]
        .loc[
            (two_result["rules"]["gate"] == "V1")
            & (two_result["rules"]["rule"] == "information")
            & (two_result["rules"]["unit"] == "nominal")
            & (two_result["rules"]["variant"] == "within")
        ]
        .iloc[0]
    )
    assert two_information["n_available"] == 2
    assert np.isnan(two_information["value"])
    assert not two_information["descriptive"]


def _scenario(name: str, *, counts_base: str = "normal") -> Scenario:
    """Build a small valid scenario for study-plan tests."""
    return Scenario(
        name=name,
        n_genes=20,
        segment_length=30.0,
        divergence_deg=30.0,
        curvature=0.0,
        n_units=4,
        window_width=0.3,
        drop_prob=0.0,
        platform="counts" if counts_base == "cole" else "gaussian",
        affine_log_sd=0.7,
        counts_sigma=0.2,
        depth_median=50000.0,
        depth_log_sd=0.5,
        dispersion=0.1,
        zero_inflation=0.0,
        bias_magnitude=0.0,
        bias_gene_fraction=0.0,
        corruption="none",
        corruption_prob=0.0,
        prior_shift=0.0,
        prior_width_scale=1.0,
        prior_speed_ratio=1.0,
        window_centre_spread=0.0,
        counts_base=counts_base,
        boot_method="pooled_sd",
        min_boot_ok=2,
        s_interval="tau_only",
    )


def _study_scenarios() -> list[Scenario]:
    """Build the 34 named scenarios needed by ``study_plan``."""
    names = [
        "nominal",
        "L_half",
        "L_double",
        "L_200",
        "theta_0",
        "theta_10",
        "theta_60",
        "units_3",
        "units_10",
        "units_20",
        "curv_0",
        "curv_0.5",
        "window_0.1",
        "window_0.6",
        "drop_0.2",
        "nonprop",
        "counts",
        "counts_sigma_0.5",
        "counts_zi_0.2",
        "state_bias",
        "swap_0.5",
        "shuffle",
        "contaminate_0.2",
        "prior_shift_0.1",
        "prior_width_0.5",
        "prior_width_2",
        "prior_speed_true",
        "tintori_like",
        "stress_counts_drop_curv",
        "stress_units3_contaminate",
        "cole_counts_L47",
        "cole_counts_L70",
        "cole_counts_L110",
        "cole_counts_L70_theta10",
    ]
    scenarios = []
    for index, name in enumerate(names):
        scenario = _scenario(name, counts_base="cole" if index >= 30 else "normal")
        if name == "cole_counts_L70":
            scenario = replace(scenario, segment_length=70.0)
        elif name == "cole_counts_L110":
            scenario = replace(scenario, segment_length=110.0)
        scenarios.append(scenario)
    return scenarios


def test_study_plan_assigns_streams_configs_and_cole_bases() -> None:
    """Check the complete 55-run plan and Cole-base routing (K14)."""
    cole = np.arange(20, dtype=np.float64)
    plan = prereg.study_plan(_study_scenarios(), cole)
    assert len(plan) == 55
    singles = [item for item in plan if item.kind == "single"]
    assert len(singles) == 34
    assert [item.index for item in singles] == list(range(34))
    assert all(item.stream_index == 0 for item in singles if item.index in prereg.SET_P.values())
    assert all(
        item.stream_index == item.index
        for item in singles
        if item.index not in prereg.SET_P.values()
    )
    assert [item.config_ids for item in singles if item.index in prereg.SET_M.values()] == [
        (0, 4, 8, 10, 20, 21, 22, 23)
    ] * len(prereg.SET_M)
    assert all(
        item.config_ids == (8, 10, 20, 21, 22, 23)
        for item in singles
        if item.index not in prereg.SET_M.values()
    )
    for item in singles:
        expected = cole if item.scenario.counts_base == "cole" else None
        assert item.base_log_expr is expected
    pairs = [item for item in plan if item.kind == "pair"]
    assert len(pairs) == 21
    expected_names = []
    for offset in prereg.OFFSETS:
        name = f"P47_d{round(100 * offset):d}"
        expected_names.append(name)
        if offset > 0:
            expected_names.append(f"{name}_twin")
    for platform in ("P70", "P110"):
        for offset in prereg.OFFSETS:
            name = f"{platform}_d{round(100 * offset):d}"
            expected_names.append(name)
            if offset > 0:
                expected_names.append(f"{name}_twin")
    assert [item.scenario.name for item in pairs] == expected_names
    assert all(item.stream_index == item.index for item in pairs)
    assert all(item.config_ids == (8, 10) for item in pairs)
    assert all(item.base_log_expr_a is None for item in pairs)
    assert all(item.base_log_expr_b is cole for item in pairs)


def _row(
    scenario: str,
    replicate: int,
    config_id: int,
    target: str,
    *,
    truth_pop: float | None = None,
    estimate: float | None = None,
    boot_ok: int = 60,
    n_geometry: float = 60.0,
    post_reason: str = "",
    post_finite: bool = True,
    coverage: tuple[bool, bool, bool] = (True, True, True),
) -> dict[str, object]:
    """Build one compact synthetic replicate row."""
    variant, metric, space = CONFIGS[config_id]
    truth_value = float(replicate if truth_pop is None else truth_pop)
    estimate_value = float(truth_value if estimate is None else estimate)
    truth = truth_value
    boot_lo = truth_value - 0.1 if coverage[0] else truth_value + 0.1
    post_lo = truth_value - 0.1 if coverage[1] and post_finite else np.nan
    prior_lo = truth_value - 0.1 if coverage[2] else truth_value + 0.1
    return {
        "scenario": scenario,
        "replicate": replicate,
        "variant": variant,
        "metric": metric,
        "space": space,
        "target": target,
        "truth": truth,
        "truth_pop": truth_value,
        "oracle": truth,
        "estimate": estimate_value,
        "reason": "",
        "post_reason": post_reason,
        "k": 4.0,
        "boot_ok": float(boot_ok),
        "boot_failures": "",
        "boot_sd": 0.1,
        "boot_scale": 0.1,
        "boot_lo": boot_lo,
        "boot_hi": truth_value + 0.1 if coverage[0] else truth_value + 0.2,
        "post_mean": estimate_value,
        "post_lo": post_lo,
        "post_hi": truth_value + 0.1 if coverage[1] and post_finite else np.nan,
        "prior_mean": estimate_value,
        "prior_lo": prior_lo,
        "prior_hi": truth_value + 0.1 if coverage[2] else truth_value + 0.2,
        "n_geometry": n_geometry,
    }


def _complete_tables(n_rep: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the complete single and pair key grids for preregistration tests."""
    scenarios = _study_scenarios()
    rows = []
    for index, scenario in enumerate(scenarios):
        config_ids = (
            (0, 4, 8, 10, 20, 21, 22, 23)
            if index in prereg.SET_M.values()
            else (8, 10, 20, 21, 22, 23)
        )
        for config_id in config_ids:
            for target in ("tau_start", "tau_end", "s"):
                rows.extend(
                    _row(scenario.name, replicate, config_id, target) for replicate in range(n_rep)
                )
    pair_rows = []
    for platform in prereg.PLATFORMS:
        for offset in prereg.OFFSETS:
            pair_name = f"{platform}_d{round(100 * offset):d}"
            names = [pair_name] if offset == 0 else [pair_name, f"{pair_name}_twin"]
            for pair_name_used in names:
                for config_id in (8, 10):
                    for target in ("tau_start", "tau_end", "s"):
                        for replicate in range(n_rep):
                            for dataset in ("A", "B"):
                                value = 0.0 if dataset == "A" else offset
                                row = _row(
                                    "nominal" if dataset == "A" else "cole_counts_L47",
                                    replicate,
                                    config_id,
                                    target,
                                    truth_pop=value,
                                )
                                row.update({"pair": pair_name_used, "dataset": dataset})
                                pair_rows.append(row)
    return (
        pd.DataFrame(rows, columns=REPLICATE_COLUMNS),
        pd.DataFrame(pair_rows, columns=PAIR_COLUMNS),
        pd.DataFrame(),
    )


def test_complete_synthetic_tables_have_all_rules_and_order() -> None:
    """Check the two 81-row rule sets and their preregistered order (K1)."""
    replicates, pairs, summary = _complete_tables()
    result = prereg.evaluate(
        replicates, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    assert result["rules"].groupby("variant", sort=False).size().to_dict() == {
        "within": 81,
        "next_generation": 81,
    }
    assert result["rules"].iloc[0]["section"] == "2.1"
    assert result["rules"].iloc[-1]["section"] == "5.3"
    section_order = {
        section: index
        for index, section in enumerate(("2.1", "2.2", "2.3", "3", "4", "5.1", "5.2", "5.3"))
    }
    unit_order = {
        unit: index
        for index, unit in enumerate(
            [
                *prereg.SET_M,
                *prereg.SET_THETA,
                *prereg.SET_C,
                *prereg.SET_P,
                *prereg.SET_B,
                *prereg.PLATFORMS,
            ]
        )
    }
    metric_order = {"": 0, "euclid": 1, "zscore": 2, "noise_shrink": 0}
    target_order = {target: index for index, target in enumerate(("tau_start", "tau_end", "s"))}
    rule_order = {"near": 0, "far": 1, "clock_baseline": 2}
    expected_indices = sorted(
        range(len(result["rules"])),
        key=lambda index: (
            section_order[result["rules"].iloc[index]["section"]],
            0 if result["rules"].iloc[index]["variant"] == "within" else 1,
            unit_order[result["rules"].iloc[index]["unit"]],
            metric_order.get(result["rules"].iloc[index]["metric"], 0),
            target_order.get(result["rules"].iloc[index]["target"], 0),
            rule_order.get(result["rules"].iloc[index]["rule"], 0),
        ),
    )
    pd.testing.assert_frame_equal(
        result["rules"].reset_index(drop=True),
        result["rules"].iloc[expected_indices].reset_index(drop=True),
    )


def test_pairing_count_boundaries_and_nonfinite_truth() -> None:
    """Check separate tail floors and the missing-truth rule (K4/K5)."""
    row = pd.Series({"n_near": 25, "k_near": 21, "n_far": 19, "k_far_post": 4, "k_far_prior": 4})
    assert prereg._pairing_state(row, "near", 60) == "fail"
    assert prereg._pairing_state(row, "far", 60) == "insufficient"
    assert prereg._pairing_state(row, "clock_baseline", 60) == "insufficient"
    assert prereg._state_coverage(54, 60) == "pass"
    assert prereg._state_coverage(53, 60) == "fail"
    assert prereg._pairing_state(pd.Series({"n_near": 20, "k_near": 18}), "near", 60) == "pass"
    assert prereg._pairing_state(pd.Series({"n_near": 20, "k_near": 17}), "near", 60) == "fail"
    assert (
        prereg._pairing_state(
            pd.Series({"n_far": 20, "k_far_post": 4, "k_far_prior": 4}), "far", 60
        )
        == "pass"
    )
    assert (
        prereg._pairing_state(
            pd.Series({"n_far": 20, "k_far_post": 5, "k_far_prior": 4}), "far", 60
        )
        == "fail"
    )
    assert (
        prereg._pairing_state(
            pd.Series({"n_far": 20, "k_far_post": 4, "k_far_prior": 4}),
            "clock_baseline",
            60,
        )
        == "fail"
    )
    replicates, pairs, summary = _complete_tables(20)
    missing_truth = pairs.loc[
        (pairs["pair"] == "P47_d10")
        & (pairs["dataset"] == "B")
        & (pairs["target"] == "s")
        & (pairs["replicate"] == 0),
        "truth_pop",
    ].index
    pairs.loc[missing_truth, "truth_pop"] = np.nan
    result = prereg.evaluate(
        replicates, pairs, summary, n_rep=20, seed=7, make_rng=np.random.default_rng
    )
    pairing_rules = result["rules"].loc[
        (result["rules"]["section"] == "5.2")
        & (result["rules"]["unit"] == "P47")
        & (result["rules"]["variant"] == "within")
    ]
    assert pairing_rules["state"].tolist() == ["insufficient", "insufficient", "insufficient"]

    complete_replicates, complete_pairs, complete_summary = _complete_tables(20)
    complete_result = prereg.evaluate(
        complete_replicates,
        complete_pairs,
        complete_summary,
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    pooled = (
        complete_result["pairing"]
        .loc[
            (complete_result["pairing"]["platform"] == "P47")
            & (complete_result["pairing"]["variant"] == "within")
            & (complete_result["pairing"]["set"] == "correct")
            & (complete_result["pairing"]["scope"] == "pooled")
        ]
        .iloc[0]
    )
    rules = (
        complete_result["rules"]
        .loc[
            (complete_result["rules"]["section"] == "5.2")
            & (complete_result["rules"]["unit"] == "P47")
            & (complete_result["rules"]["variant"] == "within")
        ]
        .set_index("rule")
    )
    assert rules.loc["near", "ci_lo"] == pytest.approx(pooled["near_cp_lo"])
    assert rules.loc["near", "ci_hi"] == pytest.approx(pooled["near_cp_hi"])
    assert rules.loc["far", "ci_lo"] == pytest.approx(pooled["far_cp_lo"])
    assert rules.loc["far", "ci_hi"] == pytest.approx(pooled["far_cp_hi"])
    assert np.isnan(rules.loc["clock_baseline", "ci_lo"])
    assert np.isnan(rules.loc["clock_baseline", "ci_hi"])
    assert np.isnan(rules.loc["clock_baseline", "threshold"])


def test_negative_control_and_no_flip_rules_use_integer_counts() -> None:
    """Check negative-control and no-flip boundary decisions (K6/K7)."""
    replicates, pairs, _ = _complete_tables(3)
    summary = pd.DataFrame(
        [
            {
                "scenario": name,
                "variant": "within",
                "metric": "noise_shrink",
                "space": "fixed4",
                "target": "s",
                "info_lower_pop": 0.5,
                "info_spearman_pop": 0.6,
                "cover_boot_pop_all": 1.0,
                "cover_post_pop_all": 1.0,
                "cover_prior_pop_all": 1.0,
            }
            for name in ("swap_0.5", "shuffle", "nominal")
        ]
    )
    result = prereg.evaluate(
        replicates, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    negative = result["rules"].loc[
        (result["rules"]["gate"] == "V7") & (result["rules"]["variant"] == "within")
    ]
    assert negative["state"].tolist() == ["fail", "fail"]
    assert negative["detail"].tolist() == ["neither", "neither"]
    assert negative["comparator"].tolist() == [1.0, 1.0]
    assert negative["ci_lo"].isna().all()
    assert negative["ci_hi"].isna().all()
    incomplete = replicates.copy()
    incomplete.loc[
        (incomplete["scenario"] == "shuffle")
        & (incomplete["variant"] == "within")
        & (incomplete["metric"] == "noise_shrink")
        & (incomplete["space"] == "fixed4")
        & (incomplete["target"] == "s")
        & (incomplete["replicate"] == 0),
        "estimate",
    ] = np.nan
    result = prereg.evaluate(
        incomplete, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    insufficient = (
        result["rules"]
        .loc[
            (result["rules"]["gate"] == "V7")
            & (result["rules"]["unit"] == "shuffle")
            & (result["rules"]["variant"] == "within")
        ]
        .iloc[0]
    )
    assert insufficient["state"] == "pass"
    assert insufficient["detail"] == "information"

    rows = []
    for scenario, covered in (("swap_0.5", 17), ("shuffle", 20), ("nominal", 20)):
        rows.extend(
            _row(scenario, replicate, 8, "s", coverage=(replicate < covered, True, True))
            for replicate in range(20)
        )
    summary = pd.DataFrame(
        [
            {
                "scenario": scenario,
                "variant": "within",
                "metric": "noise_shrink",
                "space": "fixed4",
                "target": "s",
                "info_lower_pop": 0.5,
                "cover_boot_pop_all": covered / 20,
            }
            for scenario, covered in (("swap_0.5", 17), ("shuffle", 20), ("nominal", 20))
        ]
    )
    result = prereg.evaluate(
        pd.DataFrame(rows, columns=REPLICATE_COLUMNS),
        pd.DataFrame(columns=PAIR_COLUMNS),
        summary,
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    negative = (
        result["rules"]
        .loc[
            (result["rules"]["gate"] == "V7")
            & (result["rules"]["unit"] == "swap_0.5")
            & (result["rules"]["variant"] == "within")
        ]
        .iloc[0]
    )
    assert negative["state"] == "pass"
    assert negative["detail"] == "coverage"
    assert negative["comparator"] == pytest.approx(17 / 20)
    assert np.isnan(negative["ci_lo"])
    assert np.isnan(negative["ci_hi"])


def test_no_flip_compares_integer_coverage_decisions() -> None:
    """Check the no-flip rule compares pass/fail decisions, not floating rates (K7)."""

    def build_rows(nominal_bad: int, scenario_bad: int) -> pd.DataFrame:
        rows = []
        for scenario, bad in (("nominal", nominal_bad), ("prior_shift_0.1", scenario_bad)):
            for config_id in (8, 10):
                for target in ("tau_start", "tau_end", "s"):
                    rows.extend(
                        _row(
                            scenario,
                            replicate,
                            config_id,
                            target,
                            coverage=(True, replicate >= bad, True),
                        )
                        for replicate in range(20)
                    )
        return pd.DataFrame(rows, columns=REPLICATE_COLUMNS)

    first = prereg.evaluate(
        build_rows(2, 1),
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(),
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    first_rule = (
        first["rules"]
        .loc[
            (first["rules"]["gate"] == "V8")
            & (first["rules"]["rule"] == "no_flip")
            & (first["rules"]["variant"] == "within")
            & (first["rules"]["unit"] == "prior_shift_0.1")
            & (first["rules"]["target"] == "s")
        ]
        .iloc[0]
    )
    assert first_rule["state"] == "pass"
    second = prereg.evaluate(
        build_rows(2, 3),
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(),
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    second_rule = (
        second["rules"]
        .loc[
            (second["rules"]["gate"] == "V8")
            & (second["rules"]["rule"] == "no_flip")
            & (second["rules"]["variant"] == "within")
            & (second["rules"]["unit"] == "prior_shift_0.1")
            & (second["rules"]["target"] == "s")
        ]
        .iloc[0]
    )
    assert second_rule["state"] == "fail"
    assert second_rule["detail"] == "pass→fail"
    third = prereg.evaluate(
        build_rows(3, 3),
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(),
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    third_rule = (
        third["rules"]
        .loc[
            (third["rules"]["gate"] == "V8")
            & (third["rules"]["rule"] == "no_flip")
            & (third["rules"]["variant"] == "within")
            & (third["rules"]["unit"] == "prior_shift_0.1")
            & (third["rules"]["target"] == "s")
        ]
        .iloc[0]
    )
    assert third_rule["state"] == "pass"
    assert third_rule["detail"] == "fail→fail"


def test_bias_boundary_and_tolerance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check strict bias bounds and the sequential tolerance rule (K8/K9)."""
    arrays = [np.array([0.0]) for _ in range(4)]
    monkeypatch.setattr(
        prereg.vgates,
        "bias_difference_bootstrap",
        lambda *args, **kwargs: (0.0, -0.1, 0.0999),
    )
    assert (
        prereg._bias_result(arrays, arrays, required=4, make_rng=lambda key: None, key=[])[4]
        == "fail"
    )
    monkeypatch.setattr(
        prereg.vgates,
        "bias_difference_bootstrap",
        lambda *args, **kwargs: (0.0, -0.0999, 0.1),
    )
    assert (
        prereg._bias_result(arrays, arrays, required=4, make_rng=lambda key: None, key=[])[4]
        == "fail"
    )
    monkeypatch.setattr(
        prereg.vgates,
        "bias_difference_bootstrap",
        lambda *args, **kwargs: (0.0, -0.0999, 0.0999),
    )
    assert (
        prereg._bias_result(arrays, arrays, required=4, make_rng=lambda key: None, key=[])[4]
        == "pass"
    )

    def fake_strata(
        *args: object, **kwargs: object
    ) -> tuple[list[np.ndarray], list[np.ndarray], int]:
        """Return one finite observation in each requested offset stratum."""
        values = [np.array([0.0]) for _ in range(4)]
        return values, values, 4

    states = ("pass", "fail", "pass", "pass")

    def fake_bias(*args: object, **kwargs: object) -> tuple[float, float, float, int, str, bool]:
        """Return the boundary-state pattern for the offset bootstrap calls."""
        key = kwargs["key"]
        state = states[key[-1] - 1] if len(key) == 5 else "pass"
        return 0.0, -0.01, 0.01, 4, state, False

    monkeypatch.setattr(prereg, "_pair_strata", fake_strata)
    monkeypatch.setattr(prereg, "_bias_result", fake_bias)
    rows = pd.DataFrame([_row("nominal", 0, 8, "s")], columns=REPLICATE_COLUMNS)
    result = prereg.evaluate(
        rows,
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(),
        n_rep=1,
        seed=7,
        make_rng=np.random.default_rng,
    )
    assert (result["tolerance"]["tolerance"] == 0.0).all()
    states = ("fail", "pass", "pass", "pass")
    result = prereg.evaluate(
        rows,
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(),
        n_rep=1,
        seed=7,
        make_rng=np.random.default_rng,
    )
    assert (result["tolerance"]["tolerance"] == "none").all()
    states = ("pass", "insufficient", "pass", "pass")
    result = prereg.evaluate(
        rows,
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(),
        n_rep=1,
        seed=7,
        make_rng=np.random.default_rng,
    )
    assert (result["tolerance"]["tolerance"] == 0.0).all()


def test_bonett_labels_and_prior_stream_comparisons() -> None:
    """Check the descriptive information bound and prior-free stream comparison (K11/K12)."""
    assert prereg._bonett_lower(0.6, 60) == pytest.approx(0.389444894907824, abs=1e-12)
    assert prereg._bonett_lower(0.52, 60) == pytest.approx(0.291077536538426, abs=1e-12)
    replicates, pairs, summary = _complete_tables()
    label_replicates, label_pairs, _ = _complete_tables()
    missing_tau = label_replicates.loc[
        (label_replicates["scenario"] == "nominal")
        & (label_replicates["variant"] == "within")
        & (label_replicates["metric"] == "noise_shrink")
        & (label_replicates["space"] == "fixed4")
        & (label_replicates["target"] == "tau_start")
        & (label_replicates["replicate"] == 0)
    ].index
    label_replicates = label_replicates.drop(missing_tau)
    label_summary = pd.DataFrame(
        [
            {
                "scenario": "nominal",
                "variant": "within",
                "metric": "noise_shrink",
                "space": "fixed4",
                "target": "tau_start",
                "info_lower_pop": 0.5,
            },
            {
                "scenario": "nominal",
                "variant": "within",
                "metric": "noise_shrink",
                "space": "fixed4",
                "target": "tau_end",
                "info_lower_pop": np.nan,
            },
        ]
    )
    label_result = prereg.evaluate(
        label_replicates,
        label_pairs,
        label_summary,
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    labels = label_result["labels"]
    assert labels.loc[labels["scenario"].isin(prereg.SET_THETA), "label"].all()
    nominal_start = labels.loc[
        (labels["scenario"] == "nominal")
        & (labels["variant"] == "within")
        & (labels["target"] == "tau_start")
    ].iloc[0]
    nominal_end = labels.loc[
        (labels["scenario"] == "nominal")
        & (labels["variant"] == "within")
        & (labels["target"] == "tau_end")
    ].iloc[0]
    assert nominal_start["n_available"] == 2
    assert nominal_start["info_lower_pop"] == 0.5
    assert not nominal_start["label"]
    assert np.isnan(nominal_end["info_lower_pop"])
    assert nominal_end["label"]
    changed = replicates.copy()
    mask = (
        (changed["scenario"] == "prior_shift_0.1")
        & (changed["variant"] == "within")
        & (changed["metric"] == "noise_shrink")
        & (changed["space"] == "fixed4")
        & (changed["target"] == "s")
        & (changed["replicate"] == 0)
    )
    changed.loc[mask, "boot_lo"] += 1.0
    result = prereg.evaluate(
        changed, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    mismatches = result["paired_streams"].loc[
        (result["paired_streams"]["comparison"] == "prior_shift_0.1_vs_nominal")
        & (result["paired_streams"]["column"] == "boot_lo")
    ]
    assert mismatches["n_mismatch"].tolist() == [1]
    assert (
        result["paired_streams"].loc[
            result["paired_streams"]["comparison"] == "prior_shift_0.1_vs_nominal", "n_rows"
        ]
        == 54
    ).all()
    equal_nan = replicates.copy()
    for scenario in ("prior_shift_0.1", "nominal"):
        equal_nan.loc[
            (equal_nan["scenario"] == scenario)
            & (equal_nan["variant"] == "within")
            & (equal_nan["metric"] == "noise_shrink")
            & (equal_nan["space"] == "fixed4")
            & (equal_nan["target"] == "s")
            & (equal_nan["replicate"] == 0),
            "boot_lo",
        ] = np.nan
    equal_result = prereg.evaluate(
        equal_nan, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    assert (
        equal_result["paired_streams"].loc[
            (equal_result["paired_streams"]["comparison"] == "prior_shift_0.1_vs_nominal")
            & (equal_result["paired_streams"]["column"] == "boot_lo"),
            "n_mismatch",
        ]
        == 0
    ).all()


def test_evaluate_bootstrap_keys_are_seeded_in_preregistered_order() -> None:
    """Check all bootstrap keys and their order without using the study seed (K13)."""
    replicates, pairs, summary = _complete_tables()
    keys: list[list[int]] = []

    def make_rng(key: list[int]):
        keys.append(key.copy())
        return np.random.default_rng(key)

    prereg.evaluate(replicates, pairs, summary, n_rep=3, seed=7, make_rng=make_rng)
    expected = [[9001, 7, platform, variant] for platform in range(3) for variant in range(2)]
    expected.extend(
        [9001, 7, platform, variant, offset]
        for platform in range(3)
        for variant in range(2)
        for offset in range(1, 5)
    )
    expected.extend(
        [9002, 7, index, target] for index in sorted(prereg.SET_M.values()) for target in range(3)
    )
    assert keys == expected


def test_g1g2_bootstrap_key_indices_match_targets() -> None:
    """Tie the g1/g2 bootstrap key index to its target label (K23)."""
    replicates, pairs, summary = _complete_tables()
    keys: list[list[int]] = []

    def make_rng(key: list[int]):
        keys.append(key.copy())
        return np.random.default_rng(key)

    result = prereg.evaluate(replicates, pairs, summary, n_rep=3, seed=7, make_rng=make_rng)
    nominal = result["g1g2"].loc[result["g1g2"]["scenario"] == "nominal"]
    observed = {
        row.target: key[-1]
        for row, key in zip(
            nominal.itertuples(index=False),
            [key for key in keys if key[0] == 9002 and key[2] == prereg.SET_M["nominal"]],
            strict=True,
        )
    }
    assert observed == {"s": 0, "tau_start": 1, "tau_end": 2}


def test_evaluate_is_invariant_to_input_order() -> None:
    """Check canonical sorting before all preregistered calculations (K10)."""
    replicates, pairs, summary = _complete_tables()
    metric_mask = (
        (replicates["scenario"] == "nominal")
        & (replicates["variant"] == "next_generation")
        & (replicates["metric"] == "noise_shrink")
        & (replicates["space"] == "fixed4")
        & (replicates["target"] == "s")
    )
    replicates.loc[metric_mask, "estimate"] += (
        replicates.loc[metric_mask, "replicate"].to_numpy(dtype=np.float64) / 10
    )
    first = prereg.evaluate(
        replicates, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    second = prereg.evaluate(
        replicates.sample(frac=1, random_state=1),
        pairs.sample(frac=1, random_state=2),
        summary,
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_v5_q90_boundary_is_inclusive() -> None:
    """Check the inclusive V5 q90 boundary and its immediate failure (K22)."""
    replicates, pairs, summary = _complete_tables()

    def evaluate_differences(last: float) -> pd.Series:
        changed = replicates.copy()
        for replicate, difference in enumerate((0.0, 0.2, last)):
            arm = (
                (changed["scenario"] == "nominal")
                & (changed["variant"] == "within")
                & (changed["metric"] == "euclid")
                & (changed["space"] == "fixed4")
                & (changed["target"] == "s")
                & (changed["replicate"] == replicate)
            )
            reference = (
                (changed["scenario"] == "nominal")
                & (changed["variant"] == "within")
                & (changed["metric"] == "noise_shrink")
                & (changed["space"] == "fixed4")
                & (changed["target"] == "s")
                & (changed["replicate"] == replicate)
            )
            changed.loc[reference, "estimate"] = 0.0
            changed.loc[arm, "estimate"] = difference
        result = prereg.evaluate(
            changed, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
        )
        return (
            result["rules"]
            .loc[
                (result["rules"]["gate"] == "V5")
                & (result["rules"]["unit"] == "nominal")
                & (result["rules"]["variant"] == "within")
                & (result["rules"]["metric"] == "euclid")
            ]
            .iloc[0]
        )

    inclusive = evaluate_differences(0.2)
    assert inclusive["value"] == pytest.approx(0.2, abs=1e-12)
    assert inclusive["state"] == "pass"
    assert evaluate_differences(0.2001)["state"] == "fail"


def test_missing_keys_are_insufficient_not_exceptions() -> None:
    """Check missing references, pair rows, and empty finite offset strata (K15)."""
    replicates, pairs, summary = _complete_tables()
    missing_reference = replicates.drop(
        replicates.loc[
            (replicates["scenario"] == "nominal")
            & (replicates["variant"] == "within")
            & (replicates["metric"] == "noise_shrink")
            & (replicates["space"] == "fixed4")
            & (replicates["target"] == "s")
            & (replicates["replicate"] == 0)
        ].index[0]
    )
    result = prereg.evaluate(
        missing_reference, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    q90 = result["rules"].loc[
        (result["rules"]["gate"] == "V5")
        & (result["rules"]["variant"] == "within")
        & (result["rules"]["unit"] == "nominal")
    ]
    assert (q90["state"] == "insufficient").all()
    nominal_q90 = q90.loc[q90["metric"] == "euclid"].iloc[0]
    assert np.isfinite(nominal_q90["value"])
    assert nominal_q90["n_available"] == 2
    assert nominal_q90["descriptive"]
    metric_nominal = (
        result["metric"]
        .loc[
            (result["metric"]["scenario"] == "nominal")
            & (result["metric"]["variant"] == "within")
            & (result["metric"]["metric"] == "euclid")
            & (result["metric"]["target"] == "s")
        ]
        .iloc[0]
    )
    assert metric_nominal["n"] == 2
    complete_replicates, complete_pairs, complete_summary = _complete_tables(20)
    complete_result = prereg.evaluate(
        complete_replicates,
        complete_pairs,
        complete_summary,
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    complete_pair_rules = complete_result["rules"].loc[
        (complete_result["rules"]["section"] == "5.2")
        & (complete_result["rules"]["unit"] == "P47")
        & (complete_result["rules"]["variant"] == "within")
    ]
    assert not (complete_pair_rules["state"] == "insufficient").any()
    missing_pair = complete_pairs.drop(
        complete_pairs.loc[
            (complete_pairs["pair"] == "P47_d10")
            & (complete_pairs["dataset"] == "B")
            & (complete_pairs["target"] == "s")
            & (complete_pairs["replicate"] == 0)
        ].index[0]
    )
    result = prereg.evaluate(
        complete_replicates,
        missing_pair,
        complete_summary,
        n_rep=20,
        seed=7,
        make_rng=np.random.default_rng,
    )
    assert (
        result["rules"]
        .loc[(result["rules"]["gate"] == "V1") & (result["rules"]["rule"] == "bias_equivalence")][
            "state"
        ]
        .iloc[0]
        == "insufficient"
    )
    pair_rules = result["rules"].loc[
        (result["rules"]["section"] == "5.2")
        & (result["rules"]["unit"] == "P47")
        & (result["rules"]["variant"] == "within")
    ]
    assert pair_rules["state"].tolist() == ["insufficient", "insufficient", "insufficient"]
    assert pair_rules["descriptive"].tolist() == [True, True, True]
    p47_pairing = result["pairing"].loc[
        (result["pairing"]["platform"] == "P47") & (result["pairing"]["variant"] == "within")
    ]
    assert len(p47_pairing) == 10
    p47_bins = result["pairing_bins"].loc[
        (result["pairing_bins"]["platform"] == "P47")
        & (result["pairing_bins"]["variant"] == "within")
    ]
    assert p47_bins.groupby("set", sort=False).size().to_dict() == {"correct": 9, "twin": 9}
    observed_groups = list(
        dict.fromkeys(
            zip(
                result["pairing_bins"]["set"],
                result["pairing_bins"]["platform"],
                result["pairing_bins"]["variant"],
                strict=True,
            )
        )
    )
    expected_groups = [
        (set_name, platform, variant)
        for set_name in ("correct", "twin")
        for platform in prereg.PLATFORMS
        for variant in ("within", "next_generation")
    ]
    assert observed_groups == expected_groups
    empty_offset = pairs.copy()
    empty_offset.loc[
        (empty_offset["pair"] == "P47_d0") & (empty_offset["target"] == "s"), "estimate"
    ] = np.nan
    result = prereg.evaluate(
        replicates, empty_offset, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    bias = (
        result["rules"]
        .loc[
            (result["rules"]["gate"] == "V1")
            & (result["rules"]["rule"] == "bias_equivalence")
            & (result["rules"]["unit"] == "P47")
            & (result["rules"]["variant"] == "within")
        ]
        .iloc[0]
    )
    assert bias["state"] == "insufficient"
    assert np.isnan(bias["value"])
    assert not bias["descriptive"]


def test_tsv_round_trip_uses_replicate_coverage_counts(tmp_path: Path) -> None:
    """Check numeric TSV round-trip and row-level coverage counts (K16)."""
    rows = pd.DataFrame(
        [
            _row(
                "nominal",
                replicate,
                8,
                "s",
                coverage=(replicate < 7, replicate < 8, replicate < 10),
            )
            for replicate in range(60)
        ],
        columns=REPLICATE_COLUMNS,
    )
    directory = tmp_path / "tables"
    directory.mkdir()
    write_tsv(pd.DataFrame(columns=["index"]), directory / "x_scenarios.tsv")
    write_tsv(rows, directory / "x_replicates.tsv")
    write_tsv(summarize(rows), directory / "x_summary.tsv")
    write_tsv(pd.DataFrame(columns=PAIR_COLUMNS), directory / "x_pairs.tsv")
    tables = prereg.read_tables(directory, "x")
    result = prereg.evaluate(
        tables["replicates"],
        tables["pairs"],
        tables["summary"],
        n_rep=60,
        seed=7,
        make_rng=np.random.default_rng,
    )
    single = (
        result["single"]
        .loc[
            (result["single"]["scenario"] == "nominal")
            & (result["single"]["variant"] == "within")
            & (result["single"]["metric"] == "noise_shrink")
            & (result["single"]["space"] == "fixed4")
            & (result["single"]["target"] == "s")
        ]
        .iloc[0]
    )
    assert single["cover_boot_pop_all"] == pytest.approx(7 / 60)
    assert single["cover_post_pop_all"] == pytest.approx(8 / 60)
    assert single["cover_prior_pop_all"] == pytest.approx(10 / 60)


def test_missing_present_row_uses_raw_coverage_denominator(tmp_path: Path) -> None:
    """Keep raw-row coverage counts when completion fills a missing key (K25)."""
    replicates, pairs, _ = _complete_tables(3)
    variant, metric, space = CONFIGS[8]

    def missing_index(scenario: str, target: str) -> object:
        """Select one row by its complete replicate key."""
        matches = replicates.loc[
            (replicates["scenario"] == scenario)
            & (replicates["replicate"] == 0)
            & (replicates["variant"] == variant)
            & (replicates["metric"] == metric)
            & (replicates["space"] == space)
            & (replicates["target"] == target)
        ]
        assert len(matches) == 1
        return matches.index[0]

    missing = [
        missing_index("nominal", "s"),
        missing_index("prior_shift_0.1", "s"),
        missing_index("prior_shift_0.1", "tau_start"),
    ]
    assert len(missing) == 3
    assert len(set(missing)) == 3
    replicates = replicates.drop(missing)
    directory = tmp_path / "missing"
    directory.mkdir()
    write_tsv(pd.DataFrame(columns=["index"]), directory / "x_scenarios.tsv")
    write_tsv(replicates, directory / "x_replicates.tsv")
    write_tsv(simstudy.summarize(replicates), directory / "x_summary.tsv")
    write_tsv(pairs, directory / "x_pairs.tsv")
    tables = prereg.read_tables(directory, "x")
    result = prereg.evaluate(
        tables["replicates"],
        tables["pairs"],
        tables["summary"],
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    for rule_name in ("boot_coverage", "post_coverage"):
        row = (
            result["rules"]
            .loc[
                (result["rules"]["rule"] == rule_name)
                & (result["rules"]["unit"] == "nominal")
                & (result["rules"]["variant"] == "within")
                & (result["rules"]["target"] == "s")
            ]
            .iloc[0]
        )
        assert row["n_available"] == 2
        assert row["n_required"] == 3
        assert row["value"] == pytest.approx(2 / 3)
    post_mask = (
        (result["rules"]["gate"] == "V8")
        & (result["rules"]["section"] == "5.1")
        & (result["rules"]["rule"] == "post_coverage")
        & (result["rules"]["unit"] == "prior_shift_0.1")
        & (result["rules"]["variant"] == "within")
        & (result["rules"]["target"] == "tau_start")
        & (result["rules"]["metric"] == "noise_shrink")
    )
    assert post_mask.sum() == 1
    post_row = result["rules"].loc[post_mask].iloc[0]
    assert post_row["n_available"] == 2
    assert post_row["n_required"] == 3
    assert post_row["value"] == pytest.approx(2 / 3)
    no_flip_mask = (
        (result["rules"]["gate"] == "V8")
        & (result["rules"]["section"] == "5.3")
        & (result["rules"]["rule"] == "no_flip")
        & (result["rules"]["unit"] == "prior_shift_0.1")
        & (result["rules"]["variant"] == "within")
        & (result["rules"]["target"] == "s")
        & (result["rules"]["metric"] == "noise_shrink")
    )
    assert no_flip_mask.sum() == 1
    no_flip = result["rules"].loc[no_flip_mask].iloc[0]
    assert no_flip["n_available"] == 2
    assert no_flip["value"] == pytest.approx(2 / 3)
    assert no_flip["comparator"] == pytest.approx(2 / 3)
    single_mask = (
        (result["single"]["scenario"] == "nominal")
        & (result["single"]["variant"] == "within")
        & (result["single"]["metric"] == "noise_shrink")
        & (result["single"]["space"] == "fixed4")
        & (result["single"]["target"] == "s")
    )
    summary_mask = (
        (tables["summary"]["scenario"] == "nominal")
        & (tables["summary"]["variant"] == "within")
        & (tables["summary"]["metric"] == "noise_shrink")
        & (tables["summary"]["space"] == "fixed4")
        & (tables["summary"]["target"] == "s")
    )
    assert single_mask.sum() == 1
    assert summary_mask.sum() == 1
    single_row = result["single"].loc[single_mask].iloc[0]
    summary_row = tables["summary"].loc[summary_mask].iloc[0]
    for column in ("cover_boot_pop_all", "cover_post_pop_all", "cover_prior_pop_all"):
        assert single_row[column] == pytest.approx(summary_row[column], abs=1e-12)


def test_failure_cause_counts_are_disjoint() -> None:
    """Check the four preregistered insufficient-bootstrap causes (K17)."""
    rows = pd.DataFrame(
        [
            _row("nominal", 0, 8, "s", boot_ok=49, n_geometry=60, post_reason="insufficient_boot"),
            _row("nominal", 1, 8, "s", boot_ok=60, n_geometry=49, post_reason="insufficient_boot"),
            _row("nominal", 2, 8, "s", boot_ok=60, n_geometry=60, post_reason="insufficient_boot"),
            _row(
                "nominal",
                3,
                8,
                "s",
                boot_ok=60,
                n_geometry=60,
                post_reason="insufficient_boot",
                post_finite=False,
            ),
            _row(
                "nominal",
                4,
                8,
                "s",
                boot_ok=60,
                n_geometry=np.nan,
                post_reason="insufficient_boot",
            ),
        ],
        columns=REPLICATE_COLUMNS,
    )
    rows.loc[1, "reason"] = "too_few_cells"
    rows.loc[5] = _row("nominal", 5, 8, "s", post_reason="")
    rows.loc[6] = _row("nominal", 6, 8, "s", post_reason="estimate_failed")
    pair_row = _row("nominal", 0, 8, "s")
    pair_row.update(
        {
            "pair": "P47_d0",
            "dataset": "A",
            "reason": "pair_reason",
            "post_reason": "pair_post_reason",
        }
    )
    pairs = pd.DataFrame([pair_row], columns=PAIR_COLUMNS)
    result = prereg.evaluate(
        rows,
        pairs,
        pd.DataFrame(),
        n_rep=5,
        seed=7,
        make_rng=np.random.default_rng,
    )
    failure = result["failures"].iloc[0]
    assert failure[
        ["cause_boot_ok", "cause_n_geometry", "cause_prior_only", "cause_other"]
    ].tolist() == [1, 1, 1, 2]
    count_columns = list(
        result["failures"].columns[6 : result["failures"].columns.get_loc("boot_ok_min")]
    )
    assert count_columns == [
        "post_reason=estimate_failed",
        "post_reason=insufficient_boot",
        "post_reason=none",
        "post_reason=pair_post_reason",
        "reason=none",
        "reason=pair_reason",
        "reason=too_few_cells",
    ]
    assert failure[count_columns].tolist() == [1, 5, 1, 0, 6, 0, 1]
    assert all(isinstance(value, (int, np.integer)) for value in failure[count_columns])
    pair_failure = result["failures"].loc[result["failures"]["pair"] == "P47_d0"].iloc[0]
    assert pair_failure["reason=pair_reason"] == 1
    assert pair_failure["post_reason=pair_post_reason"] == 1
    assert failure["reason=pair_reason"] == 0
    assert failure["post_reason=pair_post_reason"] == 0


def test_pairing_preserves_platform_and_twin_states() -> None:
    """Check platform-keyed pairing output and generic pooled schemas (K18)."""
    replicates, pairs, summary = _complete_tables(20)
    for platform in prereg.PLATFORMS:
        for offset in (0.10, 0.20, 0.25):
            twin_mask = (
                (pairs["pair"] == f"{platform}_d{round(100 * offset):d}_twin")
                & (pairs["dataset"] == "B")
                & (pairs["target"] == "s")
            )
            pairs.loc[twin_mask, "truth_pop"] = 0.5
            pairs.loc[twin_mask, "post_lo"] = -1.0
            pairs.loc[twin_mask, "post_hi"] = 1.0
    result = prereg.evaluate(
        replicates, pairs, summary, n_rep=20, seed=7, make_rng=np.random.default_rng
    )
    pairing = result["pairing"]
    pairing_bins = result["pairing_bins"]
    assert not pairing.columns.duplicated().any()
    assert pairing["platform"].notna().all()
    rules = result["rules"].loc[
        (result["rules"]["section"] == "5.2")
        & (result["rules"]["rule"].isin(("near", "far", "clock_baseline")))
    ]
    for _, row in result["twin_compare"].iterrows():
        rule = rules.loc[
            (rules["variant"] == row["variant"])
            & (rules["unit"] == row["platform"])
            & (rules["rule"] == row["rule"])
        ].iloc[0]
        assert row["state_correct"] == rule["state"]
        state_column = f"state_{row['rule'].replace('clock_baseline', 'baseline')}"
        twin_state = pairing.loc[
            (pairing["platform"] == row["platform"])
            & (pairing["variant"] == row["variant"])
            & (pairing["set"] == "twin")
            & (pairing["scope"] == "pooled"),
            state_column,
        ].iloc[0]
        assert row["state_twin"] == twin_state

    for set_name in ("correct", "twin"):
        for platform in prereg.PLATFORMS:
            correct_names = [f"{platform}_d{round(100 * offset):d}" for offset in prereg.OFFSETS]
            names = (
                correct_names
                if set_name == "correct"
                else [correct_names[0], *(f"{name}_twin" for name in correct_names[1:])]
            )
            for variant in ("within", "next_generation"):
                selected = pairs.loc[
                    pairs["pair"].isin(names)
                    & (pairs["variant"] == variant)
                    & (pairs["metric"] == "noise_shrink")
                    & (pairs["space"] == "fixed4")
                    & (pairs["target"] == "s")
                ]
                expected = vgates.pooled_pairing(
                    vgates.pair_outcomes(selected, near=prereg.NEAR, far=prereg.FAR).assign(
                        platform=platform
                    ),
                    by=("platform", "variant", "metric", "space"),
                ).iloc[0]
                observed = pairing.loc[
                    (pairing["platform"] == platform)
                    & (pairing["variant"] == variant)
                    & (pairing["set"] == set_name)
                    & (pairing["scope"] == "pooled")
                ].iloc[0]
                for column in vgates.POOLED_PAIRING_STATS:
                    assert np.isclose(
                        observed[column], expected[column], rtol=0, atol=0, equal_nan=True
                    )

    for platform in prereg.PLATFORMS:
        for variant in ("within", "next_generation"):
            correct_names = [f"{platform}_d{round(100 * offset):d}" for offset in prereg.OFFSETS]
            for offset, correct_name in zip(prereg.OFFSETS[1:], correct_names[1:], strict=True):
                scope = f"offset_{offset:.2f}"
                twin = pairing.loc[
                    (pairing["platform"] == platform)
                    & (pairing["variant"] == variant)
                    & (pairing["set"] == "twin")
                    & (pairing["scope"] == scope)
                ].iloc[0]
                correct = pairing.loc[
                    (pairing["platform"] == platform)
                    & (pairing["variant"] == variant)
                    & (pairing["set"] == "correct")
                    & (pairing["scope"] == scope)
                ].iloc[0]
                twin_rows = pairs.loc[
                    (pairs["pair"] == f"{correct_name}_twin")
                    & (pairs["variant"] == variant)
                    & (pairs["metric"] == "noise_shrink")
                    & (pairs["space"] == "fixed4")
                    & (pairs["target"] == "s")
                ]
                twin_pooled = vgates.pooled_pairing(
                    vgates.pair_outcomes(twin_rows, near=prereg.NEAR, far=prereg.FAR).assign(
                        platform=platform
                    ),
                    by=("platform", "variant", "metric", "space"),
                ).iloc[0]
                for column in vgates.POOLED_PAIRING_STATS:
                    assert np.isclose(
                        twin[column], twin_pooled[column], rtol=0, atol=0, equal_nan=True
                    )
                assert twin["k_far_post"] != correct["k_far_post"]

    zero_bin = pairing_bins.loc[
        (pairing_bins["set"] == "correct")
        & (pairing_bins["platform"] == "P47")
        & (pairing_bins["variant"] == "within")
        & (pairing_bins["bin"] == "(-0.001, 0.025]")
    ].iloc[0]
    assert zero_bin["n"] == 20

    selected = pairs.loc[
        (pairs["pair"] == "P47_d0")
        & (pairs["variant"] == "within")
        & (pairs["metric"] == "noise_shrink")
        & (pairs["space"] == "fixed4")
        & (pairs["target"] == "s")
    ]
    outcomes = vgates.pair_outcomes(selected, near=prereg.NEAR, far=prereg.FAR)
    one = vgates.pooled_pairing(outcomes, by=("pair",))
    three = vgates.pooled_pairing(outcomes, by=("pair", "variant", "metric"))
    assert list(one.columns) == ["pair", *vgates.POOLED_PAIRING_STATS]
    assert list(three.columns) == ["pair", "variant", "metric", *vgates.POOLED_PAIRING_STATS]
    assert not isinstance(one.iloc[0, 0], tuple)


def test_pairing_requires_all_offset_rows() -> None:
    """Require four complete offset grids before deciding §5.2 (K19)."""
    replicates, pairs, summary = _complete_tables(20)
    missing = (
        (pairs["pair"] == "P47_d10")
        & (pairs["replicate"] == 0)
        & (pairs["dataset"].isin(("A", "B")))
        & (pairs["target"] == "s")
    )
    incomplete = pairs.loc[~missing].copy()
    result = prereg.evaluate(
        replicates, incomplete, summary, n_rep=20, seed=7, make_rng=np.random.default_rng
    )
    rules = result["rules"].loc[
        (result["rules"]["section"] == "5.2")
        & (result["rules"]["unit"] == "P47")
        & (result["rules"]["variant"] == "within")
    ]
    assert rules["state"].tolist() == ["insufficient", "insufficient", "insufficient"]
    pooled = (
        result["pairing"]
        .loc[
            (result["pairing"]["platform"] == "P47")
            & (result["pairing"]["variant"] == "within")
            & (result["pairing"]["set"] == "correct")
            & (result["pairing"]["scope"] == "pooled")
        ]
        .iloc[0]
    )
    assert pooled[["state_near", "state_far", "state_baseline"]].tolist() == [
        "insufficient",
        "insufficient",
        "insufficient",
    ]
    twin = result["twin_compare"].loc[
        (result["twin_compare"]["platform"] == "P47")
        & (result["twin_compare"]["variant"] == "within")
    ]
    assert twin["state_correct"].tolist() == [
        pooled["state_near"],
        pooled["state_far"],
        pooled["state_baseline"],
    ]


def test_paired_streams_counts_missing_keys_and_twin_columns() -> None:
    """Compare the full expected key union and twin A columns (K20)."""
    replicates, pairs, summary = _complete_tables(3)
    missing = replicates.loc[
        (replicates["scenario"] == "prior_shift_0.1")
        & (replicates["replicate"] == 0)
        & (replicates["target"] == "s")
        & (replicates["variant"] == "within")
        & (replicates["metric"] == "noise_shrink")
        & (replicates["space"] == "fixed4")
    ].index
    missing_result = prereg.evaluate(
        replicates.drop(missing), pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    missing_stream = missing_result["paired_streams"].loc[
        missing_result["paired_streams"]["comparison"] == "prior_shift_0.1_vs_nominal"
    ]
    assert (missing_stream["n_mismatch"] == 1).all()

    changed = pairs.copy()
    twin_a = changed.loc[
        (changed["pair"] == "P47_d10_twin")
        & (changed["dataset"] == "A")
        & (changed["replicate"] == 0)
        & (changed["target"] == "s")
        & (changed["variant"] == "within")
    ].index
    changed.loc[twin_a, "post_lo"] += 1.0
    changed.loc[twin_a, "scenario"] = "changed_scenario"
    twin_result = prereg.evaluate(
        replicates, changed, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    twin_stream = twin_result["paired_streams"].loc[
        (twin_result["paired_streams"]["comparison"] == "P47_d10_twin_vs_P47_d10")
        & (twin_result["paired_streams"]["dataset"] == "A")
    ]
    post_lo = twin_stream.loc[twin_stream["column"] == "post_lo", "n_mismatch"]
    scenario = twin_stream.loc[twin_stream["column"] == "scenario"]
    assert post_lo.tolist() == [1]
    assert scenario.empty

    missing_config = replicates.loc[
        (replicates["scenario"] == "prior_shift_0.1")
        & (replicates["variant"] == "within")
        & (replicates["metric"] == "zscore")
        & (replicates["space"] == "fixed4")
    ].index
    missing_config_result = prereg.evaluate(
        replicates.drop(missing_config),
        pairs,
        summary,
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    missing_config_stream = missing_config_result["paired_streams"].loc[
        missing_config_result["paired_streams"]["comparison"] == "prior_shift_0.1_vs_nominal"
    ]
    assert (missing_config_stream["n_mismatch"] > 0).all()

    missing_twin_config = pairs.loc[
        (pairs["pair"] == "P47_d10_twin")
        & (pairs["dataset"] == "A")
        & (pairs["variant"] == "within")
        & (pairs["metric"] == "noise_shrink")
        & (pairs["space"] == "fixed4")
    ].index
    missing_twin_result = prereg.evaluate(
        replicates,
        pairs.drop(missing_twin_config),
        summary,
        n_rep=3,
        seed=7,
        make_rng=np.random.default_rng,
    )
    missing_twin_stream = missing_twin_result["paired_streams"].loc[
        (missing_twin_result["paired_streams"]["comparison"] == "P47_d10_twin_vs_P47_d10")
        & (missing_twin_result["paired_streams"]["dataset"] == "A")
    ]
    assert (missing_twin_stream["n_mismatch"] > 0).all()


def test_g1g2_requires_all_replicates_but_keeps_description() -> None:
    """Mark a partial G1/G2 comparison insufficient while retaining its values (K21)."""
    replicates, pairs, summary = _complete_tables(3)
    missing = replicates.loc[
        (replicates["scenario"] == "nominal")
        & (replicates["variant"] == "next_generation")
        & (replicates["metric"] == "noise_shrink")
        & (replicates["space"] == "fixed4")
        & (replicates["target"] == "s")
        & (replicates["replicate"] == 0),
        "estimate",
    ].index
    replicates.loc[missing, "estimate"] = np.nan
    result = prereg.evaluate(
        replicates, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    row = (
        result["g1g2"]
        .loc[(result["g1g2"]["scenario"] == "nominal") & (result["g1g2"]["target"] == "s")]
        .iloc[0]
    )
    assert row["n_available"] == 2
    assert row["state"] == "insufficient"
    assert np.isfinite(row["median_diff"])


def test_truth_pop_is_required_for_information_and_metric_rules() -> None:
    """Require finite population truth in K3 information and K24 metric rows."""
    replicates, pairs, summary = _complete_tables(3)
    information_missing = (
        (replicates["scenario"] == "nominal")
        & (replicates["variant"] == "within")
        & (replicates["metric"] == "noise_shrink")
        & (replicates["space"] == "fixed4")
        & (replicates["target"] == "s")
        & (replicates["replicate"] == 0)
    )
    metric_missing = (
        (replicates["scenario"] == "nominal")
        & (replicates["variant"] == "within")
        & (replicates["metric"] == "euclid")
        & (replicates["space"] == "fixed4")
        & (replicates["target"] == "s")
        & (replicates["replicate"] == 0)
    )
    replicates.loc[information_missing | metric_missing, "truth_pop"] = np.nan
    result = prereg.evaluate(
        replicates, pairs, summary, n_rep=3, seed=7, make_rng=np.random.default_rng
    )
    information = (
        result["rules"]
        .loc[
            (result["rules"]["gate"] == "V1")
            & (result["rules"]["rule"] == "information")
            & (result["rules"]["unit"] == "nominal")
            & (result["rules"]["variant"] == "within")
        ]
        .iloc[0]
    )
    assert information["state"] == "insufficient"
    assert information["n_available"] == 2
    metric = (
        result["rules"]
        .loc[
            (result["rules"]["gate"] == "V5")
            & (result["rules"]["rule"] == "metric_q90")
            & (result["rules"]["unit"] == "nominal")
            & (result["rules"]["variant"] == "within")
            & (result["rules"]["metric"] == "euclid")
        ]
        .iloc[0]
    )
    assert metric["state"] == "insufficient"
    assert metric["n_available"] == 2
    assert np.isfinite(metric["value"])
    assert metric["descriptive"]
