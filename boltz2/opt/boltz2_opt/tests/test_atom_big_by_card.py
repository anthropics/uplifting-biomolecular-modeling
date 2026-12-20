"""Test how `big` mode enables the fused atom kernels by GPU type and count.

The kernels are off on sm_80, where they use more GPU memory, and on multi-GPU runs.
"""

from boltz2_opt import modes, report

REASON = "measured_memory_nvml_+3.5GB:sm_80"
UNITS = {"atom_fused", "atom_gemm"}


def _big(cc, memory_mib, n_gpu=1):
    modes.set_card(cc, memory_mib)
    modes.set_n_gpu(n_gpu)
    try:
        return modes.resolve("big")
    finally:
        modes.set_card(None)
        modes.set_n_gpu(1)


def test_no_row_level_entry_the_card_table_decides():
    assert (
        not (UNITS & set(modes.MODES["big"]["off"]))
        and UNITS <= set(modes.MODES["big"]["levers"])
        and "atom_fused" in modes.NEEDS["atom_gemm"]
    )
    assert (
        modes.CARD_DROPS["8.0"]["big"]["atom_fused"] == {"reason": REASON}
        and "atom_fused" not in modes.CARD_DROPS["8.0"].get("fast", {})
        and not any("atom_fused" in d for d in modes.CARD_DROPS.get("10.0", {}).values())
    ), (
        "disabled in big mode on sm_80 only: fast mode uses the kernels on every GPU, and big "
        "mode uses them on other GPUs"
    )


def test_sm90_big_carries_the_fused_atom_kernels_with_their_release_word():
    r = _big("9.0", 81559)
    assert (
        [l for l in r["levers"] if l in UNITS] == ["atom_fused", "atom_gemm"]
        and "atom" in r["attach"]
        and not r.get("card_off")
    )
    assert (
        r["env"]["BOLTZ_ATOM"] == "fused"
        and r["env"]["BOLTZ_ATOM_GEMM"] == modes.env_row("fast")["BOLTZ_ATOM_GEMM"]
        and r["env"]["BOLTZ_ATOM_RELEASE"] == "sample"
    )
    assert "atom_keys_gather" not in r["levers"] and r["off"]["atom_keys_gather"].startswith("no_call_site:"), (
        "in the combined mode the fused kernels handle every atom layer and the DiT hoist is disabled: the exact key "
        "gather has no caller and is skipped (CONDITIONAL_RIDERS)"
    )
    assert "card_off=" not in report.off_token(r) and "atom_keys_gather:no_call_site:" in report.off_token(r)


def test_sm80_big_names_the_fused_atom_kernels_off_with_the_measured_reason():
    for memory_mib in (81920, 40960):
        r = _big("8.0", memory_mib)
        assert not (UNITS & set(r["levers"])) and r["card_off"]["atom_fused"] == REASON == r["card_off"]["atom_gemm"], (
            "atom_gemm depends on atom_fused (NEEDS): both are disabled for the GPU's reason"
        )
        assert (
            r["env"]["BOLTZ_ATOM"] == "keys"
            and "atom_keys_gather" in r["levers"]
            and "atom" in r["attach"]
            and not ({"BOLTZ_ATOM_GEMM", "BOLTZ_ATOM_RELEASE"} & set(r["env"]))
        ), (
            "the optimization is disabled along with its options (registry `words`). The original atom layers run "
            "with the exact key gather"
        )
        assert f"atom_fused:{REASON},atom_gemm:{REASON}" in report.off_token(r) and report.off_token(r).startswith(
            " card_off=atom_fused:"
        )


def test_other_cards_carry_the_kernels_as_fast_does():
    r = _big("10.0", 183359)
    assert (
        [l for l in r["levers"] if l in UNITS] == ["atom_fused", "atom_gemm"]
        and not (UNITS & set(r.get("card_off") or {}))
        and r["env"]["BOLTZ_ATOM"] == "fused"
    )


def test_the_xP_line_keeps_the_stock_atom_layers_on_every_card():
    for cc, memory_mib in (("9.0", 81559), ("8.0", 81920), ("10.0", 183359)):
        for n_gpu in (2, 4, 8):
            r = _big(cc, memory_mib, n_gpu)
            assert (
                not (UNITS & set(r["levers"]))
                and "atom_keys_gather" in r["levers"]
                and r["env"]["BOLTZ_ATOM"] == "keys"
                and not ({"BOLTZ_ATOM_GEMM", "BOLTZ_ATOM_RELEASE"} & set(r["env"]))
            )
            if cc == "8.0":
                assert r["card_off"]["atom_fused"] == REASON and not (UNITS & set(r.get("tp_off") or {})), (
                    "the GPU check disables them first, leaving nothing for the xP table to disable"
                )
            else:
                assert (
                    r["tp_off"]["atom_fused"].startswith("xP_line_not_measured:")
                    and r["tp_off"]["atom_gemm"] == r["tp_off"]["atom_fused"]
                    and modes.TP_DROPS["big"]["atom_gemm"] == modes.TP_DROPS["big"]["atom_fused"]
                )
