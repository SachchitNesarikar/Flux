from types import SimpleNamespace

from submission import make_engine


class DummyTarget:
    pass


def test_judge_variants_map_to_expected_policies():
    context = SimpleNamespace(target=DummyTarget(), device="cpu", max_active=8, eos_id=0)
    optimized = make_engine(context, "optimized")
    ablation = make_engine(context, "ablation")
    assert optimized.prefill_chunk_size == 128
    assert optimized.max_decodes_per_step == 4
    assert ablation.max_decodes_per_step is None
    assert ablation.prefill_chunk_size == 128
    assert optimized.max_active == ablation.max_active == 8
