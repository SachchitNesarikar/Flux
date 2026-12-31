from types import SimpleNamespace

from benchmark.runner import make_variant
from policies.skip_intermediate_logits import SkipIntermediateLogitsEngine
from submission import make_engine


class DummyTarget:
    pass


def test_judge_variants_map_to_expected_policies():
    context = SimpleNamespace(target=DummyTarget(), device="cpu", max_active=8, eos_id=0)
    optimized = make_engine(context, "optimized")
    ablation = make_engine(context, "ablation")
    assert isinstance(optimized, SkipIntermediateLogitsEngine)
    assert not isinstance(ablation, SkipIntermediateLogitsEngine)
    assert optimized.prefill_chunk_size == 128
    assert optimized.max_decodes_per_step == 4
    assert optimized.last_token_logits_only is True
    assert ablation.max_decodes_per_step == 4
    assert ablation.last_token_logits_only is True
    assert ablation.prefill_chunk_size == 128
    assert optimized.max_active == ablation.max_active == 8
    assert make_variant(context, "baseline", 3).max_decodes_per_step is None
    assert make_variant(context, "optimized", 3).last_token_logits_only is True
    assert make_variant(context, "optimized", 3).max_decodes_per_step == 3
    assert make_variant(context, "ablation", 3).last_token_logits_only is True
