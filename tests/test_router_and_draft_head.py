#!/usr/bin/env python3
"""Single-GB10 verification of BF16->FP32 router and NVFP4 draft lm_head (release/exact)."""
import importlib.util
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    LoadConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
    reduced_quantized_lm_head_copy,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig


def main() -> None:
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    device = torch.device("cuda")

    # Verify removed modules are absent
    assert importlib.util.find_spec(
        "vllm.models.mistral.mistral_large5.nvidia.sm121_fp8_decode"
    ) is None, "sm121_fp8_decode must be absent on release/exact"
    assert importlib.util.find_spec(
        "vllm.models.mistral.mistral_large5.nvidia.sm121_w4a16_decode"
    ) is None, "sm121_w4a16_decode must be absent on release/exact"
    print("PASS 0: Removed MXFP8/W4A16 decode modules confirmed absent")

    # Verify FP8 draft head option is removed and only nvfp4 is accepted
    os.environ["VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT"] = "fp8"
    spec_fp8 = SimpleNamespace(
        draft_lm_head_quantization=None, use_local_argmax_reduction=False
    )
    EagleSpeculatorConfig.apply_options(spec_fp8)
    assert spec_fp8.draft_lm_head_quantization is None
    os.environ["VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT"] = "nvfp4"
    spec_nvfp4 = SimpleNamespace(
        draft_lm_head_quantization=None, use_local_argmax_reduction=False
    )
    EagleSpeculatorConfig.apply_options(spec_nvfp4)
    assert spec_nvfp4.draft_lm_head_quantization == "nvfp4"
    print("PASS 1: VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT accepts nvfp4 only")

    os.environ["VLLM_MISTRAL5_SM121_ROUTER_BF16"] = "1"
    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29598"

    vllm_config = VllmConfig.__new__(VllmConfig)
    vllm_config.model_config = type(
        "MC",
        (),
        {
            "dtype": torch.bfloat16,
            "head_dtype": torch.float32,
            "is_moe": True,
            "is_multimodal_model": False,
            "multimodal_config": None,
            "quantization_config": None,
        },
    )()
    vllm_config.parallel_config = ParallelConfig(tensor_parallel_size=1)
    vllm_config.device_config = DeviceConfig("cuda")
    vllm_config.load_config = LoadConfig()
    vllm_config.quant_config = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
    vllm_config.cache_config = type("CC", (), {"block_size": 16})()
    vllm_config.scheduler_config = type(
        "SC", (), {"max_num_batched_tokens": 2048, "max_num_seqs": 8}
    )()
    vllm_config.compilation_config = CompilationConfig(custom_ops=["all"])
    vllm_config.kernel_config = type(
        "KC", (), {"linear_backend": "auto", "linear_backend_per_quant": None}
    )()

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, distributed_init_method="env://", local_rank=0
        )
        initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

        # 2. Verify non-expert linears stay UnquantizedLinearMethod (even if ONLINE_MXFP8 set)
        os.environ["VLLM_MISTRAL5_ONLINE_MXFP8"] = "1"
        qcfg = MistralBf16Mxfp4Mxfp8RoutedExpertsConfig()
        lin = ReplicatedLinear(
            5632, 1536, bias=False, quant_config=qcfg, prefix="language_model.model.layers.0.mlp.down"
        )
        assert isinstance(lin.quant_method, UnquantizedLinearMethod)
        os.environ.pop("VLLM_MISTRAL5_ONLINE_MXFP8", None)
        print("PASS 2: Non-expert linears stay exact BF16 UnquantizedLinearMethod")

        # 3. GateLinear SM121 BF16->FP32 (ll_bf16 M<=4, SM121 BF16 GEMV M=5..8, cuBLAS M>8)
        gate = GateLinear(
            5632,
            512,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix="model.layers.12.mlp.gate",
        ).to(device)
        assert gate.weight.dtype == torch.bfloat16
        assert gate.allow_ll_bf16_gemm and gate.ll_bf16_max_tokens == 4
        assert gate._use_sm121_bf16_decode
        gate.weight.data.normal_(0, 5632**-0.5)
        for m in [1, 4, 5, 6, 8, 512]:
            x = torch.randn(m, 5632, device=device, dtype=torch.bfloat16)
            ref = F.linear(x.float(), gate.weight.float())
            out, _ = gate(x)
            assert out.dtype == torch.float32
            maxd = (ref - out).abs().max().item()
            assert maxd < 5e-4, f"GateLinear M={m} maxd={maxd}"
            print(f"  PASS 3: GateLinear M={m:3d}: dtype={out.dtype} max_abs_diff={maxd:.2e}")

        # 4. Exact BF16 target lm_head + NVFP4 draft lm_head (full + FR-Spec 96K)
        target_head = ParallelLMHead(
            131072,
            5632,
            params_dtype=torch.bfloat16,
            quant_config=qcfg,
            prefix="language_model.lm_head",
        ).to(device)
        assert isinstance(target_head.quant_method, UnquantizedLinearMethod)
        target_head.weight.data.normal_(0, 5632**-0.5)
        lp = LogitsProcessor(131072)
        assert lp.head_dtype == torch.float32 and lp._use_sm121_bf16_decode

        x1 = torch.randn(1, 5632, device=device, dtype=torch.bfloat16)
        x4 = torch.randn(4, 5632, device=device, dtype=torch.bfloat16)
        ref4 = F.linear(x4.float(), target_head.weight.float())
        got4 = lp(target_head, x4)
        assert got4.dtype == torch.float32
        assert (got4 - ref4).abs().max().item() < 5e-4
        print("  PASS 4a: Target lm_head exact BF16->FP32 via SM121 BF16 GEMV")

        dhead = quantized_lm_head_copy(target_head, "nvfp4")
        out1 = lp(dhead, x1)
        out4 = lp(dhead, x4)
        assert out1.dtype == torch.float32 and out4.dtype == torch.float32
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = lp(dhead, x1)
        g.replay()
        torch.cuda.synchronize()
        cos = F.cosine_similarity(ref4.reshape(-1), out4.reshape(-1), dim=0).item()
        assert cos > 0.99, f"NVFP4 draft lm_head cos={cos}"
        print(f"  PASS 4b: NVFP4 draft lm_head (full): cos={cos:.6f}, dtype={out4.dtype}")

        sub_ids = torch.arange(0, 98304, dtype=torch.int64)
        fr_head = reduced_quantized_lm_head_copy(
            target_head, "nvfp4", token_ids=sub_ids
        )
        top_toks, top_probs = lp.get_top_tokens_and_confidence(fr_head, x1)
        assert top_toks.shape == (1,) and top_probs.shape == (1,)
        assert 0 <= int(top_toks.item()) < 98304
        print("  PASS 4c: FR-Spec 96K NVFP4 draft lm_head + top_tokens_and_confidence")

        # 5. Default-OFF check
        for k in (
            "VLLM_MISTRAL5_SM121_ROUTER_BF16",
            "VLLM_MISTRAL5_SM121_BF16_DECODE",
            "VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT",
        ):
            os.environ.pop(k, None)
        stock_gate = GateLinear(
            5632,
            512,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix="model.layers.12.mlp.gate",
        )
        assert stock_gate.weight.dtype == torch.float32
        assert not stock_gate.allow_ll_bf16_gemm and not stock_gate._use_sm121_bf16_decode
        print("  PASS 5: All flags unset -> stock FP32 GateLinear")

    print("\nALL EXACT ROUTER + NVFP4 DRAFT HEAD TESTS PASSED!")


if __name__ == "__main__":
    main()
