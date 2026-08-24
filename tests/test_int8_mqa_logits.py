import itertools
import time

import torch
import deep_gemm


# 输出量化 scale，必须与 kernel 里的 kOutScale 一致
OUT_SCALE = 1024.0

# 合法参数空间（见 csrc/apis/attention.hpp 的 SM90 int8 路径断言）
ALL_NUM_HEADS = [32, 64]                    # arch_major==9 只允许 32/64
ALL_HEAD_DIM = [32, 64, 128]                # head_dim ∈ {32, 64, 128}
ALL_SEQ_LEN = [1, 2, 3, 4, 5, 8, 16, 64]    # 覆盖 BLOCK_Q(=128/num_heads, 即 2/4) 边界
ALL_SEQ_LEN_KV = [1, 255, 256, 257, 512]    # 覆盖 BLOCK_KV(=256) 边界


def per_row_quantize_int8(x: torch.Tensor):
    """逐行量化成 int8：scale = amax / 127，返回 (int8 数据, float scale)。"""
    amax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-4)
    scale = amax / 127.0
    x_int8 = torch.round(x / scale).clamp(-128, 127).to(torch.int8)
    return x_int8, scale.squeeze(1)


def ref_int8_mqa_logits(q_int8, kv_int8, kv_scale, weights, out_scale):
    """复刻 kernel 的数值路径（float64 保证 int32 点积精确）。"""
    # [seq_len, num_heads, head_dim] @ [head_dim, seq_len_kv] -> [seq_len, num_heads, seq_len_kv]
    score = torch.einsum('mhd,nd->mhn',
                         q_int8.to(torch.float64),
                         kv_int8.to(torch.float64))
    relu = score.clamp(min=0)
    weighted = relu * weights.to(torch.float64).unsqueeze(2)  # [seq_len, num_heads, seq_len_kv]
    summed = weighted.sum(dim=1)                               # [seq_len, seq_len_kv]
    v = summed * kv_scale.to(torch.float64).unsqueeze(0)       # × scale 反量化
    return torch.round(v * out_scale).to(torch.int32)


def run_case(seq_len, seq_len_kv, num_heads, head_dim, seed=0):
    """跑单个案例，返回 max abs diff（与 float64 参考的差值）。"""
    torch.manual_seed(seed)
    q_float = torch.randn(seq_len, num_heads, head_dim, device='cuda')
    kv_float = torch.randn(seq_len_kv, head_dim, device='cuda')

    q_int8 = q_float.to(torch.int8)                      # Q：直接 cast（scale=1）
    kv_int8, kv_scale = per_row_quantize_int8(kv_float)  # KV：逐行量化 + float scale
    weights = torch.randint(-128, 127, (seq_len, num_heads), device='cuda', dtype=torch.int8)

    ks = torch.zeros(seq_len, dtype=torch.int, device='cuda')
    ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int, device='cuda')

    logits = deep_gemm.fp8_fp4_mqa_logits(
        q=(q_int8, None), kv=(kv_int8, kv_scale),
        weights=weights,
        cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
        clean_logits=False, max_seqlen_k=0,
        logits_dtype=torch.int,
    )

    ref = ref_int8_mqa_logits(q_int8, kv_int8, kv_scale, weights, OUT_SCALE)

    assert logits.dtype == torch.int32, f'expected int32 output, got {logits.dtype}'
    assert logits.shape == (seq_len, seq_len_kv), f'bad shape: {logits.shape}'
    return (logits.float() - ref.float()).abs().max().item()


def tolerance(head_dim):
    # kernel 用 float32 做 scale 乘法（参考用 float64），head_dim 越大 float32 误差越大
    return 8.0 if head_dim <= 64 else 16.0


def test_int8_mqa_logits():
    cases = list(itertools.product(ALL_NUM_HEADS, ALL_HEAD_DIM, ALL_SEQ_LEN, ALL_SEQ_LEN_KV))
    print(f'共 {len(cases)} 个案例 = {len(ALL_NUM_HEADS)} num_heads × {len(ALL_HEAD_DIM)} head_dim '
          f'× {len(ALL_SEQ_LEN)} seq_len × {len(ALL_SEQ_LEN_KV)} seq_len_kv')

    n_pass, max_diff_overall = 0, 0.0
    t0 = time.time()
    for idx, (num_heads, head_dim, seq_len, seq_len_kv) in enumerate(cases):
        try:
            diff = run_case(seq_len, seq_len_kv, num_heads, head_dim, seed=idx)
            ok = diff < tolerance(head_dim)
            n_pass += int(ok)
            max_diff_overall = max(max_diff_overall, diff)
            print(f'[{idx+1:3d}/{len(cases)}] heads={num_heads:2d} head_dim={head_dim:3d} '
                  f'seq_len={seq_len:3d} seq_len_kv={seq_len_kv:3d} -> diff={diff:.1f} '
                  f'{"PASS" if ok else "FAIL"}')
        except Exception as e:
            print(f'[{idx+1:3d}/{len(cases)}] heads={num_heads:2d} head_dim={head_dim:3d} '
                  f'seq_len={seq_len:3d} seq_len_kv={seq_len_kv:3d} -> ERROR: {e}')

    dt = time.time() - t0
    print('=' * 70)
    print(f'结果: {n_pass}/{len(cases)} 通过, 最大 diff={max_diff_overall:.2f}, 耗时 {dt:.1f}s')
    assert n_pass == len(cases), f'{len(cases) - n_pass} 个案例失败!'


if __name__ == '__main__':
    test_int8_mqa_logits()
