"""测算 int8 MQA logits 的实际算力 (TOPS)。

算力 = 总运算次数 / 耗时
    - 矩阵乘部分: 2 * seq_len * num_heads * head_dim * seq_len_kv
    - epilogue(加权求和): 2 * seq_len * num_heads * seq_len_kv (head_dim 大时可忽略)

用法:
    python tests/bench_int8_mqa_logits.py
"""
import torch
import deep_gemm


def per_row_quantize_int8(x):
    amax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-4)
    scale = amax / 127.0
    return torch.round(x / scale).clamp(-128, 127).to(torch.int8), scale.squeeze(1)


def bench(seq_len, seq_len_kv, num_heads, head_dim, warmup=10, iters=100):
    torch.manual_seed(0)
    q_float = torch.randn(seq_len, num_heads, head_dim, device='cuda')
    kv_float = torch.randn(seq_len_kv, head_dim, device='cuda')
    q_int8 = q_float.to(torch.int8)
    kv_int8, kv_scale = per_row_quantize_int8(kv_float)
    weights = torch.randint(-128, 127, (seq_len, num_heads), device='cuda', dtype=torch.int8)
    ks = torch.zeros(seq_len, dtype=torch.int, device='cuda')
    ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int, device='cuda')

    def run():
        return deep_gemm.fp8_fp4_mqa_logits(
            q=(q_int8, None), kv=(kv_int8, kv_scale),
            weights=weights, cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
            clean_logits=False, max_seqlen_k=0, logits_dtype=torch.int)

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run()
    end.record()
    torch.cuda.synchronize()

    t = start.elapsed_time(end) / 1000.0 / iters  # 秒
    mac_gemm = seq_len * num_heads * head_dim * seq_len_kv
    mac_epilogue = seq_len * num_heads * seq_len_kv
    ops = 2 * (mac_gemm + mac_epilogue)
    tops = ops / t / 1e12

    print(f'seq_len={seq_len:5d}  seq_len_kv={seq_len_kv:5d}  heads={num_heads:2d}  '
          f'head_dim={head_dim:3d}  ->  耗时 {t*1e6:8.1f} us,  算力 {tops:7.1f} TOPS')
    return tops


if __name__ == '__main__':
    print('=== int8 MQA logits 实际算力 ===')
    # 从小到大多组尺寸，观察算力随规模的变化（小矩阵利用率低，大矩阵趋近峰值）
    for seq in [512, 1024, 2048, 4096, 8192]:
        bench(seq, seq, 32, 64)
