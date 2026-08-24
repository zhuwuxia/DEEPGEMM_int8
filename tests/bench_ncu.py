"""供 ncu profile 用的单次 kernel 脚本（跑一次 seq_len=4096 的 int8 MQA logits）。"""
import torch
import deep_gemm

seq, heads, dim = 4096, 32, 64
q = torch.randn(seq, heads, dim, device='cuda').to(torch.int8)
kv = torch.randn(seq, dim, device='cuda').to(torch.int8)
kv_s = torch.full((seq,), 0.02, device='cuda')  # float scale（非零即可）
w = torch.randint(-128, 127, (seq, heads), device='cuda', dtype=torch.int8)
ks = torch.zeros(seq, dtype=torch.int, device='cuda')
ke = torch.full((seq,), seq, dtype=torch.int, device='cuda')

out = deep_gemm.fp8_fp4_mqa_logits(
    q=(q, None), kv=(kv, kv_s), weights=w,
    cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
    clean_logits=False, max_seqlen_k=0, logits_dtype=torch.int)
torch.cuda.synchronize()
print('done', out.shape, out.dtype)
