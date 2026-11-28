import csv
import json
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

from benchmark import LLAMA_SHAPES
from int4_inference.grouped import group_matmul
from int4_inference.matmul import matmul
from int4_inference.quant import quantize


@torch.inference_mode()
def main():
    output = Path('results/h100-controls/grouped-paired')
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for n, k in LLAMA_SHAPES:
        weights = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) * 0.02
        groups = weights.float().reshape(n, -1, 128)
        scales = groups.abs().amax(dim=2) / 7
        scales = torch.where(scales > 0, scales, 1)
        codes = (torch.floor(groups / scales[:, :, None] + .5).clamp(-8, 7) + 8).byte().reshape(n, k)
        packed = codes[:, ::2] | codes[:, 1::2] << 4
        row_packed, row_scale = quantize(weights)
        restored = (codes.float().reshape(n, -1, 128) - 8) * scales[:, :, None]
        for m in (128, 512, 2048):
            x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
            reference = x.float() @ restored.reshape(n, k).T
            row = dict(m=m, n=n, k=k, packed_bytes=packed.nbytes, scale_bytes=scales.nbytes)
            row_ms, row_p20, row_p80 = do_bench(
                lambda: matmul(x, row_packed, row_scale), quantiles=(.5, .2, .8))
            row.update(row_ms=row_ms, row_p20_ms=row_p20, row_p80_ms=row_p80)
            for name, pre in (('partial', False), ('prescaled', True)):
                fn = lambda: group_matmul(x, packed, scales, 128, pre)
                err = ((fn().float() - reference).norm() / reference.norm()).item()
                if err >= .005:
                    raise RuntimeError((m, n, k, name, err))
                ms, p20, p80 = do_bench(fn, quantiles=(.5, .2, .8))
                row.update({name + '_ms': ms, name + '_p20_ms': p20, name + '_p80_ms': p80, name + '_error': err})
                row[name + '_over_row'] = ms / row_ms
            rows.append(row)
            print(row, flush=True)
    with (output / 'matmul.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0]); writer.writeheader(); writer.writerows(rows)
    (output / 'environment.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__, note='shared GPU'), indent=2) + '\n')


if __name__ == '__main__':
    main()
