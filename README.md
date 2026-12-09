## Training Command (FUNSD+ 10-Epoch)

The first run downloads and caches splits under `./cache/`, which subsequent runs reuse automatically:

```bash
python run_funsd_plus_ablation.py \
  --dataset funsd_plus \
  --epochs 10 \
  --batch_size 4 \
  --max_len 1024 \
  --seeds 42 43 44 45 46 \
  --output_dir ./runs_funsd_plus_ep10 \
  --reports_dir ./reports_funsd_plus_ep10
```