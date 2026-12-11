# CredMoE: Auditable routing in mixture-of-experts language models

Code for the manuscript

> Lizhi Guo. *Auditable Routing in Mixture-of-Experts Language Models: A Measurement Protocol and a Credential-Based Case Study.* Manuscript, 2026.

The paper asks what a routing record (the selected experts and their weights) must satisfy to serve as an audit trail, and separates three properties: completeness, readability and faithfulness. The repository contains:

- **Router** (`src/credmoe/moe_layer.py`, `credential.py`, `routing.py`, `entmax.py`, `model.py`): CredMoE, a credential-based router. A token's hidden state is projected and layer-normalised into a credential, matched against per-expert keys by temperature-scaled cosine similarity, and the top-$k$ scores are turned into weights. It is a re-parameterisation of top-$k$ gating and replaces the MoE block of Qwen1.5-MoE-A2.7B, Mixtral-8x7B-v0.1 and other models whose MoE block uses the same interface.
- **Training** (`src/credmoe/train/`): router-only training with the experts frozen. `train_lm.py` trains CredMoE, `train_topk_baseline.py` a re-initialised top-$k$ gate, and `train_supervised.py` / `train_hard_supervised.py` the task-supervised routers of the safety case study.
- **Measurement protocol** (`src/credmoe/eval/`). `eval_audit_unified.py` computes, for any router and on the same held-out tokens, perplexity, routing statistics, load balance, the agreement between recorded weights and actual contributions, and an audit-trail dump. `eval_causal_removal.py` checks whether the recorded quantities predict the effect of removing an expert on the model's prediction, and `bootstrap_causal.py` turns its per-pair output into confidence intervals. `eval_hellaswag_acc.py` scores HellaSwag by scoring only the ending tokens. `eval_probe_safety.py` runs the safety case study together with its hidden-state probe baseline. The other files are earlier-stage scripts kept for reference.
- **Data preparation**: `prepare_data.py` (Wikitext-103 training chunks), `prepare_data_full.py` (full training set and the official validation split) and `prepare_safety_data.py` (adversarial harmful and benign prompt pairs from WildJailbreak).

## Requirements

Python 3.10, PyTorch 2.10 (CUDA 12.8 build), `transformers` 5.20.2, `datasets` 5.2.0 and `accelerate`.

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.20.2 datasets==5.2.0 accelerate
pip install -e src --no-build-isolation
```

## Usage

**1. Prepare the data**

```bash
python prepare_data.py data                      # data/wikitext103.txt
head -n 40000 data/wikitext103.txt > data/wikitext103_40k.txt
python prepare_data_full.py --out_dir data       # full training set and official validation split
python prepare_safety_data.py 200 data           # 200 harmful and 200 benign prompts
```

**2. Train a router**

The example trains CredMoE on Qwen1.5-MoE-A2.7B for three epochs on the first 40,000 chunks, as in the paper.

```bash
python src/credmoe/train/train_lm.py --model_name Qwen/Qwen1.5-MoE-A2.7B \
  --data_path data/wikitext103_40k.txt --output_dir outputs/credmoe \
  --credential_dim 64 --top_k 4 --mode soft_topk --tau 0.5 --learning_rate 2e-4 \
  --num_train_epochs 3 --max_length 512 --per_device_train_batch_size 4 --gradient_accumulation_steps 4
```

Use `train_topk_baseline.py` with `--reinit_gate` for the re-initialised top-$k$ gate. On Mixtral-8x7B-v0.1 pass `--top_k 2`. The backbone is loaded with `device_map="auto"`; set the environment variable `CREDMOE_MAX_MEM` (for example `27GiB`) to the memory available on each GPU.

**3. Audit a router**

```bash
python src/credmoe/eval/eval_audit_unified.py --name credmoe --router credmoe \
  --model_name Qwen/Qwen1.5-MoE-A2.7B --checkpoint outputs/credmoe/final/credmoe_weights.pt --tau 0.5 \
  --val_file data/wikitext103_valid.txt --skip 0 --n_seqs 256 --n_faith 64
```

`--router original` audits the pre-trained gate and `--router hard_topk --hard_checkpoint <file>` a trained gate, on the same tokens.

**4. Further evaluations**

```bash
python src/credmoe/eval/eval_hellaswag_acc.py --name original --router original --limit 1000
python src/credmoe/eval/eval_probe_safety.py    # paths to the checkpoints and fingerprint files are script arguments

# Expert removal: run in single precision (in bf16 the numerical noise of a batched forward pass is as large
# as the effect of removing one expert); the default of one perturbed position per forward pass must be kept.
CREDMOE_DTYPE=float32 python src/credmoe/eval/eval_causal_removal.py --name credmoe --router credmoe \
  --checkpoint outputs/credmoe/final/credmoe_weights.pt --tau 0.5 --val_file data/wikitext103.txt --skip 40000 \
  --out_dir outputs/audit/causal
python src/credmoe/eval/bootstrap_causal.py --pairs outputs/audit/causal/credmoe_causal_pairs.npz \
  --out outputs/audit/causal/credmoe_causal_boot.json
```

## License

MIT, see `LICENSE`.
