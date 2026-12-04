# Causal LM with NDS-based Muon teleportation

This is a separate NDS-style implementation, modeled on the supplied `vit_nds` folder. It has no `criteria/` directory: the only teleportation score is the joint Q/K directional-curvature score.

## Files

- `model.py`: custom GPT-2-style model plus scratch-initialized Llama 3.2 / Qwen2.5 adapters.
- `datamodule.py`: same WikiText tokenizer and fixed-length next-token data pipeline as the normal LM folder.
- `muon.py`: same single-device Muon + auxiliary AdamW optimizer.
- `teleport.py`: GQA-aware function-preserving Q/K candidates, joint Q/K Hessian-vector products, candidate selection, and momentum-state transport.
- `train.py`: matching step-based training entry point; `--tele-method nds` is the only non-baseline teleportation method.

## NDS score

For every candidate, this implementation:

1. Deep-copies the live model and applies a function-preserving Q/K transform.
2. Computes the same minibatch loss and Q/K gradients at the candidate parameters.
3. Transports the existing Q/K Muon momentum buffers to candidate coordinates.
4. Forms the matching EMA or Nesterov direction and applies the same Newton-Schulz-5 transform and aspect-ratio multiplier used by the Muon optimizer.
5. Concatenates the selected Q/K directions into the joint vector `z` and computes

   `NDS(candidate) = z^T H_QK z / ||z||_2^2`.

   The HVP is joint across all selected Q/K matrices, retaining Q/K and cross-layer Hessian blocks. `z` is the Muon direction before learning-rate scaling and decoupled weight decay; Q/K biases are not part of `z` because they belong to the auxiliary AdamW group. The candidate with the smallest score is selected; identity is included and wins exact ties. Only the winning transform is committed. The Q/K Muon momentum buffers are transported, and transformed Q/K bias AdamW states are cleared.

For Llama 3.2 and Qwen2.5, Q and K output widths differ because of grouped-query attention. The candidate construction therefore shares one RoPE-commuting map between each KV head and its corresponding query-head group, while constructing separate square Q and K transforms. This is required for the symmetry to preserve attention exactly. The HF RoPE implementation uses split-half coordinate pairs.

For the custom GPT-2-style model, its native RoPE/APE candidate families are used. HVP evaluation switches custom attention to an explicit eager implementation; HF backbones are initialized with eager attention. Candidate search restores the training RNG state after evaluation.

## Run

Prepare local WikiText-103 files as described in the repository's `data_wkt103.sh` script. Run from the repository root:

```bash
python src/lm_nds/train.py \
  --model-name qwen2.5-1.5b \
  --data-dir "$HOME/data/wt103" --dataset-source local \
  --block-size 256 --batch-size 1 --eval-batch-size 1 \
  --amp-dtype bfloat16 \
  --opt muon --lr 0.001 --adam-lr 3e-5 --momentum 0.9 \
  --tele-method nds --tele-att 1 --tele-mlp 0 \
  --tele-layer last --tele-candidates 4 \
  --tele-low 0.9 --tele-high 1.1 --tele-sign 0 \
  --tele-batch 4 --tele-interval 20000 --tele-start-step 501 \
  --devices cuda:0 --wandb-mode online \
  --save-dir ./checkpoints-lm-nds
```

### Practical constraints

- `--tele-candidates` includes identity. `4` means identity plus three non-identity candidates.
- Use `--tele-layer last` initially for 1B–3B models. `all` includes Q/K matrices from every decoder layer and makes HVP evaluation much more expensive.
- Keep `--tele-batch` and `--tele-candidates` small initially. Each candidate requires a forward pass, first-order gradients, and a second-order HVP.
- Do not enable `--gradient-checkpointing` for NDS: double-backward compatibility is not guaranteed by all checkpointing implementations.
- Use `--opt muon`; NDS needs Muon momentum buffers for the Q/K matrices.
- Scratch initialization is the default. `--pretrained-init` explicitly loads pretrained weights and should not be used for scratch experiments.
- Llama 3.2 is gated on Hugging Face; accept the model terms and authenticate with a Hugging Face token before requesting its config/tokenizer.

The supported model aliases are `gpt2`, `llama3.2-1b`, `llama3.2-3b`, `qwen2.5-0.5b`, `qwen2.5-1.5b`, and `qwen2.5-3b`.
