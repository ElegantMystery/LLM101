# LLM101

LLM101 is a proposed **16-week curriculum** for software engineers who have built applications and want to understand language models from first principles. Plan on **5–8 hours per week** to build, train, debug, evaluate, and explain a small language model.

## First experiment — how much context does a model need?

Make a training set with the same number of copies of each example.

- “Skip rice. Choose” → `pasta`
- “Skip pasta. Choose” → `rice`

1. Lowercase the prompts and strip punctuation. Count the targets for each final word and predict the most frequent target, breaking ties consistently. Both prompts end in `choose`, so a last-word-only model cannot beat **50% top-1 accuracy** on this balanced pair.
2. Use the last two words as the lookup key. The keys `rice choose` and `pasta choose` let the model memorize both answers. Score it on the same pair.
3. Without retraining, insert “now” before “choose” in both prompts. Use the same fallback prediction for unseen keys. Both keys are now `now choose`. Score the model again. Which word did it need to see to get both answers right?

## Roadmap

### Intuition → Mathematics → Implementation → Experiment → Paper

Start with a prediction, derive the math, implement the core operations and architecture yourself, and test the prediction. Then read a paper to see how its authors tackled the same question.

The exercises and deliverables below are planned. Each chapter will include guided exercises, starter code, tests, feedback, and criteria for completion.

| Weeks | Topic | Concepts | Planned deliverable |
| --- | --- | --- | --- |
| 1–2 | Neural network foundations | Gradients, backpropagation, loss, optimization | Build a tiny autograd engine. |
| 3–4 | Language modeling | Tokenization, embeddings, next-token prediction, perplexity | Build bigram and multilayer perceptron (MLP) language models. |
| 5–7 | Transformers | Self-attention, causal masking, positional encoding, residual connections, normalization | Implement a GPT-style decoder from scratch in PyTorch. |
| 8–9 | Pretraining | Data preparation, training stability, scaling laws | Train a GPT with 1–10 million parameters and save checkpoints. |
| 10–11 | Modern architectures | Rotary position embeddings (RoPE), grouped-query attention (GQA), KV caching, mixture of experts (MoE), multi-head latent attention (MLA) | Run controlled comparisons by changing one architectural choice at a time. |
| 12–14 | Post-training | Supervised fine-tuning (SFT), low-rank adaptation (LoRA), direct preference optimization (DPO), reinforcement learning, group relative policy optimization (GRPO) | Fine-tune a small instruction-following model and explore preference and reward methods. |
| 15–16 | Research and evaluation | Ablations, generalization, compute efficiency | Produce a reproducible experiment and a research report. |

## Reading guide

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — How does a decoder use attention while keeping future tokens hidden?
- [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556) — How should a fixed compute budget be split between model size and training tokens?
- [TinyStories](https://arxiv.org/abs/2305.07759) — What can a very small model learn from a deliberately simple dataset?
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — How do MLA and MoE affect memory use and computation per token?
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — How does GRPO use a group of candidate answers to estimate relative rewards?
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — How do reinforcement learning and supervised examples shape reasoning behavior?

## Compute

Start on a Mac mini for development, debugging, and small experiments. Before training or fine-tuning on an RTX 4070 Ti, check available VRAM and measure peak memory use with a short trial. Consider cloud compute only if measured memory needs or projected training time exceed your local budget.

## NeuNeu-inspired capstone

**Can the first 20% of a training run predict final model quality?**

Train several small Transformers and record validation loss and downstream performance at each checkpoint. Split entire runs into training and held-out sets. Fit a forecasting model using only the first 20% of each run as inputs and the final scores as targets. On held-out runs, freeze predictions before inspecting later measurements. Compare forecast errors against simple baselines such as carrying the latest score forward or extrapolating a straight line from early checkpoints.
