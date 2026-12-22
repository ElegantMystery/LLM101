# LLM101

Build language models from scratch, from backpropagation on a single number to the techniques behind modern LLMs. Over **16 weeks** at **5–8 hours a week**, you’ll train a small GPT and investigate how early you can predict its final performance.

This code-first roadmap is for programmers, CS students, software engineers moving into AI, and developers building AI applications. The exercises describe projects you can start in your own Python environment.

[Start with 1A](#1a-scalar-autograd) · [Roadmap](#roadmap) · [Reading guide](#reading-guide) · [Compute](#compute)

## Phase 0 (optional)

Are you fluent in Python? Can you write a function that counts words with a dictionary, follow a graph of linked objects, and work with vectors and matrices? Do you know what a derivative measures and what a probability means? If so, skip ahead. You won’t need prior ML or PyTorch experience.

Refresh the math as you go with the [chain rule](https://d2l.ai/chapter_preliminaries/calculus.html) in 1A, [conditional probability](https://d2l.ai/chapter_preliminaries/probability.html) in 2A, and [shapes and dot products](https://d2l.ai/chapter_preliminaries/linear-algebra.html) in 2B and 3A.

## 1A Scalar autograd

Draw the computation graph for `y = x*x + x` at `x = 2`. Use one shared node for every occurrence of `x`. Predict how a small change in that node will affect the output.

Build a tiny scalar autograd engine that records addition and multiplication and propagates gradients backward. Check your result by evaluating the expression just above and below 2. Can you get the backpropagated gradient within `1e-5` of the numerical slope? Try a graph where the input appears only once to isolate bugs.

## Roadmap

Use **Understand → Build → Investigate** for each exercise.

1. **Understand** — Sketch your intuition, predict a result, and derive the equation you’ll need.
2. **Build** — Implement the smallest version you can test. Start with plain Python and introduce PyTorch as you move to tensors.
3. **Investigate** — Change one variable, measure the effect, and read a related paper. Where does your result agree with the authors’ explanation?

| Phase | Weeks | Exercise A | Exercise B |
| --- | --- | --- | --- |
| 1 · Foundations | 1–2 | [**1A**](#1a-scalar-autograd) Build scalar autograd. Check gradients on shared inputs. | **1B** Train a small XOR network with SGD and AdamW from identical weights. Compare steps to perfect accuracy. |
| 2 · Language modeling | 3–4 | **2A** Tokenize text and build a bigram model. [Which context is missing?](#2a-context-experiment) | **2B** Train a multilayer perceptron with token embeddings. Does it beat bigram perplexity on the same held-out tokens? |
| 3 · Transformers | 5–7 | **3A** Implement causal self-attention. Change future tokens and check that earlier outputs stay fixed. | **3B** Build or resume your own mini-GPT. Train the decoder on a short text and plot next-token loss. |
| 4 · Pretraining | 8–9 | **4A** Train a 1–10M parameter GPT on TinyStories. Save checkpoints at 5%, 10%, 20%, 50%, and 100% of the token budget. Test resume by comparing the next step with uninterrupted training. | **4B** Trade model size for training tokens at similar compute. Plot validation loss and gradient norms to spot instability. |
| 5 · Modern architectures | 10–11 | **5A** Add rotary position embeddings (RoPE) and a key/value cache. Compare cached and uncached logits and decoding speed. | **5B** Implement grouped-query attention (GQA) and measure cache size. Explain how multi-head latent attention (MLA) affects memory and mixture of experts (MoE) affects active compute. |
| 6 · Post-training | 12–14 | **6A** Use low-rank adaptation (LoRA) for supervised fine-tuning on simulated tool calls. How often does the model choose the right tool and arguments? | **6B** Build preference pairs for direct preference optimization (DPO). Work through group relative policy optimization (GRPO) by hand. How do rewards within one group affect each response’s advantage? |
| 7 · Research and evaluation | 15–16 | **7A** Remove one component and repeat both conditions across matched seeds. Record the loss difference and reserve entire runs for evaluation. | **7B** Write a [reproducible forecasting report](#neuneu-inspired-capstone). Can the first 20% of training predict final loss and downstream accuracy better than simple baselines? |

## 2A Context experiment

Make a training set with the same number of copies of each example.

- “Skip rice. Choose” → `pasta`
- “Skip pasta. Choose” → `rice`

1. Lowercase the prompts and strip punctuation. Count the targets for each final word and predict the most frequent target, breaking ties consistently. Both prompts end in `choose`, so a last-word-only model cannot beat **50% top-1 accuracy** on this balanced pair.
2. Use the last two words as the lookup key. The keys `rice choose` and `pasta choose` let the model memorize both answers. Score it on the same pair.
3. Without retraining, insert “now” before “choose” in both prompts. Use the same fallback prediction for unseen keys. Both keys are now `now choose`. Score the model again. Which word did it need to see to get both answers right?

## Reading guide

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — How does a decoder use attention while keeping future tokens hidden?
- [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556) — How should a fixed compute budget be split between model size and training tokens?
- [TinyStories](https://arxiv.org/abs/2305.07759) — What can a very small model learn from a deliberately simple dataset?
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — How do MLA and MoE affect memory use and computation per token?
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — How does GRPO use a group of candidate answers to estimate relative rewards?
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — How do reinforcement learning and supervised examples shape reasoning behavior?

## Compute

Start locally on a laptop or desktop. Run a short trial with a small batch to measure peak memory and estimate training time. Reduce batch size or sequence length if needed. Consider a larger GPU or cloud compute only if the run exceeds your local budget.

## NeuNeu-inspired capstone

Record validation loss and accuracy on a fixed downstream task at each checkpoint. Split by whole training runs before fitting anything. On the training split, use measurements through 20% as inputs and final scores as targets.

Freeze predictions for held-out runs before looking at later checkpoints. Compare mean absolute error for each target against carrying the latest score forward and extrapolating a straight line from early scores. Include configurations, seeds, run splits, and rerun instructions in your report.
