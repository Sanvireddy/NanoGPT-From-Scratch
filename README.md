# NanoGPT from Scratch

A character-level GPT built entirely in PyTorch, following Andrej Karpathy's
[_"Let's build GPT from scratch"_](https://www.youtube.com/watch?v=kCc8FmEb1nY) tutorial.
Every architectural decision is explained, every line of code is documented,
and the implementation is structured to be a living learning resource.

---

## Project Overview

This notebook implements a miniature but fully functional GPT model trained to
generate Shakespeare-style text — one character at a time. It is not designed to
be a production system. It is designed to be **read**, **understood**, and **modified**
by anyone learning how large language models work from the ground up.

The implementation deliberately avoids third-party deep learning libraries (no HuggingFace,
no `einops`). Every tensor operation is written explicitly so you can trace the shape
of data through every layer.

---

## What is Implemented

The notebook is structured as a progressive build-up:

| Section                   | What it Covers                                                              |
| ------------------------- | --------------------------------------------------------------------------- |
| **Setup**                 | Imports, device detection, reproducibility seed                             |
| **Dataset**               | Download and load Tiny Shakespeare (~1 M characters)                        |
| **Tokenisation**          | Character-level vocabulary, encode/decode functions                         |
| **Data Pipeline**         | Train/val split, context windows, vectorised batch sampler                  |
| **Version 1 — Bigram LM** | Simplest possible baseline: no context, just token → next-token lookup      |
| **Towards Attention**     | Three implementations of context aggregation (loop → matrix mult → softmax) |
| **Self-Attention**        | Query, Key, Value projections; scaled dot-product attention; causal masking |
| **Full GPT (NanoGPT)**    | `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, `GPTLanguageModel`    |
| **Training Loop**         | AdamW optimiser; periodic loss estimation on train and val splits           |
| **Text Generation**       | Autoregressive sampling with multinomial sampling                           |
| **Summary**               | Concept table and suggested extensions                                      |

---

## Concepts Covered

### Tokenisation

- Character-level vocabulary construction
- Encode / decode pipelines
- Why `vocab_size` matters for model capacity

### Embeddings

- **Token embeddings**: map discrete token IDs to continuous vectors
- **Positional embeddings**: inject sequence order into the model
- Why we need both, and how they are summed

### Self-Attention

- Bag-of-words aggregation as a stepping stone
- Matrix-multiplication trick with lower-triangular weight matrix
- **Query, Key, Value** projections and their intuitive meaning
- Scaled dot-product attention: $\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$
- **Causal (autoregressive) masking** via `-inf` fill + softmax
- Why scaling by $\sqrt{d_k}$ stabilises gradients

### Multi-Head Attention

- Running $h$ attention heads in parallel
- Each head specialises in different token relationships
- Concatenating and projecting head outputs back to `n_embd`
- Head size = `n_embd / num_heads`

### Feed-Forward Network

- Per-token MLP applied independently at every position
- 4× expansion factor from the original Transformer paper
- ReLU non-linearity and projection back to `n_embd`

### Transformer Block

- **Pre-LayerNorm** design (normalise before sublayer)
- **Residual connections** (`x = x + sublayer(x)`) for gradient flow
- Communication (attention) followed by computation (MLP)

### Training

- **Cross-entropy loss** for next-token prediction
- **AdamW** optimiser with weight decay
- **Dropout** for regularisation
- Stable loss estimation using `@torch.no_grad()` and `model.eval()`

### Generation

- Autoregressive sampling loop
- Multinomial sampling from the predicted probability distribution
- Why we sample rather than take `argmax` (diversity vs. determinism)
- Context cropping to `block_size` during generation

---

## Technologies Used

| Library              | Version | Purpose                                 |
| -------------------- | ------- | --------------------------------------- |
| **Python**           | 3.10+   | Core language                           |
| **PyTorch**          | 2.x     | Neural network framework                |
| **Jupyter Notebook** | —       | Interactive execution and documentation |

No external ML libraries are required. The model is built entirely from PyTorch primitives.

---

## How to Run

### 1. Clone / download the project

```bash
git clone <your-repo-url>
cd nanogpt-from-scratch
```

### 2. Install dependencies

```bash
pip install torch jupyter
```

> GPU is **not required**. The full training run completes on a CPU in a few minutes
> with the default hyperparameters (5 000 steps, batch size 64, block size 256).
> On a CUDA GPU it runs significantly faster.

### 3. Launch the notebook

```bash
jupyter notebook NanoGPT_from_Scratch.ipynb
```

### 4. Run all cells

The first code cell downloads `input.txt` automatically via `wget`.
Run cells in order from top to bottom. Each section builds on the previous one.

---

## Learning Goals

After working through this notebook you will understand:

- How a language model is formulated as a next-token prediction problem
- How character-level tokenisation works and why vocabulary size matters
- The role of token and positional embeddings
- How self-attention computes data-dependent context aggregation
- Why causal masking is necessary for autoregressive generation
- How multi-head attention allows the model to specialise across different aspects of language
- Why residual connections and layer normalisation are essential for deep networks
- How to write a clean PyTorch training loop with loss monitoring

---

## Project Structure

```
nanogpt-from-scratch/
├── NanoGPT_from_Scratch.ipynb   ← Main notebook (read this!)
├── README.md                    ← This file
└── input.txt                    ← Downloaded automatically by the first notebook cell
```

---

## Sample Output

After training for 5 000 steps the model generates text like:

```
KING RICHARD:
The noble heart of blood and sorrow's day,
Where is the world that she hath left the war?

GLOUCESTER:
I will not stay the matter of the land,
That thou hast made the world's great cause to be
The sorrow of the king's great power of Rome.
```

The model has learned basic English spelling, punctuation, line breaks, and
character dialogue formatting — all from scratch with ~10 M parameters.

**Training curve (approximate):**

|  Step | Train Loss | Val Loss |
| ----: | ---------: | -------: |
|     0 |       4.27 |     4.27 |
|   500 |       2.01 |     2.08 |
| 1 000 |       1.78 |     1.92 |
| 2 500 |       1.58 |     1.79 |
| 5 000 |       1.48 |     1.72 |

> Results vary slightly depending on hardware and PyTorch version.
