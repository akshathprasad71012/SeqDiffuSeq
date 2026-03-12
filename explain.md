# Implementing Mixed Space Diffusion (DiffuSeq-v2)

This document provides a comprehensive guide for implementing **Mixed Space Diffusion** into any diffusion-based sequence-to-sequence or text generation codebase. 

Mixed Space Diffusion bridges the gap between continuous diffusion models (which operate on Gaussian noise in a continuous embedding space) and discrete diffusion models (which use absorbing states like `[MASK]`). It achieves this by introducing a **soft, learnable absorbing state** and a **joint noise addition process**.

By following this guide, an LLM can parse a target repository's structure (via `repo.md`) and autonomously apply these architectural and mathematical changes to a different codebase, regardless of its specific framework or model architecture.

## 1. Core Concepts and Objectives

*   **Continuous vs. Discrete Space:** Text is inherently discrete. Continuous diffusion models embed tokens into a continuous space and add Gaussian noise. However, this creates a mismatch since intermediate noisy states don't correspond to real text.
*   **Soft Absorbing State (`mean_embed`):** Instead of using a discrete `[MASK]` token, we define a continuous "landmark" vector in the embedding space. This vector acts as an absorbing state towards which embeddings can jump.
*   **Mixed Forward Process:** During training, we do not simply add Gaussian blur to embeddings; we simultaneously, probabilistically replace some tokens with the `mean_embed`. This joint noise better models text corruption and semantic loss.
*   **Fast ODE Sampling:** By smoothing and regularizing the space with the soft mask, we remove the need for harsh heuristics like value clamping. This unlocks the ability to use fast mathematical ODE solvers like **DPM-Solver++**, drastically reducing the number of sampling steps (e.g., from 2000 to <10).

---

## 2. Step-by-Step Implementation Guide

To implement this in a new repository, locate the corresponding files based on their functional descriptions in the target `repo.md`.

### Phase A: The Soft Absorbing State

**Goal:** Introduce a learnable vector that represents the absorbing state in the embedding space.

1.  **Locate the Model Architecture File:** Find the file defining the core neural network (e.g., Transformer, U-Net) that predicts the noise or $x_0$.
2.  **Add `mean_embed` Parameter:**
    *   In the model's initialization (`__init__`), add a new learnable parameter:
        ```python
        # Ensure it has the same dimensionality as the input token embeddings
        self.mean_embed = nn.Parameter(torch.randn(embedding_dim))
        nn.init.normal_(self.mean_embed, mean=0, std=embedding_dim ** -0.5)
        ```
    *   Ensure this parameter is properly registered and moved to the correct device alongside the model.

### Phase B: The Mixed Forward Process (`q_sample`)

**Goal:** Modify the diffusion forward process to apply both Gaussian noise and discrete absorbing noise.

1.  **Locate the Diffusion Logic File:** Find the file that handles the forward noise addition (often containing a function named `q_sample`, `forward_diffusion`, `add_noise`, or similar).
2.  **Update the Noising Logic:**
    *   When calculating $x_t$ (the noisy embedding at timestep $t$), first apply standard Gaussian noise, but center the scaling around the `mean_embed` if it is being used:
        $$x_t = \sqrt{\bar{\alpha}_t} (x_0 - mean\_embed) + \sqrt{1 - \bar{\alpha}_t} \epsilon + mean\_embed$$
    *   *Apply Discrete Noise:* Calculate a mask replacement probability proportional to the current noise level (e.g., $\sqrt{1 - \bar{\alpha}_t} \times denoise\_rate$). Generate a random Bernoulli mask of the same shape as the input sequence.
    *   Where the mask triggers, replace the Gaussian-noised $x_t$ with the exact `mean_embed`.
    *   *Example Pseudo-code:*
        ```python
        # 1. Standard Gaussian step (centered on mean_embed)
        x_t = sqrt_alpha_bar * (x_start - mean_embed) + sqrt_one_minus_alpha_bar * noise + mean_embed
        
        # 2. Discrete step
        mask_rate = sqrt_one_minus_alpha_bar * denoise_rate
        random_mask = torch.bernoulli(mask_rate).bool()
        
        # 3. Apply discrete absorbing state
        x_t = torch.where(random_mask, mean_embed, x_t) 
        ```

### Phase C: Training Loss Regularization

**Goal:** Prevent the `mean_embed` from drifting infinitely far away from the actual token embeddings.

1.  **Locate the Loss Calculation:** Find where the MSE or NLL loss is calculated for the diffusion model's training loop.
2.  **Add L2 Regularization:**
    *   Add a penalty term based on the L2 norm of the `mean_embed`.
    *   *Formula:* `loss = original_loss + reg_rate * L2_norm(mean_embed)`
    *   *Example Pseudo-code:*
        ```python
        if hasattr(model, 'mean_embed') and model.mean_embed is not None:
            l2_penalty = reg_rate * model.mean_embed.norm(p=2).sum()
            loss = loss + l2_penalty
        ```

### Phase D: Sampling Enhancements

**Goal:** Inject discrete noise during reverse generation and ensure consistency between training and inference.

1.  **Locate the Reverse Sampling Logic (`p_sample` / `sample_loop`):** Find the function responsible for iteratively denoising the sequence step-by-step.
2.  **Inject Discrete Noise during Sampling:**
    *   To keep the training and sampling distributions aligned, apply the exact same discrete noise logic (masking tokens with `mean_embed`) during the reverse steps $t \to t-1$.
    *   *Example Pseudo-code in `p_sample`:*
        ```python
        # After computing the predicted sample mean for t-1
        mask_rate = noise_level_at_t * denoise_rate
        random_mask = torch.bernoulli(mask_rate).bool()
        sample = torch.where(random_mask, mean_embed, sample)
        ```
3.  **Integrate Fast Solvers (e.g., DPM-Solver++):**
    *   Because the space is now continuous but safely bounded by the `mean_embed`, aggressive value clamping is no longer strictly required.
    *   This mathematical cleanliness allows standard ODE/SDE solvers to be wrapped around the model. Implement or wrap the noise prediction model with an ODE solver framework (like DPM-Solver) to jump from $T \to 0$ in fewer steps.

### Phase E: Configuration

**Goal:** Parameterize the newly introduced mechanics.

1.  **Locate the Config or Argument Parser:** Find `config.json`, `arguments.py`, `train.py` args, or similar.
2.  **Add Parameters:**
    *   `learned_mean_embed` (boolean): Toggle the instantiation of the soft absorbing state.
    *   `denoise` (boolean): Toggle the discrete noise application in `q_sample` and `p_sample`.
    *   `denoise_rate` (float): The multiplier for the discrete noise probability (recommended default: `0.5` or `0.2`).
    *   `reg_rate` (float): The multiplier for the L2 regularization penalty (recommended default: `0.01`).

---

## 3. How an LLM Should Use This Guide on a New Repository

When tasked with implementing Mixed Space Diffusion on a target repository, follow this heuristic:

1.  **Analyze Context:** Read `repo.md` of the target repository. Understand the directory structure and identify files mapping to: Model Architecture, Diffusion Math/Loss, and the Sampling Loop.
2.  **Map Components:** Decide exactly which target file corresponds to Phase A, Phase B/C, and Phase D.
3.  **Execute Phase A:** Modify the model's initialization to define `self.mean_embed` and initialize it properly.
4.  **Execute Phase B & C:** Navigate to the diffusion mathematical logic. Inject the dual-noise logic into the forward pass (`q_sample`) and add the L2 penalty to the final loss tensor. Ensure tensor shapes align when broadcasting the `mean_embed` and `random_mask`.
5.  **Execute Phase D:** Update the generation script to include the discrete masking during denoising. If requested, wrap the model in a solver.
6.  **Execute Phase E:** Wire the new hyperparameters through the target repo's configuration system so the user can easily toggle Mixed Space Diffusion on or off.

This structured approach ensures the core mathematical and architectural shifts of Mixed Space Diffusion are seamlessly ported regardless of the underlying code semantics, naming conventions, or framework idiosyncrasies.