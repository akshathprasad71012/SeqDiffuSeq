# SeqDiffuSeq Repository Documentation

This document provides a comprehensive overview of the SeqDiffuSeq repository, detailing the directory structure and the purpose of each file, class, and function. SeqDiffuSeq is an advanced diffusion-based model for sequence-to-sequence text generation, utilizing an encoder-decoder architecture.

## Directory Structure

```text
/home/akshathp/Cornerstone/SeqDiffuSeq/
├── main.py                     # Training entry point
├── inference_main.py           # Inference and sampling entry point
├── trainer.py                  # Core training loop implementation
├── model_utils.py              # Model and diffusion initialization factory
├── tokenizer_utils.py          # Tokenizer creation and management
├── dataloader_utils.py         # Data loading and preprocessing for Seq2Seq
├── modeling_bart.py            # Customized BART backbone implementation
├── args_utils.py               # Argument parsing and default configurations
├── dpm_solver_pytorch.py       # DPM-Solver for fast sampling
├── requirements.txt            # Project dependencies
├── bleu.py                     # BLEU metric calculation script
├── rouge.py                    # ROUGE metric calculation script
├── sacre_bleu.py               # SacreBLEU evaluation script
├── attention_visualize.py      # Tool for visualizing model attentions
├── src/                        # Core library components
│   ├── controllable/           # Controllable text generation utilities
│   │   ├── classifier.py       # Classifier-guided diffusion
│   │   └── langevin.py         # Langevin dynamics for control
│   ├── modeling/               
│   │   ├── diffusion/          # Gaussian diffusion process logic
│   │   │   ├── gaussian_diffusion.py
│   │   │   ├── respace.py      # Timestep respacing for inference
│   │   │   └── rounding.py     # Discrete <-> Continuous mapping
│   │   └── predictor/          
│   │       └── transformer_model.py # TransformerNet architecture
│   └── utils/                  # Shared utilities
│       ├── dist_util.py        # Distributed training helpers
│       ├── logger.py           # Logging infrastructure
│       └── fp16_util.py        # Mixed precision utilities
├── train_scripts/              # Dataset-specific training shell scripts
└── inference_scrpts/           # Inference and evaluation shell scripts
```

---

## File Details

### Root Directory

#### `main.py`
- **Purpose**: Main entry point for training the SeqDiffuSeq model.
- **Key Functions**:
    - `main()`: Initializes distributed training, sets up loggers, creates the tokenizer, data loaders, and model/diffusion instances, then starts the training loop.

#### `inference_main.py`
- **Purpose**: Entry point for generating samples from a trained model using various solvers (DDPM, DDIM, DPM-Solver).
- **Key Functions**:
    - `main()`: Orchestrates the sampling process, including loading checkpoints and saving generated text and attention maps.
    - `save_attn(...)`: Saves model attention weights for visualization and analysis.

#### `trainer.py`
- **Purpose**: Implements the `Trainer` class which manages the training lifecycle.
- **Classes**:
    - `Trainer`: Handles microbatching, gradient clipping, EMA updates, periodic evaluation, and checkpoint saving.

#### `model_utils.py`
- **Purpose**: Factory functions for creating the model backbone and the diffusion process.
- **Key Functions**:
    - `create_model_and_diffusion(...)`: Configures and returns the Transformer model and the diffusion process based on provided arguments.
    - `create_model(...)`: Specifically initializes the `TransformerNetModel_encoder_decoder`.

#### `tokenizer_utils.py`
- **Purpose**: Handles the creation and configuration of tokenizers (BPE, byte-level, or pre-trained).

#### `dataloader_utils.py`
- **Purpose**: Provides data loading utilities tailored for sequence-to-sequence tasks.
- **Classes**:
    - `TextDataset_translation`: A PyTorch Dataset for handling source-target text pairs.
- **Key Functions**:
    - `get_dataloader(...)`: Returns a generator-wrapped DataLoader for training or evaluation.

#### `modeling_bart.py`
- **Purpose**: A customized implementation of the BART (Bidirectional and Auto-Regressive Transformers) architecture, optimized for integration with the diffusion process.

#### `args_utils.py`
- **Purpose**: Defines command-line arguments and default hyperparameter sets for both training and inference.

---

### `src/modeling/` Directory

#### `predictor/transformer_model.py`
- **Purpose**: Defines the `TransformerNetModel_encoder_decoder` class, which serves as the denoising backbone. It integrates the BART-based encoder and decoder with timestep embeddings.

#### `diffusion/gaussian_diffusion.py`
- **Purpose**: Core mathematical implementation of the Gaussian diffusion process, including forward noise addition and reverse denoising steps.

#### `diffusion/respace.py`
- **Purpose**: Implements `SpacedDiffusion`, allowing the model to perform inference with a subset of the total training timesteps (e.g., for DDIM or faster DDPM).

#### `diffusion/rounding.py`
- **Purpose**: Manages the "rounding" process which maps continuous latent representations back to discrete vocabulary tokens.

---

### `src/controllable/` Directory

#### `classifier.py`
- **Purpose**: Implements tools for classifier-guided diffusion, allowing for controlled text generation based on external attributes.

#### `langevin.py`
- **Purpose**: Provides Langevin dynamics sampling methods for refining generated sequences or applying constraints.

---

### Evaluation and Utilities

#### `bleu.py`, `rouge.py`, `sacre_bleu.py`
- **Purpose**: Scripts for calculating standard NLP metrics to evaluate the quality of generated sequences against references.

#### `attention_visualize.py`
- **Purpose**: A utility script for visualizing the cross-attention and self-attention patterns captured during the diffusion process.

#### `src/utils/dist_util.py`
- **Purpose**: Helper functions for setting up and managing PyTorch distributed environments (MPI, NCCL).
