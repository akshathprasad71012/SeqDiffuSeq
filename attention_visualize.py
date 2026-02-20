import os
import json
import math
import pickle
import re
from typing import List
import numpy as np
import torch as th
import matplotlib.pyplot as plt

# Project-specific imports
import torch.distributed as dist
from transformers import set_seed
from src.utils import dist_util, logger
from args_utils import create_argparser, args_to_dict, model_and_diffusion_defaults
from model_utils import create_model_and_diffusion
from tokenizer_utils import create_tokenizer

def plot_and_save_heatmap(attn_matrix, words, encoder_words, save_path, title):
    """
    Plots a single attention heatmap using only Matplotlib and saves it.
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # If the attention matrix has a batch dimension [batch, seq, seq], take the first one
    if len(attn_matrix.shape) == 3:
        attn_matrix = attn_matrix[0]
        
    # Move to CPU and numpy
    if th.is_tensor(attn_matrix):
        attn_matrix = attn_matrix.detach().cpu().numpy()

    # Create the heatmap using imshow
    print(attn_matrix.shape)
    cax = ax.imshow(attn_matrix, cmap="viridis", aspect="auto")
    
    # Add the colorbar
    cbar = fig.colorbar(cax)
    cbar.set_label('Attention Weight')
    
    # Configure the axes ticks
    ax.set_xticks(np.arange(len(encoder_words)))
    ax.set_yticks(np.arange(len(words)))
    
    # Attach the words as labels
    ax.set_xticklabels(encoder_words, rotation=90, ha='right', fontsize=5)
    ax.set_yticklabels(words, rotation=0, fontsize=9)
    
    # Add titles and labels
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Key Words", fontsize=12)
    ax.set_ylabel("Query Words", fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

def read_training_args(config_path):
    with open(config_path, "r") as f:
        return json.load(f)

def get_words_from_xt(x_t, model, tokenizer):
    """
    Extracts nearest neighbor words from x_t embeddings using denoised_fn logic.
    Assumes x_t shape is [batch_size, seq_len, embed_dim].
    """
    with th.no_grad():         
        target_norm = model.input_transformers.shared.weight.norm(dim=-1).mean()
        current_norm = x_t.norm(dim=-1, keepdim=True)
        x_start = x_t * (target_norm / (current_norm + 1e-8))

        logits = model.get_logits(x_start)
        token_ids = th.argmax(logits, dim=-1)
        
        # Take the first sequence in the batch
        token_ids_list = token_ids[0].tolist()
        
        # Decode to subword tokens 
        words = tokenizer.convert_ids_to_tokens(token_ids_list)
        # Clean up special characters from tokens (e.g., HuggingFace 'Ġ')
        words = [w.replace('Ġ', '').replace(' ', '') for w in words]
        
        return words


def main():
    # 1. Parse Arguments
    parser = create_argparser()
    parser.add_argument("--bin_path", type=str, required=True, help="Path to the saved .bin pickle file.")
    parser.add_argument("--plot_dir", type=str, required=True, help="Base output directory for the graphs.")
    # parser.add_argument("--model", type=str, required=True, help="Base output directory for the graphs.")
    args = parser.parse_args()

    # print(args.model_name_or_path)
    # exit()
    # 2. Setup Environment & Load Configurations
    set_seed(args.seed)
    th.manual_seed(args.seed)
    dist_util.setup_dist()
    logger.configure()

    args.checkpoint_path = os.path.split("./ckpts/iwslt_ckpts/final63M/ema_0.9999_200000.pt")[0]
    config_path = os.path.join(args.checkpoint_path, "training_args.json")
    training_args = read_training_args(config_path)
    
    # Merge loaded training args (ensure not to overwrite our specific new args)
    protected_args = {
        "bin_path": args.bin_path,
        "plot_dir": args.plot_dir,
    }
    
    # Aggressively overwrite defaults with the actual training config
    args.__dict__.update(training_args)
    
    # Restore our command line arguments so they don't get overwritten
    args.__dict__.update(protected_args)
    args.sigma_small = True

    # 3. Initialize Tokenizer & Model
    logger.log("Initializing Tokenizer and Model...")
    tokenizer = create_tokenizer(
        return_pretokenized=args.use_pretrained_tokenizer,
        path=f"data/{args.dataset}/",
        tokenizer_type='byte-level',
        tokenizer_ckpt=args.pretrained_tokenizer
    )
    
    model, diffusion = create_model_and_diffusion(
        pad_tok_id=tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else tokenizer.get_vocab()['<pad>'],
        resume_checkpoint=args.resume_checkpoint, 
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    model.load_state_dict(dist_util.load_state_dict("./ckpts/iwslt_ckpts/final63M/ema_0.9999_200000.pt", map_location="cpu"))
    model.to(dist_util.dev())
    model.eval()

    # 4. Extract target directory step count and format
    match = re.search(r"steps_(\d+)", args.bin_path)
    steps = match.group(1) if match else "unknown"
    if "ddpm" in args.bin_path:
        sampler = "ddpm"
    elif "ddim" in args.bin_path:
        sampler = "ddim"
    else:
        sampler = 'dpm'

    target_dir = os.path.join(args.plot_dir, sampler, f"steps_{steps}")
    os.makedirs(target_dir, exist_ok=True)

    # 5. Load the Attention Data
    with open(args.bin_path, "rb") as f:
        data = pickle.load(f)

    # 6. Process and Plot
    logger.log("Generating attention heatmaps...")
    
    # We iterate over the dictionary items.
    # Note: Using enumerate to keep track of the index `i` because your original
    # `save_attn` function stores the ENTIRE `xts` array inside every dictionary key.
    for i, (timestep, payload) in enumerate(data.items()):
        attentions = payload.get("attentions", {})
        
        # xts is stored as the full array inside each payload, 
        # so we extract the specific x_t using our loop index `i`.
        all_xts = payload.get("xts", [])
        all_encoder = payload.get("encoder", [])
        if not all_xts or i >= len(all_xts):
            logger.log(f"Warning: No valid x_t found for timestep {timestep}. Skipping.")
            continue
            
        x_t = all_xts[i].to(dist_util.dev())
        encoder = all_encoder[i]
        
        # Get words for the axes mapping using your denoised_fn logic
        print(len(x_t), x_t[0].shape)
        words = get_words_from_xt(x_t, model, tokenizer)

        encoder_words = tokenizer.convert_ids_to_tokens(encoder[0])
        # Clean up special characters from tokens (e.g., HuggingFace 'Ġ')
        encoder_words = [w.replace('Ġ', '').replace(' ', '') for w in encoder_words]

        # Plot each layer saved for this timestep
        for layer_name, attn_matrix in attentions.items():
            title = f"Cross Attention - {sampler.upper()} - Timestep {timestep} - {layer_name.replace('_', ' ').title()}"
            filename = f"ts_{int(timestep):03d}_{layer_name}.png"
            save_path = os.path.join(target_dir, filename)
            
            plot_and_save_heatmap(attn_matrix, words, encoder_words, save_path, title)

    logger.log("Heatmap generation complete.")

if __name__ == "__main__":
    main()