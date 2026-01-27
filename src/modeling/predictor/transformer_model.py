from transformers import AutoConfig
from modeling_bart import BartModel
import torch
import torch as th
import torch.nn as nn
from src.modeling.diffusion.nn import (
    SiLU,
    linear,
    timestep_embedding,
)
import math


class TransformerNetModel_encoder_decoder(nn.Module):
    """
    A transformer model to be used in Diffusion Model Training.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        init_pretrained,
        freeze_embeddings,
        use_pretrained_embeddings,
        dropout=0,
        use_checkpoint=False,
        num_heads=1,
        config=None,
        config_name="bert-base-uncased",
        vocab_size=None,
        logits_mode=1,
        encoder_layers=6,
        decoder_layers=6,
        load_ckpt=None,
    ):
        super().__init__()

        if config is None:
            config = AutoConfig.from_pretrained(config_name)

        # ==============================================================================
        # CRITICAL FIX: Patch BertConfig to look like BartConfig
        # ==============================================================================
        
        # 1. Map Dropout (BERT 'hidden_dropout_prob' -> BART 'dropout')
        if not hasattr(config, "dropout"):
            config.dropout = getattr(config, "hidden_dropout_prob", dropout)

        # 2. Map Attention Dropout
        if not hasattr(config, "attention_dropout"):
            config.attention_dropout = getattr(config, "attention_probs_dropout_prob", 0.0)

        # 3. Map Activation Dropout
        if not hasattr(config, "activation_dropout"):
            config.activation_dropout = 0.0

        # 4. Map Layer Drop
        if not hasattr(config, "encoder_layerdrop"):
            config.encoder_layerdrop = 0.0
        if not hasattr(config, "decoder_layerdrop"):
            config.decoder_layerdrop = 0.0

        # 5. Map Hidden Size
        if not hasattr(config, "d_model") and hasattr(config, "hidden_size"):
            config.d_model = config.hidden_size

        # 6. Map Layer Counts
        if not hasattr(config, "encoder_layers") and hasattr(config, "num_hidden_layers"):
            config.encoder_layers = config.num_hidden_layers
        if not hasattr(config, "decoder_layers") and hasattr(config, "num_hidden_layers"):
            config.decoder_layers = config.num_hidden_layers

        # 7. Map Attention Heads
        if not hasattr(config, "encoder_attention_heads") and hasattr(config, "num_attention_heads"):
            config.encoder_attention_heads = config.num_attention_heads
        if not hasattr(config, "decoder_attention_heads") and hasattr(config, "num_attention_heads"):
            config.decoder_attention_heads = config.num_attention_heads

        # 8. Map FFN Dimensions
        if not hasattr(config, "encoder_ffn_dim") and hasattr(config, "intermediate_size"):
            config.encoder_ffn_dim = config.intermediate_size
        if not hasattr(config, "decoder_ffn_dim") and hasattr(config, "intermediate_size"):
            config.decoder_ffn_dim = config.intermediate_size

        # 9. Map Activation Function
        if not hasattr(config, "activation_function") and hasattr(config, "hidden_act"):
            config.activation_function = config.hidden_act

        # 10. Map Initialization Std
        if not hasattr(config, "init_std") and hasattr(config, "initializer_range"):
            config.init_std = config.initializer_range

        # 11. Scale Embedding
        if not hasattr(config, "scale_embedding"):
            config.scale_embedding = False

        # 12. Decoder Start Token
        if not hasattr(config, "decoder_start_token_id"):
            config.decoder_start_token_id = getattr(config, "cls_token_id", 101)

        # 13. [NEW FIX] Position Embeddings Size Mismatch
        # Checkpoint expects 1026 (1024 + 2 offset), but BERT config defaults to 512.
        # We override it here to allow loading the checkpoint.
        # if hasattr(config, "max_position_embeddings"):
        #     if config.max_position_embeddings == 512:
        #         print("NOTE: Overriding max_position_embeddings to 1024 to match checkpoint weights.")
        #         config.max_position_embeddings = 1024

        # ==============================================================================

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.dropout_val = dropout  
        self.use_checkpoint = use_checkpoint
        self.num_heads = num_heads
        self.logits_mode = logits_mode
        self.vocab_size = vocab_size
        self.init_pretrained = init_pretrained
        self.freeze_embeddings = freeze_embeddings
        self.use_pretrained_embeddings = use_pretrained_embeddings
        self.config = config
        self.config_name = config_name
        self.load_ckpt = load_ckpt

        if not self.init_pretrained:
            self.config.encoder_layers = encoder_layers
            self.config.decoder_layers = decoder_layers
            self.config.vocab_size = vocab_size
            self.config.encoder_attention_heads = num_heads
            self.config.decoder_attention_heads = num_heads
            self.config.d_model = in_channels
            self.config.encoder_ffn_dim = model_channels
            self.config.decoder_ffn_dim = model_channels
            self.embedding_dim = 128 
            self.embed_scale = math.sqrt(self.embedding_dim) if self.config.scale_embedding else 1.0
        else:
            self.embedding_dim = config.d_model
            self.embed_scale = math.sqrt(self.embedding_dim) if self.config.scale_embedding else 1.0

        time_embed_dim = in_channels
        self.time_embed = nn.Sequential(
            linear(in_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, config.d_model),
        )

        self.build_xstart_predictor()
        self.build_input_output_projections()
        self.build_embeddings()

        self.LayerNorm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(self.config.dropout) 

        if self.load_ckpt is not None:
            self.load_weight(self.load_ckpt)

    def get_embeds(self, input_ids):
        return self.input_transformers.encoder.embed_tokens(input_ids) * self.embed_scale

    def load_weight(self, path):
        self.load_state_dict(torch.load(path))
        print(f'weight initialize from {path}')

    def build_xstart_predictor(self):
        if self.init_pretrained:
            self.input_transformers = BartModel.from_pretrained(self.config_name, config=self.config)
        else:
            self.input_transformers = BartModel(self.config, self.embedding_dim)

    def build_input_output_projections(self):
        if self.in_channels != self.embedding_dim:
            self.input_up_proj_dec = nn.Sequential(
                nn.Linear(self.embedding_dim * 2, self.config.d_model),
                nn.Tanh(),
                nn.Linear(self.config.d_model, self.config.d_model),
            )

            self.input_up_proj_enc = nn.Sequential(
                nn.Linear(self.embedding_dim, self.config.d_model),
                nn.Tanh(),
                nn.Linear(self.config.d_model, self.config.d_model),
            )

            self.output_down_proj = nn.Sequential(
                nn.Linear(self.config.d_model, self.config.d_model),
                nn.Tanh(),
                nn.Linear(self.config.d_model, self.embedding_dim),
            )
        else:
            self.input_up_proj = nn.Identity()
            self.output_down_proj = nn.Identity()

    def build_embeddings(self):
        self.lm_head = nn.Linear(self.embedding_dim, self.input_transformers.shared.weight.shape[0])
        with th.no_grad():
            self.lm_head.weight = self.input_transformers.shared.weight

    def get_logits(self, hidden_repr):
        return self.lm_head(hidden_repr)

    def forward_encoder(
        self,
        input_ids=None,
        timesteps=None,
        attention_mask=None,
        decoder_inputs_embeds=None,
        decoder_attention_mask=None,
        self_conditions=None,
    ):
        
        emb = self.time_embed(timestep_embedding(timesteps, self.in_channels))
        seq_length = decoder_inputs_embeds.size(1)
        if len(emb.shape) < 3:
            emb = emb.unsqueeze(1).expand(-1, seq_length, -1)
        
        if self_conditions is not None:
            decoder_inputs_embeds = th.concat((decoder_inputs_embeds, self_conditions), dim=-1)

        decoder_inputs_embeds = (
            self.input_up_proj_dec(decoder_inputs_embeds)
            + emb
        )
        emb_inputs = self.dropout(self.LayerNorm(decoder_inputs_embeds))

        encoder_inputs_embeds = self.input_up_proj_enc(
            self.input_transformers.encoder.embed_tokens(input_ids) * self.embed_scale
        )

        encoder_hidden_states = self.input_transformers(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=encoder_inputs_embeds,
            decoder_input_ids=None,
            decoder_inputs_embeds=emb_inputs,
            decoder_attention_mask=decoder_attention_mask,
            output_attentions=True,
        ).encoder_last_hidden_state

        return encoder_hidden_states

    def forward(
        self,
        input_ids=None,
        timesteps=None,
        attention_mask=None,
        decoder_inputs_embeds=None,
        decoder_attention_mask=None,
        self_conditions=None,
        encoder_outputs=None,
    ):
        
        assert encoder_outputs is None or input_ids is None
        emb = self.time_embed(timestep_embedding(timesteps, self.in_channels))
        seq_length = decoder_inputs_embeds.size(1)
        if len(emb.shape) < 3:
            emb = emb.unsqueeze(1).expand(-1, seq_length, -1)
        if self_conditions is not None:
            decoder_inputs_embeds = th.concat((decoder_inputs_embeds, self_conditions), dim=-1)

        decoder_inputs_embeds = (
            self.input_up_proj_dec(decoder_inputs_embeds)
            + emb
        )
        emb_inputs = self.dropout(self.LayerNorm(decoder_inputs_embeds))

        encoder_inputs_embeds = None
        if input_ids is not None:
             encoder_inputs_embeds = self.input_up_proj_enc(
                self.input_transformers.encoder.embed_tokens(input_ids) * self.embed_scale
            )

        input_trans_hidden_states = self.input_transformers(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=encoder_inputs_embeds,
            decoder_input_ids=None,
            decoder_inputs_embeds=emb_inputs,
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs,
        ).last_hidden_state

        h = self.output_down_proj(input_trans_hidden_states)

        return h