

from torch import nn
from simlingo_training.models.encoder.internvl2_model import LingoInternVLModel

class VLMEncoderModel(nn.Module):
    def __init__(self,
        cfg_data_module,
        processor,
        cache_dir,
        **cfg,
    ):
        super().__init__()

        for key, value in cfg.items():
            setattr(self, key, value)
        for key, value in cfg_data_module.items():
            setattr(self, key, value)

        self.token_size = self.embed_dim

        if 'internvl2' in self.variant.lower():
            self.image_encoder = LingoInternVLModel(self.variant, *cfg)
        else:
            raise ValueError(f"Unknown variant {self.variant}")

        self.image_encoder.processor = processor
        self.image_encoder.use_global_img = self.use_global_img

        self.image_encoder.language_model = None
        self.image_encoder.model.language_model = None

        print("\033[91m" + f"Using {self.variant} as the image encoder." + "\033[0m")

        # freeze the paramaeters -> no gradient updates
        if self.freeze:
            print("\033[91m" + f"Image encoder weights frozen." + "\033[0m")
            # for p in self.image_encoder.model.base_model.parameters():
            for p in self.parameters():
                p.requires_grad = False
                # p.requires_grad = False

            for p in self.image_encoder.model.mlp1.parameters():
                p.requires_grad = True

        # Optionally replace upper InternViT FFN layers with DynMoE MoE blocks
        if getattr(self, 'use_internvit_moe', False):
            from simlingo_training.models.encoder.internvit_moe import InternViTMoEFFN
            moe_indices = getattr(self, 'internvit_moe_layers', None) or list(range(18, 24))
            num_experts = getattr(self, 'internvit_moe_num_experts', 3)
            enc_layers = self.image_encoder.model.vision_model.encoder.layers
            for i in moe_indices:
                enc_layers[i].mlp = InternViTMoEFFN(
                    enc_layers[i].mlp, num_routed_experts=num_experts
                )
                for p in enc_layers[i].mlp.parameters():
                    p.requires_grad = True
            self._internvit_moe_indices = moe_indices
            self._internvit_moe_aux_weight = getattr(self, 'internvit_moe_aux_loss_weight', 0.01)
            print("\033[91m" + f"InternViT MoE applied to layers {moe_indices} "
                  f"({num_experts} routed experts each)." + "\033[0m")

    def collect_moe_aux_loss(self):
        """Sum DynMoE gate losses from all MoE layers. Call after forward pass."""
        if not hasattr(self, '_internvit_moe_indices'):
            return None
        enc_layers = self.image_encoder.model.vision_model.encoder.layers
        total = None
        for i in self._internvit_moe_indices:
            aux = enc_layers[i].mlp.last_aux_loss
            if aux is not None:
                total = aux if total is None else total + aux
        return None if total is None else total * self._internvit_moe_aux_weight