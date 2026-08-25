"""LoRA + driving-heads predictive-fusion DrivingModel.

Trainable: the LLM's LoRA adapters AND the driving-adaptor heads (route / speed_wps
waypoint heads + their query embeds + world head). Everything else is FROZEN:
InternViT vision encoder, predictive-fusion scene encoder + frozen DeltaTok, wp_encoder,
and the base LLM weights. DrivingModel.configure_optimizers builds its optimizer from
`requires_grad` params, so freezing here is sufficient.
"""
from simlingo_training.models.driving import DrivingModel


class LoRAHeadsDrivingModel(DrivingModel):
    def __init__(self, cfg_data_module, processor, cache_dir, **cfg):
        super().__init__(cfg_data_module, processor, cache_dir, **cfg)
        self._freeze_all_but_lora_and_heads()

    def _freeze_all_but_lora_and_heads(self):
        for p in self.parameters():
            p.requires_grad_(False)
        n_lora = lora_numel = 0
        n_head = head_numel = 0
        for name, p in self.named_parameters():
            if "lora" in name.lower() and "language_model" in name:      # LLM LoRA adapters
                p.requires_grad_(True); n_lora += 1; lora_numel += p.numel()
            elif "adaptors.driving" in name:                             # route/speed_wps heads + query embeds + world head
                p.requires_grad_(True); n_head += 1; head_numel += p.numel()
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[LoRA+heads] LoRA tensors {n_lora} ({lora_numel/1e6:.2f}M) + "
              f"driving-head tensors {n_head} ({head_numel/1e6:.2f}M) | "
              f"total trainable {total/1e6:.2f}M")

    def on_fit_start(self):
        super().on_fit_start()
        self._freeze_all_but_lora_and_heads()
