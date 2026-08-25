"""LoRA-only predictive-fusion DrivingModel.

Trains ONLY the LLM's LoRA adapters; every other module (InternViT vision encoder,
predictive-fusion scene encoder + frozen DeltaTok, wp_encoder, and the driving/route/
speed_wps heads) is frozen. The base LLM weights are frozen too — only the LoRA
matrices update. DrivingModel.configure_optimizers already builds its optimizer from
`requires_grad` params, so freezing here is sufficient for a clean LoRA-only run.
"""
from simlingo_training.models.driving import DrivingModel


class LoRAOnlyDrivingModel(DrivingModel):
    def __init__(self, cfg_data_module, processor, cache_dir, **cfg):
        super().__init__(cfg_data_module, processor, cache_dir, **cfg)
        self._freeze_all_but_lora()

    def _freeze_all_but_lora(self):
        # freeze everything
        for p in self.parameters():
            p.requires_grad_(False)
        # unfreeze only the LLM LoRA adapters
        n_lora, lora_numel = 0, 0
        for name, p in self.language_model.named_parameters():
            if "lora" in name.lower():
                p.requires_grad_(True)
                n_lora += 1
                lora_numel += p.numel()
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[LoRA-only] unfroze {n_lora} LoRA tensors ({lora_numel/1e6:.2f}M) | "
              f"total trainable: {total_trainable/1e6:.2f}M (should equal the LoRA count)")

    def on_fit_start(self):
        super().on_fit_start()
        # re-assert the freeze after any checkpoint restore, for safety
        self._freeze_all_but_lora()
