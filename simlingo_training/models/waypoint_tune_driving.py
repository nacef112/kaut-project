"""Waypoint-tune predictive-fusion DrivingModel.

Freezes the camera-vision blocks (InternViT) and the frozen DeltaTok tokenizer, and trains
every block that shapes the waypoints:
  * LLM LoRA adapters,
  * wp_encoder (the target-point / waypoint conditioning encoder),
  * the driving heads (route / speed_wps waypoint MLPs + query embeds + world head),
  * the predictive-fusion scene encoder (LiDAR-BEV encoder, Predictor, cross-attn stages) —
    EXCEPT its DeltaTok tokenizer (`forecaster.net`), which stays frozen.
FROZEN: vision_model (InternViT), predictive_scene_encoder.forecaster.net (DeltaTok/DINOv3),
base LLM weights.
"""
from simlingo_training.models.driving import DrivingModel


class WaypointTuneDrivingModel(DrivingModel):
    def __init__(self, cfg_data_module, processor, cache_dir, **cfg):
        super().__init__(cfg_data_module, processor, cache_dir, **cfg)
        self._freeze_for_waypoint_tune()

    def _freeze_for_waypoint_tune(self):
        for p in self.parameters():
            p.requires_grad_(False)
        groups = {"llm_lora": 0, "wp_encoder": 0, "driving_heads": 0, "fusion": 0}
        for name, p in self.named_parameters():
            g = None
            if "lora" in name.lower() and name.startswith("language_model"):
                g = "llm_lora"
            elif name.startswith("wp_encoder"):
                g = "wp_encoder"
            elif "adaptors.driving" in name:
                g = "driving_heads"
            elif name.startswith("predictive_scene_encoder") and "forecaster.net" not in name:
                g = "fusion"                                  # BEV/Predictor/cross-attn (NOT DeltaTok)
            if g is not None:
                p.requires_grad_(True)
                groups[g] += p.numel()
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print("[waypoint-tune] TRAINABLE (M): "
              + " | ".join(f"{k}={v/1e6:.2f}" for k, v in groups.items())
              + f" | total={total/1e6:.2f}   (frozen: InternViT vision + DeltaTok + base LLM)")

    def on_fit_start(self):
        super().on_fit_start()
        self._freeze_for_waypoint_tune()
