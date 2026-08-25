import os
import warnings
import hydra

from omegaconf import OmegaConf, DictConfig, ListConfig
import torch
import torch.autograd
import torch.serialization
import wandb

# Suppress noisy-but-harmless DDP/autograd stream warnings
warnings.filterwarnings("ignore", message=".*AccumulateGrad node's stream.*")
warnings.filterwarnings("ignore", message=".*find_unused_parameters=True.*")
torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)

# PyTorch 2.6+ defaults weights_only=True which breaks checkpoints containing OmegaConf objects.
# Restore pre-2.6 behaviour for trusted local checkpoints.
_torch_load_orig = torch.load
def _torch_load_compat(*args, **kwargs):
    kwargs["weights_only"] = False
    return _torch_load_orig(*args, **kwargs)
torch.load = _torch_load_compat

from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelSummary, ThroughputMonitor
from pytorch_lightning.loggers import CSVLogger, WandbLogger, TensorBoardLogger
from transformers import AutoProcessor

from simlingo_training.utils.logging_project import setup_logging, sync_wandb

from simlingo_training.config import TrainConfig
from simlingo_training.callbacks.visualise import VisualiseCallback


@hydra.main(config_path=f"config", config_name="config", version_base="1.1")
def main(cfg: TrainConfig):
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(cfg.seed, workers=True)

    # turn off wandb uploading when in debug mode
    if cfg.debug:
        os.environ["WANDB_MODE"] = "offline"
    
    cfg.wandb_name = f"{cfg.wandb_name}_{cfg.name}"
    
    processor = AutoProcessor.from_pretrained(cfg.model.vision_model.variant, trust_remote_code=True)
    model_type_name = cfg.model.vision_model.variant.split('/')[1]
    cache_dir = None #f"pretrained/{(model_type_name)}"
    
    data_module = hydra.utils.instantiate(
        cfg.data_module, 
        processor=processor,
        encoder_variant=cfg.model.vision_model.variant,
        llm_variant=cfg.model.language_model.variant,
        _recursive_=False
    )
    
    model = hydra.utils.instantiate(
        cfg.model,
        cfg_data_module=cfg.data_module,
        processor=processor,
        cache_dir=cache_dir,
        _recursive_=False
        )

    if cfg.checkpoint is not None:
        if os.path.isdir(cfg.checkpoint):
            state_dict = get_fp32_state_dict_from_zero_checkpoint(cfg.checkpoint)
        else:
            state_dict = torch.load(cfg.checkpoint, map_location="cpu")
        # A PyTorch Lightning .ckpt wraps the weights under 'state_dict' (alongside epoch,
        # optimizer, callbacks). pytorch_model.pt is instead a raw state_dict from DeepSpeed
        # ZeRO conversion. Unwrap the Lightning case and load non-strict for both, so new
        # modules (e.g. dinov2b_encoder, GRPO's grpo_log_std) keep their own init.
        is_lightning_ckpt = isinstance(state_dict, dict) and 'state_dict' in state_dict
        if is_lightning_ckpt:
            state_dict = state_dict['state_dict']
        is_raw_state_dict = cfg.checkpoint.endswith('pytorch_model.pt')
        strict = not (is_raw_state_dict or is_lightning_ckpt)
        # The frozen DeltaTok tokenizer (predictive_scene_encoder.forecaster.net.*) is ALWAYS
        # loaded fresh from the config's deltatok_ckpt in the model __init__, and that config
        # checkpoint is the source of truth for which tokenizer to use. A warm-start checkpoint
        # (e.g. a converged predictive-fusion run) embeds its OWN tokenizer weights under those
        # same keys; loading them non-strict would silently OVERWRITE the config-specified
        # tokenizer with a stale one (e.g. single-horizon gxzdclsa clobbering multi-horizon
        # NOcomo). Strip them so the config tokenizer always wins.
        _tok_keys = [k for k in state_dict if 'forecaster.net.' in k]
        if _tok_keys:
            for k in _tok_keys:
                del state_dict[k]
            print(f"[checkpoint] stripped {len(_tok_keys)} frozen-tokenizer (forecaster.net.*) "
                  f"keys from warm-start; keeping the config deltatok_ckpt tokenizer")
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
        if not strict and missing:
            _new = [k for k in missing if 'forecaster.net.' not in k]
            print(f"[checkpoint] {len(_new)} non-tokenizer keys not in checkpoint (new modules): {_new[:5]} ...")

        
    # print config
    print(OmegaConf.to_yaml(cfg))
    os.environ["WANDB_DISABLE_CODE"] = "True"
    
    if cfg.overfit > 0:
        overfit = cfg.overfit
        
    # setup logging
    setup_logging(cfg)

    # resume training
    resume_path = cfg.resume_path
    resume_wandb = False

    # if folder for this experiment does not exist set resume to true
    # to create necessary folders to resume wandb logging later
    if resume_path is not None and not os.path.exists(resume_path):
        resume_wandb = True
    elif resume_path is not None and os.path.exists(resume_path) and cfg.resume:
        resume_wandb = True

    if resume_path is not None and os.path.exists(resume_path) and cfg.resume:
        resume_path = resume_path
    else:
        resume_path = None

    # setup lightning logger
    loggers = []
    # csvlogger = CSVLogger("log/", "CSVLogger")
    # loggers.append(csvlogger)
    # csvlogger = None

    wandblogger = WandbLogger(
        project=cfg.wandb_project,
        id=cfg.wandb_name,
        name=cfg.wandb_name,
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        resume=resume_wandb,
    )
    wandblogger.watch(model)
    loggers.append(wandblogger)

    strategy = cfg.strategy
    if strategy == "deepspeed_stage_2":
        strategy = pl.strategies.DeepSpeedStrategy(
            stage=2, loss_scale=cfg.fp16_loss_scale, logging_batch_size_per_gpu=cfg.data_module.batch_size
        )
    elif strategy == "ddp":
        from datetime import timedelta
        from pytorch_lightning.strategies import DDPStrategy
        strategy = DDPStrategy(
            find_unused_parameters=True,
            timeout=timedelta(seconds=7200),
        )

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=3,
        monitor="val/loss",
        mode="min",
        dirpath="./checkpoints",
        filename="{epoch:03d}",
        save_last=True,
        every_n_epochs=cfg.val_every_n_epochs,
    )
    checkpoint_step_callback = pl.callbacks.ModelCheckpoint(
        # -1 keeps EVERY step checkpoint. At ~5 GB each that filled /home to 584 K and killed
        # mhtp02 twice with a truncated mid-write file (the tell was an identical progress line
        # after each restart). Configurable now; -1 stays the default so long runs are unchanged.
        # Lightning only accepts -1 (keep all), 0 (keep none) or 1 (keep latest) when
        # monitor=None, so anything else is coerced to 1 rather than crashing at construction.
        save_top_k=(lambda k: k if k in (-1, 0, 1) else 1)(
            int(getattr(cfg, 'save_top_k_steps', -1))),
        monitor=None,
        dirpath="./checkpoints",
        filename="{step:06d}",
        every_n_train_steps=getattr(cfg, 'ckpt_every_n_train_steps', 25000),
        every_n_epochs=0,
    )

    lr_monitor = LearningRateMonitor(logging_interval='step')
    model_summary = ModelSummary(max_depth=3)
    callbacks=[
        checkpoint_callback,
        checkpoint_step_callback,
        model_summary,
        # ThroughputMonitor(batch_size_fn=lambda batch: batch.driving_input.camera_images.size(0)), 
        VisualiseCallback(interval=1000, val_interval=1000)
    ]
    if not cfg.debug: 
        callbacks.append(lr_monitor)
    
    print(f"Number of GPUS: {cfg.gpus}")
    overfit = 0
    
    if cfg.gpus >= 1:
        trainer = Trainer(
            accelerator="gpu",
            benchmark=False,
            callbacks=callbacks,
            devices=cfg.gpus,
            # enable_checkpointing=False,
            gradient_clip_val=0.3,
            gradient_clip_algorithm="norm",
            log_every_n_steps=getattr(cfg, 'log_every_n_steps', 50),
            logger=loggers,
            # max_steps=cfg.max_steps,
            precision=cfg.precision,
            strategy=strategy,
            limit_train_batches=getattr(cfg, 'limit_train_batches', 1.0),
            limit_val_batches=getattr(cfg, 'limit_val_batches', 1.0),
            num_sanity_val_steps=getattr(cfg, 'num_sanity_val_steps', 2),
            max_steps=getattr(cfg, 'max_steps', -1),
            # sync_batchnorm MUST stay False: the LiDAR-BEV ResNet (36 BatchNorm layers) only
            # runs on driving batches (fusion is conditional), so SyncBatchNorm's forward
            # all_reduce deadlocks when dreamer-batch ranks skip the fusion. Per-GPU BN is fine.
            sync_batchnorm=False,
            # use_distributed_sampler=False,
            max_epochs=cfg.max_epochs,
            overfit_batches=overfit,
            check_val_every_n_epoch=cfg.val_every_n_epochs,
            # val_check_interval=cfg.val_check_interval,
        )

    trainer.fit(model, data_module, ckpt_path=resume_path)
    wandb.finish()

if __name__ == "__main__":
    main()