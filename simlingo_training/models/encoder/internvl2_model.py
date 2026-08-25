import torch
from torch import nn
from typing import List, Optional
from transformers import AutoModel

class LingoInternVLModel(nn.Module):
    def __init__(self, variant, *args, **kwargs):
        super().__init__()
        self.model = AutoModel.from_pretrained(variant, trust_remote_code=True, device_map=None, low_cpu_mem_usage=False)
        try:
            self.num_embeddings = self.model.language_model.model.embed_tokens.num_embeddings
        except:
            self.num_embeddings = self.model.language_model.vocab_size
        self.use_global_img = None
        self.processor = None
        
    def replace_placeholder_tokens(
        self,
        adaptor_dict: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        placeholder_values: Optional[List[dict]] = None,
        wp_encoder: Optional[nn.Module] = None,
        motion_features: Optional[torch.FloatTensor] = None,  # [B, T*Q, hidden_size]
        scene_fusion: Optional[nn.Module] = None,             # PredictiveSceneEncoder (in-place vision enrichment)
        scene_bev: Optional[torch.FloatTensor] = None,        # [B, 64, hidden_size]  Stage-1 KV (BEV surround)
        scene_future: Optional[torch.FloatTensor] = None,     # [B, P, hidden_size]   Stage-2 KV (predicted future)
        fusion_keep_mask: Optional[torch.Tensor] = None,      # [B] 1=keep fusion, 0=drop (modality dropout; train-only)
        dino_fusion: Optional[nn.Module] = None,              # DINOInternFusion (gated residual correction)
        dino_tokens: Optional[torch.FloatTensor] = None,      # [B, N_d, 768] frozen DINOv3 patch tokens
        delta_fusion: Optional[nn.Module] = None,             # DeltaForecastFusion (forecast residual)
        delta_kv: Optional[torch.FloatTensor] = None,         # [B, 1024, 768] forecast-residual K/V
    ):
        
        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor

        IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        MOTION_CONTEXT_TOKEN = '<MOTION_CONTEXT>'
        motion_context_token_id = self.tokenizer.convert_tokens_to_ids(MOTION_CONTEXT_TOKEN)
        self.motion_context_token_id = (
            motion_context_token_id
            if motion_context_token_id != self.tokenizer.unk_token_id
            else None
        )

        output_attentions = output_attentions if output_attentions is not None else self.model.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.model.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.model.config.use_return_dict

        if inputs_embeds is None:
            # 1. Extract the input embeddings
            # In case image_token_index is not in the embeddings (extra token but embedding don't have it)
            # for_inputs_embeds_ids = input_ids.clone()
            # for_inputs_embeds_ids[(input_ids >= self.num_embeddings)] = 0
            # inputs_embeds = language_model.model.get_input_embeddings()(for_inputs_embeds_ids)
            inputs_embeds = adaptor_dict['language_inputs']
            input_ids = adaptor_dict['language__ids']
            
            # 2a replace placeholder
            # Derive special_ids from placeholder_values keys to avoid transformers-version issues
            if len(placeholder_values) > 0:
                _ph_ids: set = set()
                for pv in placeholder_values:
                    _ph_ids.update(pv.keys())
                special_ids = torch.tensor(
                    sorted(_ph_ids & set(input_ids.reshape(-1).tolist())),
                    device=input_ids.device,
                )
            else:
                special_ids = torch.tensor([], device=input_ids.device, dtype=input_ids.dtype)
            special_ids = special_ids.view(-1, 1, 1)
            batch_size, seq_len = input_ids.shape

            if special_ids.size(0) > 0 and len(placeholder_values) > 0:
                wp_encoder_dtype = wp_encoder.mlp[0].weight.dtype

                # Create a mask where the special_ids are located
                mask = input_ids == special_ids

                # Convert the mask to float and use torch.cumsum to get cumulative sum along the sequence length dimension
                cumsum_mask = torch.cumsum(mask.float(), dim=2)

                # Create a mask to get the first occurrence by checking where cumsum is 1
                first_occurrence_mask = (cumsum_mask == 1) & mask

                # Use torch.argmax to get the indices of the first occurrence
                first_occurrences = torch.argmax(first_occurrence_mask.float(), dim=2)
                # swap the dimensions to get the batch and sequence length
                first_occurrences = first_occurrences.transpose(0, 1)

                # get coords from label.placeholder_values with batch and special_id as key
                special_token_pos = first_occurrences.nonzero()

                coords = [torch.tensor(placeholder_values[b_id][special_ids[key_id].item()], device=input_ids.device, dtype=wp_encoder_dtype) for key_id, b_id in zip(special_token_pos[:, 1], special_token_pos[:, 0])]
                coords_length_org = [len(coord) for coord in coords]
                coords = torch.cat(coords)
                wp_embeds = wp_encoder(coords.unsqueeze(0)).squeeze(0)
                wp_embeds = torch.split(wp_embeds, coords_length_org)

                first_occurrences_filtered = [first_occurrences[i] for i in special_token_pos[:, 0]]

                for i, (pos, first_occurrence) in enumerate(zip(special_token_pos, first_occurrences_filtered)):
                    start = first_occurrence[pos[1]]
                    end = start + coords_length_org[i]
                    inputs_embeds[pos[0], start:end] = wp_embeds[i]

            # 2. Merge text and images
            if pixel_values is not None and input_ids.shape[1] != 1 and pixel_values.size(0) > 0:
                all_pixel_values = [pixel_values]
                    
                all_image_features = []
                all_feature_lens = []
                _, N_embed, C_embed = inputs_embeds.shape
                
                for pixel_values_tmp in all_pixel_values:
                    BS, T, NP, C, H, W = pixel_values_tmp.shape
                    assert T == 1, "Only one frame is supported for now"
                    # for multi-frame support, we need to change the code here
                    
                    pixel_values_tmp = pixel_values_tmp.view(BS, NP, C, H, W)

                    if pixel_values_tmp.dim() == 5:
                        pixel_values_tmp = pixel_values_tmp.reshape(BS*NP, C, H, W)
                    elif pixel_values_tmp.dim() != 4:
                        # otherwise has to be stacked from list of (num_patches, num_channels, height, width)
                        raise ValueError(f"pixel_values of shape {pixel_values_tmp.shape}, expect to be of 4 or 5 dimensions")
                    
                    image_features = self.model.extract_feature(pixel_values_tmp)
                    image_features = image_features.reshape(-1, C_embed)
                                        
                    all_image_features.append(image_features)

                vit_embeds = torch.cat(all_image_features, dim=0)

                # Predictive scene fusion (simlingo-pred): the InternViT tokens are the QUERY of
                # a two-stage cross-attention — grounded first in the LiDAR-BEV surround, then in
                # the DeltaTok-predicted near-future. Residual enrichment in place, so the LLM
                # consumes vision tokens that already "see" rear/side traffic and where the scene
                # is heading. Applied per sample over its Nv = NP*tokens_per_patch vision tokens.
                if scene_fusion is not None and scene_bev is not None and scene_future is not None:
                    _vit_raw = vit_embeds.reshape(BS, -1, C_embed)              # [BS, Nv, C] raw InternViT
                    _vit = scene_fusion.fuse_vision(
                        _vit_raw,
                        scene_bev.to(_vit_raw.dtype),
                        scene_future.to(_vit_raw.dtype),
                    )
                    if fusion_keep_mask is not None:
                        # per-sample modality dropout: dropped samples keep RAW vision (no BEV/
                        # future), forcing the target-point/command path to carry the gradient.
                        _m = fusion_keep_mask.view(BS, 1, 1).to(device=_vit.device, dtype=_vit.dtype)
                        _vit = _m * _vit + (1.0 - _m) * _vit_raw
                    vit_embeds = _vit.reshape(-1, C_embed)

                # DINOv3 residual correction: InternViT tokens are the QUERY, frozen DINOv3 patch
                # tokens the KEY/VALUE. Gated + tanh(alpha) with alpha init 0 => identity at step 0.
                # Applied immediately after the InternViT projection; token count is unchanged.
                if dino_fusion is not None and dino_tokens is not None:
                    _vit_i = vit_embeds.reshape(BS, -1, C_embed)            # [BS, N_i, C]
                    _vit_i = dino_fusion(_vit_i, dino_tokens)               # same shape
                    vit_embeds = _vit_i.reshape(-1, C_embed)

                # DeltaTok single-horizon FORECAST residual: InternViT tokens are the QUERY, the
                # predicted-future-minus-current features are the KEY/VALUE. Gated, alpha init 0
                # => identity at step 0. Token count unchanged.
                if delta_fusion is not None and delta_kv is not None:
                    _vit_d = vit_embeds.reshape(BS, -1, C_embed)            # [BS, N_i, C]
                    _vit_d = delta_fusion(_vit_d, delta_kv)                 # same shape
                    vit_embeds = _vit_d.reshape(-1, C_embed)

                inputs_embeds = inputs_embeds.reshape(BS * N_embed, C_embed)
                vit_embeds = vit_embeds.to(dtype=inputs_embeds.dtype)
                input_ids = input_ids.reshape(BS * N_embed)
                selected = (input_ids == self.img_context_token_id)
                try:
                    inputs_embeds[selected] = inputs_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C_embed)
                except Exception as e:
                    vit_embeds = vit_embeds.reshape(-1, C_embed)
                    print(f'warning: {e}, inputs_embeds[selected].shape={inputs_embeds[selected].shape}, '
                        f'vit_embeds.shape={vit_embeds.shape}')
                    n_token = selected.sum()
                    inputs_embeds[selected] = inputs_embeds[selected] * 0.0 + vit_embeds[:n_token]
                inputs_embeds = inputs_embeds.reshape(BS, N_embed, C_embed)
                input_ids = input_ids.reshape(BS, N_embed)
            # 3. Replace <MOTION_CONTEXT> placeholders with 4RC motion features
            if (
                motion_features is not None
                and self.motion_context_token_id is not None
            ):
                motion_features = motion_features.to(dtype=inputs_embeds.dtype)
                inputs_embeds_flat = inputs_embeds.reshape(BS * N_embed, C_embed)
                input_ids_flat = input_ids.reshape(BS * N_embed)
                selected_motion = (input_ids_flat == self.motion_context_token_id)
                if selected_motion.any():
                    has_motion = (input_ids == self.motion_context_token_id).any(dim=1)
                    motion_flat = motion_features[has_motion].reshape(-1, C_embed)
                    inputs_embeds_flat[selected_motion] = (
                        inputs_embeds_flat[selected_motion] * 0.0 + motion_flat
                    )
                inputs_embeds = inputs_embeds_flat.reshape(BS, N_embed, C_embed)

            # pixel_values is not None but is empty ---> text only cases
            elif pixel_values is not None and input_ids.shape[1] != 1 and pixel_values.size(0) == 0:
                # there are no images
                pass

            adaptor_dict['language_inputs'] = inputs_embeds
            start_id = adaptor_dict['perm'][:,0]
            
            for b, i in enumerate(start_id):
                adaptor_dict['inputs'][b][:len(adaptor_dict['language_inputs'][b])-i] = inputs_embeds[b][i:]
            
        return adaptor_dict
            