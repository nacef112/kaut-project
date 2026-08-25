from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from simlingo_training.utils.custom_types import DrivingExample


def cross_track_error(points: Tensor, path: Tensor):
    """
    Computes the cross track error between a set of points and a path.

    Args:
        points: The set of points to compute the cross track error for with shape [b, n, 2].
        path: The path to compute the cross track error with with shape [b, m, 2]. The path
            can contain nan values which indicates that the path is not available for that position.

    Returns:
        The cross track error for each point in the set of points with shape [b, n].
    """

    points, path = points.float(), path.float()

    ind = torch.arange(path.size(0), device=path.device)[:, None]
    closest = torch.cdist(points, path).nan_to_num_(torch.inf).argmin(-1)
    pt0 = path[ind, (closest - 1).clamp_min(0)]
    pt1 = path[ind, closest]
    pt2 = path[ind, (closest + 1).clamp_max(path.size(1) - 1)]

    tangent = (pt2 - pt1).nan_to_num_(0.0) + (pt1 - pt0).nan_to_num_(0.0)
    normal = torch.stack((tangent[..., 1], -tangent[..., 0]), dim=-1)
    normal = normal / normal.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-2)

    return (points - pt1).mul(normal).sum(-1).abs()

class NormZeroOne(nn.Module):
    def __init__(self, min_max: Tuple[float, float]):
        super().__init__()
        self.register_buffer("min_max", torch.tensor(min_max, dtype=torch.float), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Normalise tensor to [0, 1] using values from min_max"""
        return (x - self.min_max[0]) / (self.min_max[1] - self.min_max[0])
    
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 0, size_average: bool = True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.size_average = size_average

    def forward(self, input, target):
        logpt = F.log_softmax(input, dim=-1)
        logpt = logpt.gather(1, target.view(-1, 1)).view(-1)
        pt = logpt.exp()

        loss = -1 * (1 - pt) ** self.gamma * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()


class WaypointInputAdaptor(nn.Module):
    """
    Takes an input of shape [B, N, 2] and returns an output of shape [B, N, token_size]
    Args:
        token_size: feature dimension of output tensor.
        hidden_size: hidden dimension used in Linear layers under the hood.
        norm_layer: the `Module` to use to normalize the values of the input tensor.
    """
    
    def __init__(
        self, token_size: int = 258, hidden_size: int = 64, hidden_size2: int = 128, norm_layer: Optional[nn.Module] = None
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.norm_layer = norm_layer

        self.mlp = nn.Sequential(nn.Linear(2, hidden_size), nn.ReLU(True), nn.Linear(hidden_size, hidden_size2), nn.ReLU(True), nn.Linear(hidden_size2, token_size))

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input with dims [B, N, 2]

        Returns:
            Output with dims [B, N, token_size]
        """
        if self.norm_layer is not None:
            x = self.norm_layer(x)
        x = self.mlp(x)
        return x


class WaypointHead(nn.Module):
    """2-layer MLP with residual connection for speed waypoint prediction."""
    def __init__(self, hidden_size: int, mlp_dim: int, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(mlp_dim, hidden_size)
        self.out = nn.Linear(hidden_size, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x) + residual)
        return self.out(x)


class DrivingAdaptor(nn.Module):
    def __init__(self,
                hidden_size: int,
                mlp_dim=256,
                predict_route_as_wps=False,
                speed_wps_mode=False,
                world_num_queries: int = 0,
                world_feat_dim: int = 768,
                legacy_speed_head: bool = False,
                query_refiner: Optional[nn.Module] = None,
                refine_types: Tuple[str, ...] = ('route', 'speed_wps'),
            ):
        super().__init__()
        self.heads = {}
        self.order = []

        # Inverse-dynamics query refiner (None => stock behaviour, queries untouched).
        self.query_refiner = query_refiner
        self.refine_types = tuple(refine_types)

        self.speed_wps_mode = speed_wps_mode
        self.predict_route_as_wps = predict_route_as_wps
        self.world_num_queries = world_num_queries

        if predict_route_as_wps:
            self.future_waypoints = 20
            self.query_embeds_wps = nn.Parameter(0.02 * torch.randn((1, self.future_waypoints, hidden_size)))
            self.route_head = nn.Sequential(
                nn.Linear(hidden_size, mlp_dim*2), nn.SiLU(True),nn.Linear(mlp_dim*2, mlp_dim), nn.SiLU(True), nn.Linear(mlp_dim, 2, bias=False)
            )

            self.queries = {'route': self.query_embeds_wps}
            self.sizes = {'route': self.future_waypoints}
            self.heads["route"] = self.route_head
            self.order.append('route')

        if speed_wps_mode == '2d':
            dim = 2
        elif speed_wps_mode == '1d':
            dim = 1
        else:
            raise ValueError(f"speed_wps_mode must be '1d' or '2d', not {speed_wps_mode}")
        self.future_speed_waypoints = 10 #TODO: read from config
        self.query_embeds_speed = nn.Parameter(0.02 * torch.randn((1, self.future_speed_waypoints, hidden_size)))
        if legacy_speed_head:
            # ORIGINAL SimLingo speed head (plain 2-layer MLP, no residual). Required to warm-start
            # from checkpoints trained with the upstream repo (e.g. RenzKa epoch=013), whose
            # state_dict has speed_wps_head.{0,2}. The fork's WaypointHead (fc1/fc2/out) would
            # otherwise stay RANDOMLY INITIALISED — fatal when the heads are frozen.
            self.speed_wps_head = nn.Sequential(
                nn.Linear(hidden_size, mlp_dim), nn.SiLU(True), nn.Linear(mlp_dim, dim, bias=False)
            )
        else:
            self.speed_wps_head = WaypointHead(hidden_size, mlp_dim, dim)
        self.heads["speed_wps"] = self.speed_wps_head
        self.queries['speed_wps'] = self.query_embeds_speed
        self.sizes['speed_wps'] = self.future_speed_waypoints
        self.order.append('speed_wps')

        # DeltaTok world-model queries: K learnable tokens whose LLM output is projected (NO
        # cumsum) to predict the FUTURE delta token(s). The MSE-vs-frozen-DeltaTok loss is
        # computed in DrivingModel.forward_loss; here we only inject the queries and expose
        # the projected prediction as 'world_prediction'.
        if world_num_queries > 0:
            self.query_embeds_world = nn.Parameter(0.02 * torch.randn((1, world_num_queries, hidden_size)))
            self.world_head = nn.Linear(hidden_size, world_feat_dim, bias=False)
            self.queries['world'] = self.query_embeds_world
            self.sizes['world'] = world_num_queries
            self.heads['world'] = self.world_head
            self.order.append('world')


    def forward(self,
            driving_example: DrivingExample,
            motion_spatial: Optional[Tensor] = None,   # [B, K, N, d] inverse-dynamics spatial map
            motion_global: Optional[Tensor] = None,    # [B, K, d]    inverse-dynamics global feature
            goal_tokens: Optional[Tensor] = None,      # [B, n_g, q_dim] wp_encoder(target_point)
            speed_scalar: Optional[Tensor] = None,     # [B] or [B,1] ego speed in m/s
            **kwargs
            ) -> Dict[str, Tensor]:

        try:
            driving_input = driving_example.driving_input
        except AttributeError:
            driving_input = driving_example

        b = driving_input.camera_images.shape[0]
        inputs = None

        # GUARD: a refiner exists but no motion was handed in => the caller forgot the fusion kwargs
        # and these queries will be built UNREFINED. This exact omission at the second (inference)
        # call site made the model train WITH the fusion and predict WITHOUT it; the paired ablation
        # showed |traj change| = 0.0000 while the refiner had ||W|| = 1.61. Warn loudly (once) rather
        # than raise, because dreamer/language-only batches legitimately have no delta_frames.
        if self.query_refiner is not None and motion_spatial is None:
            if not getattr(self, "_warned_no_motion", False):
                self._warned_no_motion = True
                print("[DrivingAdaptor] WARNING: query_refiner is present but motion_spatial=None — "
                      "queries are UNREFINED for this call. Expected only for batches without "
                      "delta_frames; if it appears at inference, a call site is missing the fusion "
                      "kwargs (motion_spatial/motion_global/goal_tokens/speed_scalar).", flush=True)

        for input_type in self.order:
            query_embed = self.queries[input_type]
            q = query_embed.expand(b, -1, -1)

            # Inverse-dynamics-guided refinement of the ACTION queries (IDOL-style). The future is
            # injected here — one cross-attention from the trajectory head — instead of as a gated
            # residual on the 512 perception tokens behind the whole LLM. Horizon k is matched to the
            # queries covering that time slice, so transition k <-> waypoint k is structural.
            if (self.query_refiner is not None and motion_spatial is not None
                    and input_type in self.refine_types):
                K = motion_spatial.shape[1]
                n = q.shape[1]
                if K == 1:
                    q = self.query_refiner(q, motion_spatial[:, 0], motion_global[:, 0],
                                           goal=goal_tokens, speed=speed_scalar)
                else:
                    # query i (of n, ordered in time) -> horizon floor(i*K/n)
                    parts = []
                    for k in range(K):
                        lo, hi = (k * n) // K, ((k + 1) * n) // K
                        if hi <= lo:
                            continue
                        parts.append(self.query_refiner(
                            q[:, lo:hi], motion_spatial[:, k], motion_global[:, k],
                            goal=goal_tokens, speed=speed_scalar))
                    q = torch.cat(parts, dim=1) if parts else q

            inputs = q if inputs is None else torch.cat((inputs, q), dim=1)

        inputs_mask = torch.ones_like(inputs[:, :, 0], dtype=torch.bool)

        return {"inputs": inputs, "inputs_mask": inputs_mask}

    def get_predictions(
        self, 
        features: Tensor,
        logits: Optional[Tensor] = None
    ) -> Dict:

        current_index = 0
        predictions = {}
        for i, input_type in enumerate(self.order):
            size = self.sizes[input_type]

            feature = features[:, current_index: current_index + size]
            if input_type == 'world':
                prediction = self.heads[input_type](feature)          # feature regression, no cumsum
            else:
                prediction = self.heads[input_type](feature).cumsum(1)

            predictions[input_type] = prediction
            current_index += size

        return predictions


    def compute_loss(
        self, adaptor_features: Tensor, adaptor_logits: Tensor, _inputs: Dict[str, Tensor], example: DrivingExample
    ) -> Dict[str, Tuple[Tensor, Tensor]]:
        label = example.driving_label
        assert label is not None
        
        if self.predict_route_as_wps:
            label_route = label.path
        else:
            label_route = None

        if self.speed_wps_mode == '2d':
            label_speed_wps = label.waypoints[:, : self.future_speed_waypoints]
        elif self.speed_wps_mode == '1d':
            label_speed_wps = label.waypoints_1d
        else:
            label_speed_wps = None

        current_index = 0
        loss_dict = {}
        for i, input_type in enumerate(self.order):
            size = self.sizes[input_type]
            features_tmp = adaptor_features[:, current_index: current_index + size]

            if input_type == 'world':
                # DeltaTok world-model head: project to delta-token space (no cumsum, no label
                # here). The MSE-vs-frozen-DeltaTok loss is computed in DrivingModel.forward_loss,
                # which reads this back from pred_labels['world_prediction'].
                loss_dict["world_prediction"] = self.heads[input_type](features_tmp)
                current_index += size
                continue

            label = locals()[f'label_{input_type}']

            prediction = self.heads[input_type](features_tmp).cumsum(1)
            loss = F.smooth_l1_loss(prediction, label, reduction="none").sum(-1)

            # Per-sample mask: language-only pre-takeover frames set action_valid=False.
            wp_mask = torch.ones_like(loss, dtype=torch.long)
            action_valid = getattr(example.driving_label, "action_valid", None)
            if action_valid is not None:
                wp_mask = wp_mask * action_valid.to(loss.device).view(-1, *([1] * (loss.dim() - 1))).long()
            loss_dict[f"{input_type}_loss"] = (loss, wp_mask)
            loss_dict[f"{input_type}_prediction"] = prediction
            loss_dict[f"{input_type}_label"] = label
            current_index += size

        return loss_dict


class LanguageAdaptor(nn.Module):
    def __init__(self, language_model):
        super().__init__()
        self.embed_tokens = language_model.model.embed_tokens
        if hasattr(language_model.model, "lm_head"):
            self.lm_head = language_model.model.lm_head
        elif hasattr(language_model.model, "embed_out"):
            self.lm_head = language_model.model.embed_out
        elif hasattr(language_model.model.base_model.model, 'output'):
            self.lm_head = language_model.model.base_model.model.output
        else:
            raise ValueError("Language model must have `lm_head` or `embed_out` attribute.")


    def forward(self, example: DrivingExample, inference=False, **kwargs) -> Dict[str, Tensor]:
        try:
            driving_input = example.driving_input
        except AttributeError:
            driving_input = example
            
        b = driving_input.camera_images.size(0)
        
        if inference:
            label = driving_input.prompt_inference
        else:
            label = driving_input.prompt
            
        if label is not None:
            ids = label.phrase_ids.long()
            ids_valid = label.phrase_valid  # true => is fed into model
            ids_mask = label.loss_masking # true => takes part in loss

        inputs = self.embed_tokens(ids.clamp(min=0, max=self.embed_tokens.num_embeddings - 1))
        return {"inputs": inputs, "inputs_mask": ids_valid, "_ids": ids, "_ids_mask": ids_mask}

    def compute_loss(
        self, adaptor_features: Tensor, adaptor_logits: Tensor, inputs: Dict[str, Tensor], example: DrivingExample
    ) -> Dict[str, Tuple[Tensor, Tensor]]:
        del example

        if adaptor_logits is None:
            adaptor_logits = self.lm_head(adaptor_features[:, :-1])
        else:
            adaptor_logits = adaptor_logits[:, :-1]
        labels = torch.where(inputs["_ids_mask"], inputs["_ids"], -1)
        # Shift by 1 for next token prediction
        labels = labels[:, 1:]
        language_loss = F.cross_entropy(
            adaptor_logits.flatten(0, -2), labels.flatten(), ignore_index=-1, reduction="none"
        ).view_as(labels)
        return {"language_loss": (language_loss, labels.ne(-1))}

class AdaptorList(nn.Module):
    """
    Each adaptor is responsible for converting a driving example
    to a sequence of tokens and computing the loss on the token outputs.
    Adaptors are only used during training.
    """

    def __init__(
        self,
        driving: Optional[DrivingAdaptor] = None,
        language: Optional[LanguageAdaptor] = None,
    ):
        super().__init__()
        self.driving = driving
        self.language = language

    @property
    def adaptors(self):
        dct: Dict[str, Adaptor] = {}
        if self.language is not None:
            dct["language"] = self.language
        if self.driving is not None:
            dct["driving"] = self.driving
        return dct

    def forward(self, example: DrivingExample, **kwargs) -> Dict[str, Tensor]:
        """
        Construct input embeddings for the given driving example.
        """

        input_dict: Dict[str, Tensor] = {}
        inputs_list: List[Tensor] = []
        inputs_mask_list: List[Tensor] = []

        for key, adaptor in self.adaptors.items():
            adaptor_input_dict = adaptor.forward(example, **kwargs)
            inputs_list.append(adaptor_input_dict["inputs"])
            inputs_mask_list.append(adaptor_input_dict["inputs_mask"])
            input_dict.update({key + "_" + k: v for k, v in adaptor_input_dict.items()})

        inputs = torch.cat(inputs_list, dim=1)
        inputs_mask = torch.cat(inputs_mask_list, dim=1)
        split_sizes = torch.as_tensor([x.size(1) for x in inputs_list])
        arange = torch.arange(inputs.size(0), device=inputs.device)[:, None]

        # Apply random permutation of modalities during training
        rand_perm = torch.arange(inputs.size(1), device=inputs.device).expand(inputs.size(0), -1)
        # Apply permutation to move invalid tokens to end of sequence
        valid_perm = inputs_mask[arange, rand_perm].byte().argsort(dim=-1, descending=True, stable=True)
        perm = rand_perm.gather(1, valid_perm)

        input_dict["inputs"] = inputs[arange, perm]
        input_dict["inputs_mask"] = inputs_mask[arange, perm]
        input_dict["perm"] = perm
        input_dict["split_sizes"] = split_sizes
        return input_dict

    def compute_loss(
        self, features: Tensor, logits: Tensor, input_dict: Dict[str, Tensor], example: DrivingExample
    ) -> Dict[str, Tuple[Tensor, Tensor]]:
        """
        Distributes the output embeddings from the transformer to
        the correct loss function and returns a dictionary of losses.
        """

        features_by_adaptor = self.split_outputs_by_adaptor(input_dict, features)
        logits_by_adaptor = self.split_outputs_by_adaptor(input_dict, logits)

        loss_dict: Dict[str, Tuple[Tensor, Tensor]] = {}

        # Compute loss in each adaptor
        loss_dict: Dict[str, Tuple[Tensor, Tensor]] = {}
        for key, adaptor in self.adaptors.items():
            adaptor_input_dict = _gather_from_dict(input_dict, key + "_")
            adaptor_features = features_by_adaptor[key]
            adaptor_logits = logits_by_adaptor[key]
            losses = adaptor.compute_loss(adaptor_features, adaptor_logits, adaptor_input_dict, example)
            loss_dict.update(losses)

        return loss_dict

    def split_outputs_by_adaptor(self, input_dict: Dict[str, Tensor], outputs: Tensor) -> Dict[str, Tensor]:
        """
        Splits the output tensor into the correct output for each adaptor, according to the
        split_sizes in the input_dict.
        """
        # First reverse permutation
        inv_perm = input_dict["perm"].argsort(-1)
        arange = torch.arange(inv_perm.size(0), device=inv_perm.device)[:, None]
        outputs = outputs[arange, inv_perm]

        # Now split output for each adaptor
        split_sizes = [int(x) for x in input_dict["split_sizes"]]
        outputs_list = list(outputs.split(split_sizes, dim=1))
        return {key: outputs_list[i] for i, key in enumerate(self.adaptors.keys())}


def _gather_from_dict(d: Dict[str, Tensor], prefix: str):
    out: Dict[str, Tensor] = {}  # dict comprehensions with if not supported
    for k, v in d.items():
        if k.startswith(prefix):
            out[k[len(prefix) :]] = v
    return out