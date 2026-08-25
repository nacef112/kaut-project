"""
Code that loads the dataset for training.
partially taken from https://github.com/autonomousvision/carla_garage/blob/main/team_code/data.py
(MIT licence)
"""

import os
import ujson
import json
import numpy as np
import random
import cv2
import re
import gzip

import torch
from simlingo_training.utils.custom_types import DatasetOutput
from simlingo_training.dataloader.dataset_base import BaseDataset


VIZ_DATA = False

# path -> CoT dict, shared by every Data_Driving instance inside one worker process
_VLM_COT_CACHE: dict = {}

# Correct commentary templates for scenarios whose generated labels are wrong.
# The generator treats all vehicle_hazard cases as "follow the car in front",
# missing the semantic difference between a leading vehicle and a priority/crossing vehicle.
_YIELD_EMERGENCY_TEMPLATES = [
    "Give way to the emergency vehicle.",
    "Pull over to the right and let the emergency vehicle pass.",
    "Yield to the emergency vehicle approaching from behind.",
    "Make way for the emergency vehicle.",
    "Give right of way to the emergency vehicle.",
    "Stop and let the emergency vehicle through.",
    "Move aside and allow the emergency vehicle to pass.",
    "Yield the road to the emergency vehicle.",
    "Hold back and give priority to the emergency vehicle.",
    "Allow the emergency vehicle to proceed first.",
]
_YIELD_PRIORITY_JUNCTION_TEMPLATES = [
    "Yield. Give way to the vehicle crossing the junction with right of way.",
    "Wait for the oncoming vehicle to clear the junction before proceeding.",
    "The approaching vehicle has right of way at this junction. Wait for it to pass.",
    "Yield to the vehicle crossing with priority at the junction.",
    "Hold your position. The crossing vehicle has right of way.",
    "Give way to the priority vehicle before entering the junction.",
    "Yield the right of way to the oncoming traffic at the junction.",
    "Wait for the vehicle with priority to pass before proceeding through the junction.",
    "Yield. The oncoming vehicle is crossing with right of way.",
    "Do not enter the junction yet. Give way to the approaching priority vehicle.",
]
_NONSIG_JUNCTION_APPROACH_TEMPLATES = [
    "Yield. Wait for the approaching traffic before turning.",
    "Pay attention to the vehicles coming towards the junction. Yield before proceeding.",
    "Hold your position. Oncoming vehicles are approaching the junction.",
    "Yield to the oncoming traffic before entering the junction.",
    "Wait for the vehicles approaching the junction to clear before proceeding.",
]
_YIELD_SCENARIOS = {
    'YieldToEmergencyVehicle': _YIELD_EMERGENCY_TEMPLATES,
    'OppositeVehicleTakingPriority': _YIELD_PRIORITY_JUNCTION_TEMPLATES,
    'PriorityAtJunction': _YIELD_PRIORITY_JUNCTION_TEMPLATES,
}

class Data_Driving(BaseDataset):  # pylint: disable=locally-disabled, invalid-name
    """
    Custom dataset that dynamically loads a CARLA dataset from disk.
    """

    def __init__(self,
            **cfg,
        ):
        super().__init__(dreamer=False, **cfg)

    def __getitem__(self, index):
        """Returns the item at index idx. """
        # Disable threading because the data loader will already split in threads.
        cv2.setNumThreads(0)

        data = {}
        images = self.images[index]
        measurements = self.measurements[index]
        sample_start = self.sample_start[index]
        augment_exists = self.augment_exists[index]

        ######################################################
        ######## load current and future measurements ########
        ######################################################
        loaded_measurements, current_measurement, measurement_file_current = self.load_current_and_future_measurements(
            measurements,
            sample_start
            )
        
        data['measurement_path'] = measurement_file_current

        # Determine whether the augmented camera or the normal camera is used.
        if augment_exists and random.random() <= self.img_shift_augmentation_prob and self.img_shift_augmentation:
            augment_sample = True
            aug_rotation = current_measurement['augmentation_rotation']
            aug_translation = current_measurement['augmentation_translation']
        else:
            augment_sample = False
            aug_rotation = 0.0
            aug_translation = 0.0


        ######################################################
        ################## load waypoints ####################
        ######################################################
        data = self.load_waypoints(data, loaded_measurements, aug_translation, aug_rotation)
       
        speed_rounded = round(current_measurement['speed'], 1)
        data['speed'] = current_measurement['speed']

        data = self.load_route(data, current_measurement, aug_translation, aug_rotation)

        target_point = np.array(current_measurement['target_point'])
        target_point = self.augment_target_point(target_point, y_augmentation=aug_translation, yaw_augmentation=aug_rotation)
        next_target_point = np.array(current_measurement['target_point_next'])
        next_target_point = self.augment_target_point(next_target_point, y_augmentation=aug_translation, yaw_augmentation=aug_rotation)

        ######################################################
        ################## get commentary & qa ##################
        ######################################################
        commentary_exists = False
        commentary = ''
        if self.use_commentary:
            commentary_file_path = measurement_file_current.replace('measurements', 'commentary').replace('data/', 'commentary/') # TODO: move to config
            # do not use evaluation routes!!!
            if 'validation_' in commentary_file_path:
                commentary_exists = False
            else:
                try:
                    with gzip.open(commentary_file_path, 'rt') as f:
                        commentary_file = ujson.load(f)
                        commentary_exists = True
                except (FileNotFoundError, ujson.JSONDecodeError):
                    commentary_exists = False
                    commentary_file = None

                if commentary_file is not None:

                    commentary = commentary_file['commentary']
                    scenario_name = commentary_file.get('scenario_name', '')

                    # Override mislabeled commentary for yield/priority scenarios.
                    # The generator labels these as "follow the car in front" because it
                    # doesn't distinguish crossing/priority vehicles from leading vehicles.
                    # Disable with base_dataset.yield_commentary_fix=False to revert.
                    _yield_fix_enabled = getattr(self, 'yield_commentary_fix', True)
                    if _yield_fix_enabled and scenario_name in _YIELD_SCENARIOS:
                        yield_kws = ('emergency', 'give way', 'yield', 'priority', 'right of way', 'pull over')
                        if not any(kw in commentary.lower() for kw in yield_kws):
                            commentary = random.choice(_YIELD_SCENARIOS[scenario_name])

                    elif _yield_fix_enabled and scenario_name == 'NonSignalizedJunctionLeftTurn':
                        # Override only when commentary is generic and doesn't describe
                        # the junction approach context at all.
                        junction_kws = ('junction', 'yield', 'oncoming', 'approaching', 'pay attention', 'give way')
                        if (not any(kw in commentary.lower() for kw in junction_kws)
                                and 'stay behind' in commentary.lower()
                                and random.random() < 0.5):
                            commentary = random.choice(_NONSIG_JUNCTION_APPROACH_TEMPLATES)

                    # we only augment in 60% of the cases and use the default commentary in 40% of the cases
                    # augmentation is used to increase generalization to a broader set of sentences
                    # but we do not want to overfit to the augmented sentences
                    elif self.commentary_augmentation and random.random() < 0.6:
                        if commentary_file['commentary_template'] in self.templates_commentary:
                            commentary = random.choice(self.templates_commentary[commentary_file['commentary_template']])
                            for key, value in commentary_file['placeholder'].items():
                                if key in commentary:
                                    commentary = commentary.replace(key, value)
                            # regex check if <OBJECT> or <LOCATION> or any other <> is still in commentary, if so use default commentary_file['commentary']
                            if re.search(r'<.*?>', commentary):
                                print(f"WARNING: {commentary} contains placeholders that are not replaced. Using default commentary.")
                                commentary = commentary_file['commentary']

                    commentary = commentary.replace('..', '.')
                    commentary = commentary.replace('in in', 'in')

        ######################################################
        ################## get CSR (interaction CoT) #########
        ######################################################
        # CSR = Counterfactual Scene-Graph Reasoning label (relational CoT on interaction
        # frames + counterfactual on takeover frames). Loaded like commentary from a `csr/`
        # sibling dir; only present on interaction frames, so csr_exists is often False and we
        # cleanly fall back to commentary. It already resolves yield/priority (expert-anchored),
        # so it does not need the commentary yield-override above.
        csr_exists = False
        csr = ''
        if getattr(self, 'use_csr', False):
            csr_file_path = measurement_file_current.replace('measurements', 'csr').replace('data/', 'csr/')
            if 'validation_' in csr_file_path:
                csr_exists = False
            else:
                try:
                    with gzip.open(csr_file_path, 'rt') as f:
                        csr_file = ujson.load(f)
                    csr = csr_file.get('csr', '')
                    csr_exists = bool(csr)
                except (FileNotFoundError, ujson.JSONDecodeError):
                    csr_exists = False

        qa_exists = False
        if self.use_qa:
            qa_path = measurement_file_current.replace('measurements', 'vqa').replace('data/', 'drivelm/')
            if 'validation_' in qa_path:
                qa_exists = False
            else:
                try:
                    with gzip.open(qa_path, 'rt') as f:
                        qa = ujson.load(f)
                    qa_exists = True
                except (FileNotFoundError, ujson.JSONDecodeError):
                    qa_exists = False
                    qa = None

            if qa_exists:
                qas = qa['QA']
                qas = [values for values in qas.values()] # list of lists
                qas = [item for sublist in qas for item in sublist] # flatten list
                while True:
                    qa_chosen = random.choice(qas)
                    qa_question = qa_chosen['Q']
                    qa_answer = qa_chosen['A']
                    
                    # TODO: make this nicer!!!
                    if 'There are no pedestrians.' in qa_answer or \
                            'There is no traffic light' in qa_answer or \
                            'There are no pedestrians.' in qa_answer or \
                            'No, the ego vehicle is not affected by a stop sign.' in qa_answer or \
                            'No, the ego vehicle is not affected by a junction.' in qa_answer or \
                            'There is no traffic light affecting the ego vehicle.' in qa_answer or \
                            'There is no stop sign affecting the ego vehicle.' in qa_answer or \
                            'There is no junction affecting the ego vehicle.' in qa_answer or \
                            'It is not possible to tell' in qa_answer or \
                            'There is no reason for the ego vehicle to brake.' in qa_answer:
                        # only keep in 20% of the cases
                        if random.random() < 0.2:
                            break
                    else:
                        break
                
                # we only augment in 60% of the cases and use the default QA in 40% of the cases
                # augmentation is used to increase generalization to a broader set of sentences
                # but we do not want to overfit to the augmented sentences
                if self.qa_augmentation and random.random() < 0.6:
                    qa_question_org = qa_question
                    qa_answer_org = qa_answer
                    locations = [
                        'nearby to the front of the ego vehicle',
                        'nearby to the front right of the ego vehicle',
                        'nearby to the front left of the ego vehicle',
                        'nearby on the left side of the ego vehicle',
                        'far to the front left of the ego vehicle',
                        'far to the front right of the ego vehicle',
                        'far to the front of the ego vehicle',
                        'far to the left side of the ego vehicle',
                        'far to the right side of the ego vehicle',
                        'to the front of the ego vehicle',
                        'to the front right of the ego vehicle',
                        'to the front left of the ego vehicle',
                        'on the left side of the ego vehicle',
                        'on the right side of the ego vehicle',
                    ]
                    objects = [value['Visual_description'] for key, value in qa['key_object_infos'].items()]
                    q_objects = []
                    a_objects = []
                    for object_type in objects:
                        if object_type in qa_question:
                            qa_question = qa_question.replace(object_type, '<OBJECT>')
                            q_objects.append(object_type)
                        if object_type in qa_answer:
                            qa_answer = qa_answer.replace(object_type, '<OBJECT>')
                            a_objects.append(object_type)
                    
                    q_location = ''
                    a_location = ''
                    for location in locations:
                        if location in qa_question:
                            qa_question = qa_question.replace(location, '<LOCATION>')
                            q_location = location
                        if location in qa_answer:
                            qa_answer = qa_answer.replace(location, '<LOCATION>')
                            a_location = location
                        
                    q_distance = re.search(r'in (\d+) m', qa_question)
                    qa_question = re.sub(r'in \d+ m', 'in <DISTANCE>', qa_question)
                    a_distance = re.search(r'in (\d+) m', qa_answer)
                    qa_answer = re.sub(r'in \d+ m', 'in <DISTANCE>', qa_answer)
                    if len(q_objects)==0:
                        q_objects = ['']
                    if len(a_objects)==0:
                        a_objects = ['']
                    
                    # in 40% of the cases we do not augment the question
                    if len(q_objects) > 1 or len(a_objects) > 1 or random.random() < 0.4: 
                        qa_question = qa_question_org
                        qa_answer = qa_answer_org
                    else:
                        if qa_question in self.q_augment:
                            qa_question = random.choice(self.q_augment[qa_question]).replace('<OBJECT>', q_objects[0]).replace('<LOCATION>', q_location)
                            if q_distance:
                                qa_question = qa_question.replace('<DISTANCE>', q_distance.group(1))
                        else:
                            print(f"WARNING: {qa_question} not in q_augment. Using default question.")
                            qa_question = qa_question_org
                        if qa_answer in self.a_augment:
                            qa_answer = random.choice(self.a_augment[qa_answer]).replace('<OBJECT>', a_objects[0]).replace('<LOCATION>', a_location)
                            if a_distance:
                                qa_answer = qa_answer.replace('<DISTANCE>', a_distance.group(1))
                        else:
                            print(f"WARNING: {qa_answer} not in a_augment. Using default answer.")
                            qa_answer = qa_answer_org

        ######################################################
        ######## load recovery CoT (optional) ########
        ######################################################
        recovery_exists = False
        recovery_cot, recovery_language_only = '', False
        # ---- VLM chain-of-thought annotations (vlm_cot_170k.pkl) --------------------------
        # 170,241 entries keyed "<route_dir_basename>/<frame_id>" -> CoT text. The key is
        # deliberately machine-INDEPENDENT: the sibling .jsonl stores absolute `frame` paths from
        # the annotating machine, which resolve 0/3000 here. Verified on this box: 2883/2883 routes
        # and 2000/2000 sampled frames resolve from the pkl keys.
        # Loaded lazily and cached on the instance so each dataloader worker pays it once (~35 MB).
        vlm_cot, vlm_cot_exists = '', False
        if getattr(self, 'use_vlm_cot', False):
            # MODULE-level cache keyed by path, NOT per-instance. The datamodule builds one
            # Data_Driving per bucket (41 of them), so an instance-level cache made every worker
            # load the 35 MB pkl once PER BUCKET -- measured 389+ loads instead of ~32, i.e. about
            # 1.4 GB of duplicated dict per worker. Correctness was unaffected (identical copies),
            # but it is pure waste and slows worker startup.
            _pth = getattr(self, 'vlm_cot_path', '')
            if _pth not in _VLM_COT_CACHE:
                import pickle as _pk
                try:
                    with open(_pth, 'rb') as _f:
                        _VLM_COT_CACHE[_pth] = _pk.load(_f)
                    print(f"[vlm_cot] loaded {len(_VLM_COT_CACHE[_pth])} annotations from {_pth}",
                          flush=True)
                except Exception as _e:
                    print(f"[vlm_cot] FAILED to load {_pth}: {_e}", flush=True)
                    _VLM_COT_CACHE[_pth] = {}
            self._vlm_cot_map = _VLM_COT_CACHE[_pth]
            _parts = measurement_file_current.split('/')
            try:
                _route = _parts[_parts.index('measurements') - 1]
                _fid = _parts[-1].replace('.json.gz', '')
                _hit = self._vlm_cot_map.get(f"{_route}/{_fid}")
            except (ValueError, IndexError):
                _hit = None
            if _hit:
                vlm_cot = _hit if isinstance(_hit, str) else (_hit.get('cot') or '')
                vlm_cot_exists = bool(vlm_cot)

        if getattr(self, 'use_recovery_cot', False):
            cot_subdir = getattr(self, 'recovery_cot_subdir', 'cot_compact')
            cot_path = measurement_file_current.replace('/measurements/', f'/{cot_subdir}/')
            if 'validation_' not in cot_path:
                try:
                    with gzip.open(cot_path, 'rt') as f:
                        _cot = ujson.load(f)
                    recovery_exists = True
                    recovery_cot = _cot.get('cot') or ''
                    recovery_language_only = bool(_cot.get('language_only', False))
                except (FileNotFoundError, ujson.JSONDecodeError):
                    recovery_exists = False

        ######################################################
        ######## load RFT ground-truth sidecar (FHR-GRPO) ########
        ######################################################
        rft_gt = None
        if recovery_exists:
            rft_path = measurement_file_current.replace('/measurements/', '/rft/').replace('.json.gz', '.json')
            try:
                import json as _json
                with open(rft_path) as _f:
                    rft_gt = _json.load(_f)
            except (FileNotFoundError, ValueError):
                rft_gt = None

        ######################################################
        ######## load navigational_conditioning ########
        ######################################################
        target_options, placeholder_values = self.get_navigational_conditioning( data, current_measurement, target_point, next_target_point)

        answer = ''
        action_valid = True   # False only for language-only (pre-takeover) recovery frames

        prompt_random = random.random()

        if vlm_cot_exists:
            # Same target shape as the recovery CoT branch: reasoning, then the waypoint marker,
            # so the trajectory heads still supervise normally (action_valid stays True).
            prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} What should the ego do next?"
            answer = f"{vlm_cot} Waypoints:"
            self.num_sampled_per_type['driving'] += 1

        elif recovery_exists:
            if recovery_language_only:
                prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} What should the ego do next?"
                answer = f"{recovery_cot}"
                action_valid = False
            else:
                prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} What should the ego do next?"
                answer = f"{recovery_cot} Waypoints:"
            self.num_sampled_per_type['driving'] += 1

        else:
            _p_csr = self.prompt_probabilities.get('csr', 0.0)
            if getattr(self, 'use_csr', False) and csr_exists and prompt_random < _p_csr:
                # CSR reasoning target: predict the relational/counterfactual CoT before the waypoints.
                prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} What should the ego do next?"
                answer = f"{csr} Waypoints:"
                self.num_sampled_per_type['csr'] += 1

            elif self.use_commentary and commentary_exists and prompt_random < (_p_csr + self.prompt_probabilities['commentary']):
                if random.random() < 0.2: # 20% of the time we give commentary as prompt
                    if random.random() < 0.5:
                        prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} {commentary} Predict the waypoints."
                    else:
                        prompt = f"Current speed: {speed_rounded} m/s. Command: {commentary} Predict the waypoints."
                    answer = f"Waypoints:"
                else:
                    # 80% of the time we want to predict commentary
                    prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} What should the ego do next?"
                    answer = f"{commentary} Waypoints:"
                self.num_sampled_per_type['commentary'] += 1

            elif self.use_qa and qa_exists and prompt_random < (_p_csr + self.prompt_probabilities['qa'] + self.prompt_probabilities['commentary']):
                prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} Q: {qa_question}"
                answer = f"A: {qa_answer}"
                self.num_sampled_per_type['qa'] += 1

            else:
                prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} Predict the waypoints."
                answer = f"Waypoints:"
                self.num_sampled_per_type['driving'] += 1

        # recalculate the probabilties after warmup (when more than 1000 samples have been sampled)
        # we do this in case we dont have qa or commentary for every sample otherwise it would lead to undersampling one of those
        if sum(self.num_sampled_per_type.values()) > 10000 and sum(self.num_sampled_per_type.values()) % 10000 == 0:
            self.prompt_probabilities = {key: 1/value for key, value in self.num_sampled_per_type.items()}
            self.prompt_probabilities = {key: value/sum(self.prompt_probabilities.values()) for key, value in self.prompt_probabilities.items()}
            print(f"Prompt probabilities: {self.prompt_probabilities}")
            print(f"Number of samples per type: {self.num_sampled_per_type}")
            
        answer = answer.replace('..', '.')
        prompt = prompt.replace('..', '.')

        ######################################################
        ######## load current and past images ########
        ######################################################
        data = self.load_images(data, images, augment_sample=augment_sample)
        

        conversation_answer = [
            {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"{answer}"},
                ],
            },
        ]
        user_content = [
            {"type": "text", "text": f"{prompt}"},
            {"type": "image"},
        ]
        if getattr(self, 'use_arc4rc_encoder', False) or getattr(self, 'use_dinov2b_encoder', False) \
                or getattr(self, 'load_lidar_bev', False):
            # LiDAR fusion also injects K fused tokens through <MOTION_CONTEXT> placeholders.
            user_content.append({"type": "motion"})

        conversation_all = [
            {
            "role": "user",
            "content": user_content,
            },
            {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"{answer}"},
                ],
            }
        ]
        
        images = [data['rgb']]

        arc4rc_frames = None
        if getattr(self, 'use_arc4rc_encoder', False) or getattr(self, 'use_dinov2b_encoder', False):
            arc4rc_frames = self._load_arc4rc_frames(self.images[index], sample_start)

        # Load nearby agent bounding boxes for collision avoidance loss.
        agent_boxes = None
        if getattr(self, 'load_agent_boxes', False):
            max_dist = getattr(self, 'agent_box_max_dist', 30.0)
            max_count = getattr(self, 'agent_box_max_count', 10)
            boxes_path = data['measurement_path'].replace('/measurements/', '/boxes/')
            agent_boxes = torch.zeros(max_count, 6)  # [x, y, ext_x, ext_y, yaw, speed]
            if os.path.isfile(boxes_path):
                with gzip.open(boxes_path, 'rt') as _bf:
                    raw_boxes = json.load(_bf)
                agents = [b for b in raw_boxes
                          if b.get('class') in ('car', 'walker')
                          and b.get('distance', 999) < max_dist][:max_count]
                for _i, _b in enumerate(agents):
                    _pos = _b['position']
                    _ext = _b['extent']
                    agent_boxes[_i] = torch.tensor(
                        [_pos[0], _pos[1], _ext[0], _ext[1],
                         _b.get('yaw', 0.0), _b.get('speed', 0.0)],
                        dtype=torch.float32
                    )

        # Load LiDAR BEV histogram for the LiDAR fusion branch.
        lidar_bev = None
        if getattr(self, 'load_lidar_bev', False):
            lidar_bev = torch.from_numpy(self._load_lidar_bev(self.images[index], sample_start))

        # Load the last frame pair for the DeltaTok temporal token.
        delta_frames = None
        if getattr(self, 'load_delta_frames', False):
            delta_frames = torch.from_numpy(self._load_delta_frames(self.images[index], sample_start, augment_sample=augment_sample))

        # Load the FUTURE frame pair (F_t, F_{t+gap}) — target for the DeltaTok world-model loss.
        future_delta_frames = None
        if getattr(self, 'load_future_delta_frames', False):
            future_delta_frames = torch.from_numpy(self._load_future_delta_frames(self.images[index], sample_start, augment_sample=augment_sample))

        data_new = DatasetOutput(
            conversation = conversation_all,
            answer = conversation_answer,
            image_ff = data['rgb'],
            image_ff_org_size=data['rgb_org_size'],
            waypoints = data["waypoints"],
            waypoints_1d = data["waypoints_1d"],
            path = data['route_adjusted'],
            target_points = data['target_points'],
            speed = data['speed'],
            placeholder_values = placeholder_values,
            measurement_path = data['measurement_path'],
            dataset = 'driving',
            action_valid = action_valid,
            rft_gt = rft_gt,
            frame_id = data['measurement_path'],
            arc4rc_frames=arc4rc_frames,
            agent_boxes=agent_boxes,
            lidar_bev=lidar_bev,
            delta_frames=delta_frames,
            future_delta_frames=future_delta_frames,
        )
        
        if VIZ_DATA:
            # front image with path and waypoints and commentary
            self.visualise_cameras(data_new, commentary, data['route_adjusted'], data['waypoints'], options=None, prompt=prompt, answer=answer, name="img")
        return data_new


if __name__ == "__main__":
    from hydra import compose, initialize
    from simlingo_training.config import TrainConfig
    
    # seed all
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    

    initialize(config_path="../config")
    cfg = compose(config_name="config")
    
    cfg.data_module.base_dataset.use_commentary = True
    cfg.data_module.base_dataset.use_qa = True
    cfg.data_module.base_dataset.img_shift_augmentation = False

    print('Test Dataset')
    dataset = Data_Driving(                        
                        split="train",
                        bucket_name='all',
                        **cfg.data_module,
                        **cfg.data_module.base_dataset,
    )

    for i in range(len(dataset)):
        # shuffle
        # i = np.random.randint(0, len(dataset))
        data = dataset[i]
        # print(data)
        # if i == 100:
        #     break