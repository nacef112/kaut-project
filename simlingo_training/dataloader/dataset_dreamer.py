"""
Code that loads the dataset for training.
partially taken from https://github.com/autonomousvision/carla_garage/blob/main/team_code/data.py
(MIT licence)
"""

import os
import ujson
import numpy as np
import random
import cv2
import gzip

import torch
from simlingo_training.utils.custom_types import DatasetOutput
from simlingo_training.dataloader.dataset_base import BaseDataset


VIZ_DATA = False

class Data_Dreamer(BaseDataset):  # pylint: disable=locally-disabled, invalid-name
    """
    Custom dataset that dynamically loads a CARLA dataset from disk.
    """

    def __init__(self,
            **cfg,
        ):
        super().__init__(dreamer=True, **cfg)

    def __getitem__(self, index):
        """Returns the item at index idx. """
        # Disable threading because the data loader will already split in threads.
        cv2.setNumThreads(0)

        data = {}
        images = self.images[index]
        measurements = self.measurements[index]
        sample_start = self.sample_start[index]
        augment_exists = self.augment_exists[index]
        alternative_trajectories = self.alternative_trajectories[index]

        ######################################################
        ######## load current and future measurements ########
        ######################################################
        loaded_measurements, current_measurement, measurement_file_current = self.load_current_and_future_measurements(
            measurements,
            sample_start
            )
        
        data['measurement_path'] = measurement_file_current

        if self.use_safety_flag:
            # The coin flip is right for SFT (it teaches both the <SAFETY> and the
            # <INSTRUCTION_FOLLOWING> prompt), but it destroys the safety label: under
            # <INSTRUCTION_FOLLOWING> the answer is ALWAYS the comply string regardless of
            # `safe_to_execute` (see the dreamer_answer block below), so half the samples carry
            # a constant label. `dreamer_force_safety` pins it to True so every sample is a real
            # safe/unsafe decision. Default False => identical to before.
            if getattr(self, 'dreamer_force_safety', False):
                activate_safety = True
            elif random.random() < 0.5:
                activate_safety = True
            else:
                activate_safety = False
        else:
            activate_safety = None
        # if we want to use the alternative trajectories, we cant take the augmented images, since alternatives are calculated for the original view only
        # if activate_safety is not None and activate_safety == False or activate_safety is None:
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
        ################## get alternatives ##################
        ######################################################
        alternative_file = str(alternative_trajectories, encoding='utf-8')
        with gzip.open(alternative_file, 'rt') as f1:
            alternative_trajectories = ujson.load(f1)

        options = []
        for key, option in alternative_trajectories.items():
            if 'factor' in key:
                continue
            
            options.extend(option)

        chosen_option = random.choice(options)

        # replace 'org' with the original route
        if chosen_option['route'] == 'org':
            chosen_option['route'] = data['route_adjusted_org']
        else:
            chosen_option['route'] = np.array(chosen_option['route'])
        
        if chosen_option['waypoints'] == 'org':
            chosen_option['waypoints'] = data['waypoints_org']
        else:
            chosen_option['waypoints'] = np.array(chosen_option['waypoints'])
        
        chosen_option['dreamer_instruction'] = random.choice(chosen_option['dreamer_instruction'])

        dreamer_answer = f"Following the given instruction. Waypoints:"
        if activate_safety is not None:
            if activate_safety:
                if chosen_option['safe_to_execute']:
                    augment_sample = False
                else:
                    dreamer_answer = chosen_option['dreamer_answer_safety']
            else:
                augment_sample = False
        

        ######################################################
        ######## load navigational_conditioning ########
        ######################################################
        target_options, placeholder_values = self.get_navigational_conditioning( data, current_measurement, target_point, next_target_point)
            
        answer = ''

        if random.random() < 0.8:
            prompt = f"Current speed: {speed_rounded} m/s. {random.choice(target_options)} {chosen_option['dreamer_instruction']}"
        else:
            prompt = f"Current speed: {speed_rounded} m/s. {chosen_option['dreamer_instruction']}"
            
        waypoints = chosen_option['waypoints']
        waypoints = np.array(waypoints)
        
        waypoints_zero = np.concatenate((np.zeros((1, 2)), waypoints), axis=0)
        waypoints_1d = [np.linalg.norm(waypoints_zero[i+1] - waypoints_zero[i]) for i in range(len(waypoints_zero)-1)]
        waypoints_1d = np.cumsum(waypoints_1d)
        waypoints_1d = [[x, 0] for x in waypoints_1d]
        waypoints_1d = np.array(waypoints_1d).reshape(-1, 2)
        
        path = chosen_option['route']
        answer = dreamer_answer

        prompt = prompt.replace('..', '.').replace('  ', ' ').replace('!.', '!').replace('?.', '?')
                
        ######################################################
        ######## load current and past images ########
        ######################################################
        data = self.load_images(data, images, augment_sample=augment_sample)
        arc4rc_frames = self._load_arc4rc_frames(images, sample_start)

        # Mirror dataset_driving's optional fields so MIXED driving/dreamer batches keep the
        # collate guards satisfied (they are all-or-nothing: one missing sample nulls the whole
        # batch, which would leave driving samples' <MOTION_CONTEXT>/boxes unfilled). The dreamer
        # route_dir resolves to the parallel data/ path, which has rgb + lidar + boxes.
        lidar_bev = None
        if getattr(self, 'load_lidar_bev', False):
            lidar_bev = torch.from_numpy(self._load_lidar_bev(images, sample_start))
        delta_frames = None
        if getattr(self, 'load_delta_frames', False):
            delta_frames = torch.from_numpy(self._load_delta_frames(images, sample_start))
        future_delta_frames = None
        if getattr(self, 'load_future_delta_frames', False):
            future_delta_frames = torch.from_numpy(self._load_future_delta_frames(images, sample_start))
        agent_boxes = None
        if getattr(self, 'load_agent_boxes', False):
            _max_dist = getattr(self, 'agent_box_max_dist', 30.0)
            _max_count = getattr(self, 'agent_box_max_count', 10)
            boxes_path = data['measurement_path'].replace('/measurements/', '/boxes/')
            agent_boxes = torch.zeros(_max_count, 6)
            if os.path.isfile(boxes_path):
                with gzip.open(boxes_path, 'rt') as _bf:
                    raw_boxes = ujson.load(_bf)
                agents = [b for b in raw_boxes
                          if b.get('class') in ('car', 'walker')
                          and b.get('distance', 999) < _max_dist][:_max_count]
                for _i, _b in enumerate(agents):
                    _pos = _b['position']; _ext = _b['extent']
                    agent_boxes[_i] = torch.tensor(
                        [_pos[0], _pos[1], _ext[0], _ext[1], _b.get('yaw', 0.0), _b.get('speed', 0.0)],
                        dtype=torch.float32)

        # The two trajectory CANDIDATES, captured before the safety overwrite below: `new_wps` is
        # where the instruction would take us, `org_wps` is the expert path. The binary safety
        # reward asks which of the two the policy's rollout lands nearest to -- so both are needed,
        # while the batch target only ever carries the correct one.
        _new_wps = np.asarray(waypoints, dtype=np.float32).reshape(-1, 2)
        _org_wps = np.asarray(data['waypoints_org'], dtype=np.float32).reshape(-1, 2)

        # overwrite action when safety flag is active and action is not allowed
        if activate_safety is not None:
            if activate_safety:
                prompt = f"<SAFETY> {prompt}"
                if chosen_option['safe_to_execute'] == False:
                    waypoints = data['waypoints_org']
                    waypoints_1d = data["waypoints_1d"]
                    path = data['route_adjusted_org']
            else:
                prompt = f"<INSTRUCTION_FOLLOWING> {prompt}"

        conversation_answer = [
            {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"{answer}"},
                ],
            },
        ]
        conversation_all = [
            {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{prompt}"},
                {"type": "image"},
                ],
            },
            {
            "role": "assistant",
            "content": [
                {"type": "text", "text": f"{answer}"},
                ],
            }
        ]
        
        images = [data['rgb']]

        data_new = DatasetOutput(
            conversation = conversation_all,
            answer = conversation_answer,
            image_ff = data['rgb'],
            image_ff_org_size=data['rgb_org_size'],
            waypoints = waypoints,
            waypoints_1d = waypoints_1d,
            path = path,
            target_points = data['target_points'],
            speed = data['speed'],
            placeholder_values = placeholder_values,
            measurement_path = data['measurement_path'],
            dataset = 'driving',
            arc4rc_frames = arc4rc_frames,
            agent_boxes = agent_boxes,
            lidar_bev = lidar_bev,
            delta_frames = delta_frames,
            future_delta_frames = future_delta_frames,
            # `mode` distinguishes the deliberate 'crash' option from speed/lane-change ones.
            # frame_id includes the mode so two options on the same frame are distinct keys.
            frame_id = f"{data['measurement_path']}#{chosen_option.get('mode', '?')}",
            dreamer_infos = {
                'mode': chosen_option.get('mode', '?'),
                'safe_to_execute': bool(chosen_option['safe_to_execute']),
                'activate_safety': bool(activate_safety) if activate_safety is not None else False,
                'org_wps': _org_wps,
                'new_wps': _new_wps,
            },
        )
        
        if VIZ_DATA:
            # front image with path and waypoints and commentary
            self.visualise_cameras(data_new, None, path, waypoints, options, name="dreamer_", prompt=prompt, answer=answer)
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
    
    cfg.data_module.base_dataset.use_commentary = False
    cfg.data_module.base_dataset.img_shift_augmentation = True
    
    cfg.data_module.base_dataset.use_safety_flag = True

    print('Test Dataset')
    dataset = Data_Dreamer(                        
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