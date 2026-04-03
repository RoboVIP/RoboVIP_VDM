'''
    This is doing Franka-based RLDS structure-based with the ID system by a selection mechanism.
    This file is specifically served for the real robot diffusion policy cases. 
'''

import os, sys, shutil
import csv
import gc
import cv2
import time
import argparse
import h5py
import copy
import signal
import ffmpeg
import random
import json
import pickle
import imageio
import ast
import re
from PIL import Image
import warnings
import collections
import numpy as np
from skimage import measure
import math
from sklearn.cluster import KMeans
import tensorflow as tf
import tensorflow_datasets as tfds
import torch
from torchvision import transforms
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration, AutoTokenizer, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from sam2.build_sam import build_sam2_video_predictor
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import hf_hub_download


# Modify
warnings.filterwarnings('ignore', category=UserWarning)
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)     # Must set this; else, the TF consume all GPU mem at once.


# Import files from the local folder
root_path = os.path.abspath('.')
sys.path.append(root_path)
from preprocess.robo_engine.infer_engine import RoboEngineRobotSegmentation
from preprocess.robo_engine.infer_engine import RoboEngineObjectSegmentation
from preprocess.segment_RobObj_regular import VLM_inference, binary_image_processing, temporal_smooth, SAM2_Process
from data_loader.dataset_mv2mv_withID import VideoDataset_Robotics_MV2MV_withID
from architecture.transformer_wan import WanTransformer3DModel
from pipelines.pipeline_wan_v2v_withID import WanVideoToVideoPipeline


sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..", "preprocess")))      # For Roboengine built-in fixed path 



# Data Transforms
train_transforms = transforms.Compose(
                                        [
                                            transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0),
                                        ]
                                    )



def hdf5_to_dict(h5_obj):
    """
        Recursively convert an h5py.Group or h5py.File to a nested Python dict.
        Datasets become numpy arrays, groups become dicts.
    """
    result = {}
    for key, item in h5_obj.items():
        if isinstance(item, h5py.Dataset):
            result[key] = item[()]          # read entire dataset as numpy array
        elif isinstance(item, h5py.Group):
            result[key] = hdf5_to_dict(item)  # recurse into group
    return result



def save_dict_to_hdf5(h5file, path, dic):
    """
        Recursively saves a nested dict to an h5py group.
        h5file : open h5py.File
        path   : current group path ("" for root)
        dic    : dictionary to save
    """
    for key, value in dic.items():
        key_path = f"{path}/{key}" if path else key
        if isinstance(value, dict):
            save_dict_to_hdf5(h5file, key_path, value)  # subgroup
        else:
            # Wrap scalars in [] so h5py can store them
            h5file.create_dataset(key_path, data=value)




def mask_to_bbox_xywh(mask, target_width, target_height):
    """
        mask: numpy array of shape (H, W), values 0/1 or 0/255
        return: (x, y, w, h)
    """

    # ---- Step 1: resize ----
    resized = cv2.resize(mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    resized_bin = (resized > 0).astype(np.uint8)

    # ---- Step 2: compute bbox ----
    ys, xs = np.where(resized_bin)

    if len(xs) == 0:
        return resized_bin, None

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    bbox = [int(x_min), int(y_min), int(x_max), int(y_max)]

    # Return as numpy
    return np.array(bbox, dtype=np.float32)




def SAM2_Process_BBOX(sam2_predictor, video_path, target_mask, anchor_frame_idx, original_height, original_width,
                        target_height, target_width, row_idx, view_name, 
                        point_selection_ratio = 0.1, n_cluster_range=[4, 10], input_is_process_resolution = True):
    # NOTE: target_mask range is [0, 1]


    # SAM2 Process
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):

        # Init the state
        state = sam2_predictor.init_state(video_path)      
        sam2_predictor.reset_state(state)


        # Prepare 
        input_box = mask_to_bbox_xywh(target_mask, target_width, target_height)
        print("BBox Detected is", input_box)

        # Add label prompt in SAM2
        sam2_predictor.add_new_points_or_box(
                                                state, 
                                                frame_idx = anchor_frame_idx,
                                                obj_id = 1,         # Only consider single isntance now
                                                box = input_box,            # set BBox
                                            )
        

        # Reverse Read
        segmentation_masks = []
        if anchor_frame_idx != 0:     
            reversed_segmentation_masks = []
            for frame_idx, object_ids, masks in sam2_predictor.propagate_in_video(state, reverse = True):
                for idx, out_obj_id in enumerate(object_ids):

                    # Convert to boolean mask and 3 channels
                    segmentation_mask_raw = ((masks[idx] > 0.0).cpu().numpy()).astype(np.uint8)[0][:,:,None]        # (1, 256, 256) -> (256, 256) -> (256, 256, 1)
                    segmentation_mask_raw = cv2.resize(segmentation_mask_raw, (target_width, target_height))        # (256, 256, 1) -> (H, W)
                    # segmentation_mask_raw = segmentation_mask_raw[None, :, :, None]                               # (H, W) -> (1, H, W, 1)

                    # Process to clean outliers
                    segmentation_mask_raw = np.uint8(binary_image_processing(segmentation_mask_raw) / 255)          # Back to [0, 1] range

                    # Append
                    reversed_segmentation_masks.append(segmentation_mask_raw)   

            # Append First Part, where [:,:,-1] to reverse to regular order
            segmentation_masks = reversed_segmentation_masks[::-1][:-1] # Skip the central one:


        # Forward Read
        for frame_idx, object_ids, masks in sam2_predictor.propagate_in_video(state):
            for idx, out_obj_id in enumerate(object_ids):

                # Convert to boolean mask and 3 channels
                segmentation_mask_raw = ((masks[idx] > 0.0).cpu().numpy()).astype(np.uint8)[0][:,:,None]        # (1, 256, 256) -> (256, 256) -> (256, 256, 1)
                segmentation_mask_raw = cv2.resize(segmentation_mask_raw, (target_width, target_height))        # (256, 256, 1) -> (H, W)
                # segmentation_mask_raw = segmentation_mask_raw[None, :, :, None]                               # (H, W) -> (1, H, W, 1)

                # Process to clean outliers
                segmentation_mask_raw = np.uint8(binary_image_processing(segmentation_mask_raw) / 255)          # Back to [0, 1] range

                # Append
                segmentation_masks.append(segmentation_mask_raw)
        

    # Concatenate   
    segmentation_masks = np.array(segmentation_masks)             


    # Return the mask (binary)
    return segmentation_masks
    



def fetch_robot_iteract_obj_segmentation(gripper_width, camera_video, unique_name, case_idx):


    ################################## Read the Action Data for Gripper Open/Close (Different for each Dataset) #####################################

    gripper_state = []
    for frame_idx in range(len(gripper_width)):
        gripper_status = 1 - float(gripper_width[frame_idx])
        gripper_state.append(gripper_status)      # 1 means closed; closer to 0 means open
    gripper_state = np.array(gripper_state)

    # Fetch Open Close index
    closed = gripper_state >= gripper_threshold         # Bool array
    diff = np.diff(closed.astype(int))

    # Convert to a range
    start_indices = np.where(diff == 1)[0] + 1   # False→True
    end_indices   = np.where(diff == -1)[0] + 1  # True→False

    # Make the end position Closure
    if closed[-1] and (len(end_indices) < len(start_indices)):
        end_indices = np.append(end_indices, len(closed))
    gripper_ranges = list(zip(start_indices, end_indices))
    print("gripper_ranges has", gripper_ranges)

    ##############################################################################################################################################



    # Iterate all views
    segmentation_results = {}
    for view_name in [wrist_view_name, main_view_name]:      # First wrist view, then main view

        # Write a tmp folder (For SAM2)
        video_np = np.array(camera_video[view_name])
        num_frames, original_height, original_width, _ = video_np.shape


        # Store the video for SAM2 purpose
        tmp_video_path = os.path.join(tmp_store_folder, "video"+str(view_name)+".mp4")
        if os.path.exists(tmp_video_path):
            os.remove(tmp_video_path)
        imageio.mimsave(tmp_video_path, video_np, fps=10) 


        # Convert the video numpy to tensor 
        video_tensor = torch.tensor(video_np).to(device)


        # Init the full masks placeholder 
        full_masks = np.zeros((len(video_np), process_height, process_width))


        
        ############################################ Segment the Robot Arm with the SAM2 ###################################################

        # Select X number of frames from all video frames
        anchor_frame_indices = np.linspace(0, len(video_np) - 1, anchor_frame_num, dtype=int) 

        # Run the model and store the area
        area_size_pair = []
        for anchor_frame_idx in anchor_frame_indices:

            # Mask the Robot Out
            mask_robot = engine_robo_seg.gen_image(image_np = video_np[anchor_frame_idx]).astype(np.uint8)

            # Outlier Filter
            mask_robot = np.uint8(np.round(binary_image_processing(mask_robot) / 255))          # Input: [0,1] range; Output will be back to [0, 1] range

            # Calculate the area size
            area_size = np.sum(mask_robot == 1)

            # Append
            area_size_pair.append((mask_robot, area_size, anchor_frame_idx))

        # Sort the size of the video
        area_size_pair.sort(key=lambda x: x[1])
        mask_robot, area_size, robot_anchor_frame_idx = area_size_pair[-1]  # Choose the largest area size one 
        # cv2.imwrite("instance"+str(case_idx)+"_"+str(view_name)+"_anchor"+str(anchor_frame_idx)+".png", mask_robot * 255)     # Comment Out Later


        # Video Segment the Robot Arm by SAM2
        robot_segmentation_masks = SAM2_Process_BBOX(sam2_predictor, tmp_video_path, mask_robot, robot_anchor_frame_idx, 
                                                        original_height, original_width, process_height, process_width, 0, view_name, 
                                                        point_selection_ratio = point_selection_ratio, n_cluster_range = n_cluster_range,
                                                        input_is_process_resolution = False)        # input is process_resolution 


        # Sanity Check
        if robot_segmentation_masks is None:
            print("Jump! Cannot find a robot mask!")        # Must have Robot mask (But, can have no object mask)
            continue


        # Merge mask to one 
        full_masks = np.logical_or(full_masks, robot_segmentation_masks)
        # imageio.mimsave(view_name+".mp4", full_masks*255, fps = 10)       # Visualize (Comment Out Later) 

        #######################################################################################################################################



        # Directly use all if no Wrist view
        if view_name != wrist_view_name:
            # Not Wrist view
            target_gripper_ranges = [[0, len(video_np)-1]]    
        else:
            target_gripper_ranges = gripper_ranges

        

        # Iterate all gripper ranges, to adjust long horizon cases; The following is to Segment the INTERACTIVE OBJECTS
        for gripper_idx, (start_frame_idx, end_frame_idx) in enumerate(target_gripper_ranges):
            print("Gripper range is", start_frame_idx, end_frame_idx)
            

            #######################################  Segment the Iteracted Object Out from the video by VLM  ############################################

            # Choose the ideal range
            adjusted_start_frame_idx = max(0, start_frame_idx - gripper_close_offset)        # With a little bit offset at the beginning
            cropped_video_tensor = video_tensor[adjusted_start_frame_idx : end_frame_idx]
            if len(cropped_video_tensor) == 0:
                print("No cropped video can be found in this gripper range")
                continue
            # cv2.imwrite("instance"+str(row_idx)+"_"+str(view_name)+"_frame"+str(start_frame_idx)+".png", cv2.cvtColor(video_np[start_frame_idx], cv2.COLOR_BGR2RGB))     # Comment Out Later


            # Inference
            print("obj_instruction_list is", obj_instruction_list)  


            # Write a log
            with open(os.path.join(visual_store_folder_path, "case" + str(case_idx) + '_instruction_prompt.txt'), 'w') as file:       # Store Text Prompt
                file.write(obj_instruction_list[0])

            ###############################################################################################################################################



            #####################################  Segment the Interactive object from the specific frame by Open Vocab  #######################################
            
            # Not Wrist view
            if view_name != wrist_view_name:
                # Not Wrist view
                target_frame_idx = 0      
            else:
                target_frame_idx = start_frame_idx


            # Segment Objects out from the frame that the gripper is closed by the RoboEngine Model
            mask_objs = engine_obj_seg.gen_image(image_np = video_np[target_frame_idx], obj_instruction = obj_instruction_list)       # multiple masks will be returned, corresponding to the length of obj_instruction_list
            
            #####################################################################################################################################################


            # Iterate per object mask
            for mask_idx, mask_obj in enumerate(mask_objs):

                # Fetch
                mask_obj = np.uint8(binary_image_processing(mask_obj) / 255)        # Optimize the mask outlier situation

                # Visualize (Comment Out later)
                # obj_img = cv2.cvtColor(video_np[target_frame_idx] * mask_obj[:, :, np.newaxis], cv2.COLOR_BGR2RGB)
                # cv2.imwrite("instance"+str(case_idx)+"_"+str(view_name)+"_frame"+str(target_frame_idx)+"_mask"+str(mask_idx)+".png", obj_img)         
                


                #####################################  Video Segmentation by SAM2 following the object point given at the target frame #######################################
                
                # SAM2 inference for each object
                single_obj_segmentation_masks = SAM2_Process(sam2_predictor, tmp_video_path, mask_obj, target_frame_idx,        
                                                                original_height, original_width, process_height, process_width, 0, view_name, 
                                                                point_selection_ratio = point_selection_ratio, n_cluster_range = n_cluster_range,
                                                                input_is_process_resolution = False)        

                # Sanity Check
                if single_obj_segmentation_masks is None:
                    continue

                # Merge mask to one 
                full_masks = np.logical_or(full_masks, single_obj_segmentation_masks)

                ###############################################################################################################################################################


            # Clean cache
            gc.collect()


        # Convert the full mask 
        full_masks = np.uint8(full_masks * 255)
        if use_temporal_smooth:
            full_masks = temporal_smooth(full_masks)       # input should be in range [0, 255]


        # Visualize (Commet Out Later)
        # imageio.mimsave("case" + str(case_idx) + "_" + view_name + "_mask.mp4", full_masks, fps = 24)  


        # Write
        segmentation_results[view_name] = full_masks   
        


    # Return the mask
    return segmentation_results




def select_ID(segmentation_results):


    # Collect all ID_paths
    all_ID_paths = []
    for sub_folder_name in os.listdir(ID_folder_path):
        sub_folder_path = os.path.join(ID_folder_path, sub_folder_name)

        # Iterate all sub folder name
        for file_name in os.listdir(sub_folder_path):
            ID_path = os.path.join(sub_folder_path, file_name)
            all_ID_paths.append(ID_path)


    # Select based on the area size available
    full_left_pixel_amount= []
    for view_name in segmentation_results:
        video_mask = np.uint8(segmentation_results[view_name] / 255)
        left_pixel_amount = ( np.prod(video_mask.shape) - np.sum(video_mask) ) / video_mask.shape[0]
        full_left_pixel_amount.append(left_pixel_amount)
    average_left_pixel_amount = sum(full_left_pixel_amount)     
    max_allowed_pixel_ID = average_left_pixel_amount * 0.33     # Only 1/3 of the left space to be filled with visual ID 


    # Randomly choose some ID as long as we have enough space for it.  
    valid_ID_paths = []
    total_size_consumed = 0
    while all_ID_paths and len(valid_ID_paths) < num_class_ID_selected and total_size_consumed <= max_allowed_pixel_ID:
        
        # Randomly Select One and the pop
        choose_idx = random.randrange(len(all_ID_paths))        # randomly pick one index
        ID_path = all_ID_paths.pop(choose_idx)                  # remove & return that element

        # Check if it is valid by the area size
        ID_img = cv2.imread(ID_path)
        ID_height, ID_width, _ = ID_img.shape
        ID_resolution = (ID_height * process_height / ID_base_height) * (ID_width * process_width / ID_base_width)      
        if ID_resolution >= 0.4 * max_allowed_pixel_ID:      # Cannot let single ID to occupy all space
            # print("This ID is too big!")
            continue    
        if total_size_consumed + ID_resolution > max_allowed_pixel_ID:
            continue

        # Append valid cases
        valid_ID_paths.append(ID_path)
        total_size_consumed += ID_resolution


    # Pack ID imgs like the dataloder; Use  ID_resize_range = [1.2*base_scale, 2.0*base_scale] to adjust (but deprecated now)
    ID_imgs_np = VideoDataset_Robotics_MV2MV_withID.pack_ID_images(valid_ID_paths, idx = 0,                
                                                                    canvas_size = (max_gen_num_views * video_diffusion_height, video_diffusion_width))

    # Only use one frame to save compute and decrease the number of visual identities needed
    ID_imgs_np = [ID_imgs_np[0]]
    # cv2.imwrite("ID.png", cv2.cvtColor(ID_imgs_np[0], cv2.COLOR_BGR2RGB))       # Visualize Comment Out Later

    
    # Return
    return ID_imgs_np




def vlm_caption(camera_video, ID_imgs_np):


    # Vertically Stich the MV video
    videos = []
    for view_name in camera_video:

        # Fetch
        video_np = camera_video[view_name]


        # Append
        videos.append(video_np)


    # First, Add video path
    contents = [{
                    "type": "video",
                    "video": np.array(videos[0])[::6],      # Hard Code, Sample per 6 frames
                }]  # First fill in with Video

    # Iterate all ID path
    for ID_img_np in ID_imgs_np:
        contents.append({
                            "type": "image",
                            "image": ID_img_np,
                        })

    # Add text in the end
    contents.append({
                        "type": "text", 
                        "text": caption_instruction_prompt,
                    })



    # Prepare the massages
    messages = [
                    {
                        "role": "user",
                        "content": contents,
                    }
                ]

    # Preparation for inference
    inputs = qwen3_processor.apply_chat_template(
                                                    messages,
                                                    tokenize=True,
                                                    add_generation_prompt=True,
                                                    return_dict=True,
                                                    return_tensors="pt"
                                                )
    inputs = inputs.to(qwen3_model.device)


    # Inference: Generation of the output
    generated_ids = qwen3_model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
                                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                            ]
    caption_prompt = qwen3_processor.batch_decode(
                                                    generated_ids_trimmed, 
                                                    skip_special_tokens=True, 
                                                    clean_up_tokenization_spaces=False
                                                )[0]


    # Return the capgion back
    return caption_prompt




def generate_video(camera_video, segmentation_results, caption_prompt, num_frames_raw, ID_imgs_np, case_idx):

    
    # Find the matched number of frames to the ceiling of 4N+1 scale
    splits = [video_gen_process_num_frames for _ in range(num_frames_raw // video_gen_process_num_frames)]
    remain_num_frames = num_frames_raw - sum(splits)         
    # remain_num_frames = 4 * (math.ceil((remain_num_frames - 1) / 4)) + 1        # To be the ceil of number of frames
    splits.append(remain_num_frames)
    print("Gen Frame Sequence is", splits)


    # Itearte all splits
    video_reuslts = collections.defaultdict(list)
    for gen_idx, gen_num_frames_raw in enumerate(splits):

        
        # Prepare
        gen_num_frames = 4 * (math.ceil((gen_num_frames_raw - 1) / 4)) + 1     # Fetch the ceil of 4N+1
        start_frame_idx = 0 if gen_idx == 0 else sum(splits[:gen_idx])
        extra_frames_num = gen_num_frames - gen_num_frames_raw                 
        end_frame_idx = start_frame_idx + gen_num_frames_raw + extra_frames_num
        print("We are processing range", start_frame_idx, "to", end_frame_idx, "with extra frame num of", extra_frames_num)


        # Read and Convert camera_video and segmentation_results dictionary
        video_robot_segment_merged_np = np.zeros((gen_num_frames, max_gen_num_views * video_diffusion_height, video_diffusion_width, 3)).astype(np.uint8)      # shape is (F, H, W, C)
        valid_view_names = []
        for view_name in view_process_order:

            # Sanity Check
            if view_name not in segmentation_results:
                print("Cannot find view", view_name)
                continue        # Must guarantee that view_name exists in segmentation_results
            

            # Fetch and prepare GT numpy
            single_view_gt_np_raw = np.array(camera_video[view_name])[start_frame_idx:end_frame_idx]
            # Resize to the Generation Setting
            single_view_gt_np = np.empty((gen_num_frames, video_diffusion_height, video_diffusion_width, 3), dtype = single_view_gt_np_raw.dtype)
            # First Base Process
            for frame_idx in range(gen_num_frames_raw):
                single_view_gt_np[frame_idx] = cv2.resize(single_view_gt_np_raw[frame_idx], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)
            # Then, Add extra frames padding by the number of frames
            for padding_idx in range(extra_frames_num):     # Padding with the last valid frame
                single_view_gt_np[ -1 * (1+padding_idx) ] = cv2.resize(single_view_gt_np_raw[-1], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)



            # Fetch and prepare the Robot mask to bool
            single_view_robot_obj_segment_raw = segmentation_results[view_name][start_frame_idx:end_frame_idx]
            single_view_robot_obj_segment_mask = (np.round(single_view_robot_obj_segment_raw / 255.0)).astype(np.uint8)    # Range needs to be 0-1 for the mask
            # Resize to the Generation Setting
            single_view_robot_obj_segment_mask_np = np.empty((gen_num_frames, video_diffusion_height, video_diffusion_width), dtype = single_view_robot_obj_segment_mask.dtype)
            # First Base Process
            for frame_idx in range(gen_num_frames_raw):
                single_view_robot_obj_segment_mask_np[frame_idx] = cv2.resize(single_view_robot_obj_segment_mask[frame_idx], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)
            # Add extra frames padding by the number of frames
            for padding_idx in range(extra_frames_num):     # Padding with the last valid frame
                single_view_robot_obj_segment_mask_np[ -1 * (1+padding_idx) ] = cv2.resize(single_view_robot_obj_segment_mask[-1], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)
            


            # Fill in with (mask * gt), the rest pixel will become white color (Means that there is info needs to generate, aligned with the training)
            valid_idx = len(valid_view_names)
            video_robot_segment_merged_np[ : , valid_idx * video_diffusion_height : (valid_idx+1) * video_diffusion_height , \
                                            0 : video_diffusion_width] = single_view_robot_obj_segment_mask_np[..., None] * single_view_gt_np     
            video_robot_segment_merged_np[ : , valid_idx * video_diffusion_height : (valid_idx+1) * video_diffusion_height , \
                                            0 : video_diffusion_width][single_view_robot_obj_segment_mask_np == 0] = 255       # White color to fill the masked area                            
            



            # The number of views should not be more than the max setting
            valid_view_names.append(view_name)
            if len(valid_view_names) >= max_gen_num_views:
                break
        


        # Convert Video Condition to Tensor
        video_condition_tensor = torch.tensor(video_robot_segment_merged_np)   # Convert to tensor
        video_condition_tensor = video_condition_tensor.float() 
        video_condition_tensor = torch.stack([train_transforms(frame) for frame in video_condition_tensor], dim=0)
        video_condition_tensor = video_condition_tensor.permute(0, 3, 1, 2).contiguous()  # [F, C, H, W]
        video_condition_tensor = video_condition_tensor.unsqueeze(0)    # [B, F, C, H, W]



        # Load the first frame
        first_frame_seg_image = Image.fromarray(video_robot_segment_merged_np[0], 'RGB') 
        

        # Data transforms and shape organize
        ID_tensor = torch.tensor(ID_imgs_np)
        ID_tensor = ID_tensor.float() 
        ID_tensor = torch.stack([train_transforms(frame) for frame in ID_tensor], dim=0)
        ID_tensor = ID_tensor.permute(0, 3, 1, 2).contiguous()  # To be: [F, C, H, W]
        ID_tensor = ID_tensor.unsqueeze(0)      # To be: [B, F, C, H, W]



        ######################################################### Inference Execution ########################################################################

        # Call the Inference Pipeline
        generated_video = pipe(
                                    cond_video = video_condition_tensor, 
                                    cond_ID = ID_tensor,
                                    first_frame_seg_image = first_frame_seg_image, 
                                    prompt = caption_prompt,
                                    height = max_gen_num_views * video_diffusion_height, width = video_diffusion_width, num_frames = video_condition_tensor.shape[1],  # The generated number of frames is corresponding to the number of segmentation provided
                                    guidance_scale = 5.0      
                                ).frames[0]     # use_dynamic_cfg = True, 


        # Write as Frames for Generated Video (Padded version)
        for gen_frame_idx in range(gen_num_frames_raw):     

            # Convert
            frame_np = generated_video[gen_frame_idx]
            frame_np = np.uint8(frame_np * 255)

            # Split based on the height
            for view_idx, view_name in enumerate(valid_view_names):

                # Fetch the corresponding chunk in height
                single_view_gen_frame = frame_np[view_idx * video_diffusion_height : (view_idx+1) * video_diffusion_height]

                # Resize to the process height and width; 
                # single_view_gen_frame = cv2.resize(single_view_gen_frame, (process_width, process_height), interpolation=cv2.INTER_CUBIC)

                # Append
                video_reuslts[view_name].append(single_view_gen_frame)

        ########################################################################################################################################################


        # Visualize the results (Commnet Out Later)
        imageio.mimsave( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_clip"+str(gen_idx)+"_video_condition.mp4"), video_robot_segment_merged_np, fps=10) 
        first_frame_seg_image.save( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_clip"+str(gen_idx)+"_first_frame.png") )
        with open(os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_clip"+str(gen_idx)+'_caption_prompt.txt'), 'w') as file:       # Store Text Prompt
            file.write(caption_prompt)
        for view_name in video_reuslts:     # Store Generated and GT video
            imageio.mimsave( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_clip"+str(gen_idx)+"_generated_"+str(view_name)+".mp4"), video_reuslts[view_name][start_frame_idx:end_frame_idx], fps=10)
            imageio.mimsave( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_clip"+str(gen_idx)+"_gt_"+str(view_name)+".mp4"), camera_video[view_name][start_frame_idx:end_frame_idx], fps=10)
        for id_idx in range(len(ID_imgs_np)):       # Iterate ID
            cv2.imwrite(os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_clip"+str(gen_idx)+"_ID"+str(id_idx)+".png"), cv2.cvtColor(ID_imgs_np[id_idx], cv2.COLOR_BGR2RGB))
        print("Finished clip", gen_idx, "for case", case_idx)



    # Return generated numpy results
    return video_reuslts, splits





def augmentation_pipeline(content, case_idx, unique_name):
    '''
        Full Augmentation Pipeline: Video Segmentation -> Visual Identity -> Caption -> Video Generation
    '''

    # Init
    store_content = copy.deepcopy(content)


    # Iterate and write all views
    camera_video = {}
    for view_name in view_process_order:
        # Read the frame
        camera_video[view_name] = content[view_name]       # RGB form
        num_frames = content[view_name].shape[0]


    # Read the actions (gripper conditions)
    gripper_width = content['current_gripper_width']
    print("Number of frames has", len(gripper_width))
        



    ##################### After curating all the information needed, we can do the data preparation: Segment Interact objects + Caption => Video Gen of ours model ######################
    

    # Step1: Segment the interacted objects out (Returned a dictionary: key is the view name, value is the video numpy)
    segmentation_results = fetch_robot_iteract_obj_segmentation(gripper_width, camera_video, unique_name, case_idx)
    if len(segmentation_results) != 2:      # Must have masks in all views 
        return None



    # Step2: Prepare the ID
    ID_imgs_np = select_ID(segmentation_results)    



    # Step3: Caption for Video Generation (might needs to consider ID info)
    caption_prompt = vlm_caption(camera_video, ID_imgs_np)      
    print("Caption Prompt is", caption_prompt)



    # Step4: Video Gen for full sequence and the write it back
    print("\nStart Generation!")
    generated_video_results, split_info = generate_video(camera_video, segmentation_results, caption_prompt, num_frames, ID_imgs_np, case_idx)      
    

    ####################################################################################################################################################################################



    # Store all the results
    for view_name in view_process_order:
        # Read the frame
        store_content[view_name] = np.array(generated_video_results[view_name])       # RGB form as numpy
    store_content['augment_split_info'] = split_info 
    # len(pickle.dumps(store_content))/1024/1024      # File size in MB


    # Return
    return store_content




def main():
    '''
        Iterate all the cases
    '''

    # Calculate the start position
    start_store_idx = single_gpu_unit_num * process_idx
    end_store_idx = single_gpu_unit_num * (process_idx + 1)

    # Iterate all episode
    store_idx = 0
    for date_time in sorted(os.listdir(dataset_path)):

        # Fetch
        sub_folder_dir = os.path.join(dataset_path, date_time)


        # Iterate the log file path
        for instance_name in sorted(os.listdir(sub_folder_dir)):
            
            # Fetch
            traj_path = os.path.join(sub_folder_dir, instance_name, "traj.hdf5")
            unique_name = date_time + "_" + instance_name


            if store_idx < start_store_idx:
                store_idx += 1
                continue
            if store_idx >= end_store_idx:
                break
            print("We are processing store idx", store_idx)


            # Read the h5py
            with h5py.File(traj_path, "r") as file:  

                
                # Call augmentation for matched cases
                start_time  = time.time()

                try:

                    content = hdf5_to_dict(file)
                    save_content = augmentation_pipeline(content, case_idx = store_idx, unique_name = unique_name)
                    if save_content is None:     # If there is any failure in executing the augmentaiton, this function return None
                        print("We cannot find an ideal augmentation methods for ", unique_name)
                        continue
                
                except Exception as error:
                    print("We face error", error, "and skip this case!")    
                    continue

                total_time = time.time() - start_time
                print("Total time spent for this augmentation is", total_time / 60, "min")


                # Save and Close
                store_path = os.path.join(store_parent_path, f"traj_{store_idx:05d}.hdf5")
                if os.path.exists(store_path):
                    print("Path", store_path, "already exists! We will remove it!")
                    os.remove(store_path)
                with h5py.File(store_path, "w") as f:
                    save_dict_to_hdf5(f, "", save_content)      # Save the replaced new content
                

                # Organize
                store_idx += 1
                print("File size to store has", os.path.getsize(store_path)/1024/1024, "MB")
                print("Finish Writing one augmentation results!\n")
                




if __name__ == "__main__":


    # Argument
    parser = argparse.ArgumentParser()
    parser.add_argument('--Process_idx', type=int, default=0)
    args = parser.parse_args()
    process_idx = args.Process_idx
    torch.set_grad_enabled(False)



    ###################################################### ALL the Setting ############################################################

    # Data Setting
    dataset_path = "RoboVIP_data/franka_real_robot_data"                    # Input (Provided sturucture of Pick Cube)
    store_parent_path = "results_augmented_Franka_data_for_real_robot"      # Output for the store folder (mandatory)
    visual_store_folder_path = "visual_results_for_real_robot"              # Output for visualization (optional)
    single_gpu_unit_num = 200            # How many to process per GPU, the exact chunk processed is depending on process_idx


    # Hard Code Section 
    obj_instruction_list = ["cube"]             # For Diffusion Policy task, the object of interaction is fixed across dataset, provide this to save some VLM infernece cost
    wrist_view_name = "camera_1_image"          # Based on the dataset naming structure
    main_view_name = "camera_3_image"       
    


    # General Setting (including Resulotion, Device, Gripper, etc.)
    process_height = 480                # Higher resolution is helpful for the RoboSAM model, empirically speaking
    process_width = 640                 # This is also the SAM2 resolution
    device = 'cuda'
    gripper_close_offset = 3            # Number of frames to start earlier
    gripper_threshold = 0.97            # Setting based on our cases
    

    # Interact Obj Segmentation Setting
    roboengine_path = "michaelyuanqwq/roboengine-sam"          # roboengine-sam    (download from HF)
    evfsam_path = "YxZhang/evf-sam2-multitask"
    anchor_frame_num = 1            # For Robot Arm Segmentation


    # Video Segment Setting
    sam2_checkpoint_path = "weights/sam2.1_hiera_large.pt"          # Download this based on instruction in README 
    use_temporal_smooth = True
    point_selection_ratio = 0.05        # for SAM2 point sampling from the RoboEngine detected Mask
    n_cluster_range = [4, 10] 


    # Visual Identity Reference Setting       Choose from a pool and then process
    ID_folder_path = "RoboVIP_data/grouped_ID_Droid"             # Download this based on instruction in README.  
    num_class_ID_selected = 4       # 3-4 is decent amount
    ID_base_height = 720            # Original Resolution where the data is cropped from (720x1280 is Droid dataset size)
    ID_base_width = 1280        


    # Caption Prompt Setting (by Qwen3-VL)
    qwen3_model_path = "Qwen/Qwen3-VL-8B-Instruct"          # Qwen3-VL-32B-Instruct is the version we use in our paper   (download from HF)    (8B version is also ok to save GPU memory)
    caption_instruction_prompt = (
                                    "You will be given with a video and one or more images. The video is a robot arm doing some tasks. " 
                                    "Provided image(s) is several identity reference (ID) images that we want to put in the empty environment. "
                                    "Please write a scene setup prompt within **30** words to put these ID images surround the robot arm. "
                                    "Then, describe the task the the robot arm is doing. All response should be natural language form without using colon or double asterisks or change ling symbol. "
                                )        

        
    # Video Generation Setting
    base_model_id = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"          # Use the 720P version of Wan2.1-I2V (Wan-AI/Wan2.1-I2V-14B-720P-Diffusers)   
    RoboVIP_weight_path = "HikariDawn/RoboVIP_Droid"                # HF of RoboVIP (Droid version)
    num_inference_steps = 50                # Default setting was 50
    video_diffusion_height = 320            # We just use the training resolution
    video_diffusion_width = 416   
    video_gen_process_num_frames = 33              
    max_gen_num_views = 2                   # Max view num
    view_process_order = [wrist_view_name, main_view_name]

    ###########################################################################################################################################




    ####################################################### Init all the Auxiliary Model ################################################################
    print("Start loading the Pre-Processing Models!")


    # Init the SAM2 model.  (Order is important, SAM2 should be loaded before RoboSAM, due to global path conflict) 
    print("We are loading SAM2 for video object segmentation...")    
    sam2_predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", sam2_checkpoint_path)


    # Init RoboSAM for Obj ones
    print("We are loading RoboSAM model for robotics-based open-vocab segmentation...")
    engine_obj_seg = RoboEngineObjectSegmentation(
                                                    sam_versoin = evfsam_path, 
                                                    sam_tokenizer_version = evfsam_path,
                                                    device = device,
                                                )
    engine_robo_seg = RoboEngineRobotSegmentation(
                                                    sam_versoin = roboengine_path,
                                                    sam_tokenizer_version = evfsam_path,
                                                    device = device,
                                                )

    # Init the Qwen3 for complicated VLM setting
    print("We are loading VLM model for Caption based on the video inputs, which is directly used for video generation text prompt condition...")
    qwen3_processor = AutoProcessor.from_pretrained(qwen3_model_path)
    # bnb_config = BitsAndBytesConfig(
    #                                     load_in_4bit = True,
    #                                     bnb_4bit_compute_dtype = torch.float16,  # Use float16 for computations
    #                                     bnb_4bit_use_double_quant = True,
    #                                     bnb_4bit_quant_type = 'nf4',  # NormalFloat4 quantization
    #                                 )
    qwen3_model = Qwen3VLForConditionalGeneration.from_pretrained(
                                                                    qwen3_model_path, dtype=torch.bfloat16,
                                                                    # quantization_config = bnb_config,     # For int4 version, comment if no needs
                                                                ).to(device)
    

    print("Finish loading auxiliary the models!")

    ####################################################################################################################################################
    


    ###################################################### Load the Video Diffusion Model ###########################################################

    print("We are loading the RoboVIP Video Diffusion Model part...")

    # Init Transformer
    transformer = WanTransformer3DModel.from_pretrained(base_model_id, subfolder="transformer", torch_dtype=torch.float16)

    # Load the saved weights for trainable parameters only on Transformer
    transformer_trainable_params_path = hf_hub_download(
                                                            repo_id = RoboVIP_weight_path,
                                                            filename = "transformer_trainable_params.pth"
                                                        )
    state_dict = torch.load(transformer_trainable_params_path)
    trainable_param_names = list(state_dict.keys())
    for name, param in transformer.named_parameters():
        if name in trainable_param_names:  # Target query/key/value projections
            print("Copy ", name)
            transformer.state_dict()[name].data.copy_(state_dict[name])     # Swap the weight to the trained weight


    # Init Pipeline
    pipe = WanVideoToVideoPipeline.from_pretrained(
                                                        base_model_id,
                                                        transformer = transformer, 
                                                        torch_dtype = torch.bfloat16,
                                                   )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    

    # Load LoRA weights
    lora_scaling = 1.0     # lora_alpha / rank
    pipe.load_lora_weights(RoboVIP_weight_path, adapter_name="Wan-lora")
    pipe.set_adapters(["Wan-lora"], [lora_scaling])
    
    # Increase the efficiency
    pipe.enable_model_cpu_offload()


    print("Finish loading the Video Diffusion Model!")
    ######################################################################################################################################






    #################################################### Read and Prepare the dataset ##########################################################

    # Prepare folder
    os.makedirs(store_parent_path, exist_ok=True)

    # Visual folder
    if visual_store_folder_path is not None:
        os.makedirs(visual_store_folder_path, exist_ok=True)

    # tmp folder path for SAM2
    tmp_store_folder = os.path.join("tmp_augment_franka_for_real_robot", "instance" + str(process_idx))
    if os.path.exists(tmp_store_folder):
        shutil.rmtree(tmp_store_folder)
    os.makedirs(tmp_store_folder)

    ##############################################################################################################################################  




    # Call main
    main()


    print("Finished!")