'''
    Segment Robot Arm and its Interacted object for the Droid version (has some hard-code adjustment). 
'''


import os, sys, shutil
import csv
import gc
import cv2
import time
import argparse
import copy
import signal
import ffmpeg
import random
import json
import pickle
import imageio
import ast
import re
import h5py
import numpy as np
from skimage import measure
import math
from sklearn.cluster import KMeans
from sam2.build_sam import build_sam2_video_predictor
import warnings
warnings.filterwarnings('ignore', category=UserWarning)


import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
csv.field_size_limit(1310720)       # Default setting is 131072, 10x expand should be enough


# Import files from the local folder
root_path = os.path.abspath('.')
sys.path.append(root_path)
from preprocess.robo_engine.infer_engine import RoboEngineRobotSegmentation
from preprocess.robo_engine.infer_engine import RoboEngineObjectSegmentation





def VLM_inference(video_tensor, instruction_prompt, view_name, vlm_model, processor, device):


    # Define the frame index
    fetch_num_frames = max(1, int(len(video_tensor) * sample_ratio))       # Based on the length of each video
    fetch_indices = np.linspace(0, len(video_tensor) - 1, fetch_num_frames, dtype=int)    


    # Crop the video length based on the needs in training to speed up process
    crop_video_inputs = [video_tensor[fetch_indices].permute(0, 3, 1, 2)]       



    # Messages containing a local video path and a text query
    messages = [
                    {
                        "role": "user",
                        "content": [
                                        {
                                            "type": "video",
                                            # "video": video_path,
                                            "max_pixels": process_height * process_width,
                                        },
                                        {
                                            "type": "text", 
                                            "text": instruction_prompt,
                                        },
                                    ],
                    }
                ]
    
    # Process Text
    processed_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


    # Final Pre-Process
    inputs = processor(
                            text = [processed_text],
                            images = None,              # NOTE: This is not needed when there is video inputs
                            videos = crop_video_inputs,
                            # fps = real_fps,
                            padding = True,
                            return_tensors = "pt"
                        )
    second_per_grid_ts = inputs.pop('second_per_grid_ts')
    second_per_grid_ts = [float(s) for s in second_per_grid_ts]
    inputs.update({
                    'second_per_grid_ts': second_per_grid_ts
                })
    inputs = inputs.to(device)


    # QWen Generate
    max_trial_times = 3
    cur_trial_time = 0
    while cur_trial_time < max_trial_times:    

        generated_ids = vlm_model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
                                    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                                ]
        output = processor.batch_decode(
                                            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                                        )[0]
        print("VLM output is:", output, "for the view", )
        if len(output) <= 20:
            break
        else:
            print("This prompt output is too long, will be processed again!")
        cur_trial_time += 1
            


    # Process the QWen prompt to the format
    obj_instruction_list = output.split(',')
    
    

    return obj_instruction_list



def binary_image_processing(img):
    # Assume img is numpy in range [0, 1]; THe return is [0, 255] range 
    

    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)    
    denoised = cv2.medianBlur(binary, 3)
    labels = measure.label(denoised, connectivity=2)
    properties = measure.regionprops(labels)
    
    min_area = 50 
    clean_img = np.zeros_like(binary)
    for prop in properties:
        if prop.area >= min_area:
            clean_img[labels == prop.label] = 255
    

    kernel = np.ones((3,3), np.uint8)
    clean_img = cv2.morphologyEx(clean_img, cv2.MORPH_CLOSE, kernel)       

    return clean_img        # return range is [0, 255]



def temporal_smooth(video, window=3):

    # video input range is [0, 255] 

    T, H, W = video.shape
    smoothed = np.zeros_like(video)
    padded = np.pad(video, ((window//2,),(0,),(0,)), mode="edge")
    
    for t in range(T):
        local_avg = padded[t : t+window].mean(axis=0)
        smoothed[t] = (local_avg > 127).astype(np.uint8)        

    # Convert
    smoothed_video = np.uint8(smoothed * 255)       # smoothed is originally a boolean

    return smoothed_video



def SAM2_Process(sam2_predictor, video_path, target_mask, anchor_frame_idx, original_height, original_width,
                    target_height, target_width, row_idx, view_name):
    # NOTE: target_mask range is [0, 1]

    # SAM2 Process
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):

        # Init the state
        state = sam2_predictor.init_state(video_path)      
        sam2_predictor.reset_state(state)


        # Prepare 
        mask_height, mask_width = target_mask.shape
    
        
        # Re-Sample points from the accurate SAM mask
        all_instance_points = []
        true_values = np.where(target_mask)    # Range [0, 1]
        for idx in range(len(true_values[0])):
            if random.random() < point_selection_ratio:
                vertical, horizontal = true_values[0][idx], true_values[1][idx]
                all_instance_points.append([vertical, horizontal])      

        if len(all_instance_points) == 0:
            # This means that there is no mask detected / all points are filterred
            print("No point can be found; probably because no object mask is found!")
            return None


        # Do K-means where the cluster number is choosen in the linear range
        n_clusters = min(len(all_instance_points), int(n_cluster_range[0] + (len(true_values[0]) / (mask_height * mask_width)) * (n_cluster_range[1] - n_cluster_range[0])))
        kmean_points = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto").fit(all_instance_points)
        cluster_centers_raw = np.int64(kmean_points.cluster_centers_)


        # All points shoudl be inside the binary segmentation mask
        obj_points = []
        for cluster_center in cluster_centers_raw:
            (cord_y, cord_x) = cluster_center
            if cord_y >= 0 and cord_y < mask_height and cord_x >= 0 and cord_x < mask_width and target_mask[cord_y][cord_x] == True:
                obj_points.append(( int(cord_x * original_width / target_width), int(cord_y * original_height / target_height)))       # Resize to 256x256 scale


        # Add label prompt in SAM2
        labels = np.array([1] * len(obj_points), np.int32)  # All are the same label
        sam2_predictor.add_new_points_or_box(
                                                state, 
                                                frame_idx = anchor_frame_idx,
                                                obj_id = 1,     # Only consider single isntance now
                                                points = obj_points,  # Use points in the first frame
                                                labels = labels,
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
            segmentation_masks = reversed_segmentation_masks[::-1][:-1] # Skip the central one


        # Forward Read
        for frame_idx, object_ids, masks in sam2_predictor.propagate_in_video(state):
            for idx, out_obj_id in enumerate(object_ids):

                # Convert to boolean mask and 3 channels
                segmentation_mask_raw = ((masks[idx] > 0.0).cpu().numpy()).astype(np.uint8)[0][:,:,None]        # (1, 256, 256) -> (256, 256) -> (256, 256, 1)
                segmentation_mask_raw = cv2.resize(segmentation_mask_raw, (target_width, target_height))        # (256, 256, 1) -> (H, W)
                # segmentation_mask_raw = segmentation_mask_raw[None, :, :, None]                               # (H, W) -> (1, H, W, 1)

                # Process to clean outliers
                segmentation_mask_raw = np.uint8(binary_image_processing(segmentation_mask_raw) / 255)         

                # Append
                segmentation_masks.append(segmentation_mask_raw)
        

    # Concatenate   
    segmentation_masks = np.array(segmentation_masks)             
    print("Total segmentation length is ", len(segmentation_masks))

    # Return the mask (binary)
    return segmentation_masks
    



def single_process(input_csv_folder_path, store_csv_folder_path, process_idx):


    # Setting
    store_freq = 10
    device = 'cuda'


    # Read the csv file
    csv_idx = process_idx
    csv_file_path = os.path.join(input_csv_folder_path, "sub" + str(csv_idx) + ".csv")
    print("CSV file we read is ", csv_file_path)


    # Prepare the store file path
    store_file_path = os.path.join(store_csv_folder_path, "sub" + str(csv_idx) + ".csv")
    if os.path.exists(store_file_path):
        # Remove existing csv
        print("We will remove ", store_file_path)
        os.system("rm -rf " + store_file_path)



    # Init the VLM model: Cosmos-Reason / Qwen2.5-VL (same codebase)
    processor = AutoProcessor.from_pretrained(vlm_model_path)
    # bnb_config = BitsAndBytesConfig(
    #                                     load_in_4bit = True,
    #                                     bnb_4bit_compute_dtype = torch.float16,  # Use float16 for computations
    #                                     bnb_4bit_use_double_quant = True,
    #                                     bnb_4bit_quant_type = 'nf4',  # NormalFloat4 quantization
    #                                 )
    vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                                                                        vlm_model_path, torch_dtype="auto", 
                                                                        # quantization_config = bnb_config,     # For int4 version, comment if no needs
                                                                    ).to(device)


    # Init the SAM2 model 
    sam2_predictor = build_sam2_video_predictor(sam2_config_path, sam2_checkpoint_path)


    # Init RoboSAM for Obj ones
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

    
    # Read all row in the csv file
    start_time = time.time()
    info_lists = []       # The order will be follow automatically
    with open(csv_file_path) as file_obj:
        reader_obj = csv.reader(file_obj) 
        
        # Iterate over each row in the csv  
        for row_idx, row in enumerate(reader_obj): 

            # For the first row case (With all title content)
            if row_idx == 0:    # The first line is the title of content
                elements = dict()
                for element_idx, key in enumerate(row):
                    elements[key] = element_idx

                
                new_addition_content = [store_prompt_name]
                print("The first row is ", row + new_addition_content, "\n")

                # Store the first row to csv
                with open(store_file_path, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerows([row + new_addition_content])

                continue


            # Log update (The update will be quite random for this file, because we may skip earlier on)
            if row_idx % store_freq == 0:
                
                print("We have processed ", float(row_idx/1000), "K video")
                print("The number of valid videos we found in this iter is ", len(info_lists))
                full_time_spent = int(time.time() - start_time)
                print("Time spent is %d min %d s" %(full_time_spent//60, full_time_spent%60))

                # Store the csv
                with open(store_file_path, 'a', newline='', encoding="utf-8") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerows(info_lists)

                # Restart the info_lists
                info_lists = []    


            try:
            
                # Read important information
                instance_path = row[elements["instance_path"]]
                original_height = int(row[elements["height"]])
                original_width = int(row[elements["width"]])
                real_fps = float(row[elements["fps"]])
                camera_video_path_dict = json.loads(row[elements["camera_video_path_dict"]])

                

                ################################ 1. Read the Action Data for Gripper Open/Close (Different for each Dataset) ####################################

                # Process diffently between dataset
                if dataset_type == "Libero":

                    # Read metadata file and then fetch gripper state in action information (different between each dataset)
                    metadata_file_path = os.path.join(instance_path, "metadata.pkl")
                    assert(os.path.exists(metadata_file_path))
                    with open(metadata_file_path, "rb") as f:          # 'rb' = read binary
                        metadata = pickle.load(f)
                        gripper_state = metadata['actions'][:, 6]


                elif dataset_type == "BridgeV1":
                    
                    # Read metadata file and then fetch gripper state in action information (different between each dataset)
                    metadata_file_path = os.path.join(instance_path, "meta_info.pkl")
                    assert(os.path.exists(metadata_file_path))
                    with open(metadata_file_path, "rb") as f:        
                        metadata = pickle.load(f)

                    # Fetch Open Close index
                    gripper_state = []
                    for frame_idx in range(len(metadata)):
                        gripper_status = 1 - bool(metadata[frame_idx]['action']['open_gripper'])
                        gripper_state.append(gripper_status)      # 1 means closed; 0 means open

                    print("gripper state is ", gripper_state)
                    gripper_state = np.array(gripper_state)


                elif dataset_type == "BridgeV2":
                    
                    # Read metadata file and then fetch gripper state in action information (different between each dataset)
                    metadata_file_path = os.path.join(instance_path, "meta_info.pkl")
                    assert(os.path.exists(metadata_file_path))
                    with open(metadata_file_path, "rb") as f:        
                        metadata = pickle.load(f)

                    # Fetch Open Close index
                    gripper_state = []
                    for frame_idx in range(len(metadata)):
                        gripper_status = 1 - bool(metadata[frame_idx]['action'][6])
                        gripper_state.append(gripper_status)      # 1 means closed; 0 means open

                    print("gripper state is ", gripper_state)
                    gripper_state = np.array(gripper_state)


                elif dataset_type == "Droid":

                    # Read metadata file and then fetch gripper state in action information (different between each dataset)
                    metadata_file_path = os.path.join(instance_path, "trajectory.h5")
                    assert(os.path.exists(metadata_file_path))
                    with h5py.File(metadata_file_path, "r") as f:
                        # List all groups at the root level
                        gripper_state = np.array(f['observation']['robot_state']['gripper_position'])       # 1 means closed; 0 means open
                    print("gripper state is ", gripper_state)

                else:
                    raise NotImplementedError


                # Fetch Open Close index
                closed = gripper_state >= gripper_threshold         # Bool array
                diff = np.diff(closed.astype(int))

                # Choose the Range
                start_indices = np.where(diff == 1)[0] + 1   # False→True
                end_indices   = np.where(diff == -1)[0] + 1  # True→False

                # Find an end point
                if closed[-1] and (len(end_indices) < len(start_indices)):
                    end_indices = np.append(end_indices, len(closed))
                gripper_ranges = list(zip(start_indices, end_indices))


                # Adjust target_gripper_ranges; Not all the time we have gripper detected 
                if len(gripper_ranges) != 0:
                    target_gripper_ranges = gripper_ranges
                else:
                    target_gripper_ranges = [ [0, len(video_tensor)-1] ]      
                print("gripper_ranges has", target_gripper_ranges)


                ##############################################################################################################################################



                # Enforce the read order: if there is wrist view, give the wrist view first order
                view_names = list(camera_video_path_dict.keys())
                if "view_wrist1" in view_names:        # Hard Code
                    view_names.insert(0, view_names.pop(view_names.index("view_wrist1")))


                # Prepare
                segmentation_folder_paths = {}
                all_view_ideal = True
                recorded_wrist_view_obj_instruction_list = None


                # Iterate all views
                for view_name in view_names:
                    
                    # Fetch
                    single_video_path = camera_video_path_dict[view_name]
                    video_name = single_video_path.split('/')[-1].split('.')[0]
                    print("video path we are processing is", single_video_path)


                    # Read the Video by FFmpeg, not decod
                    resolution = str(process_width) + "x" + str(process_height)
                    video_stream, err = ffmpeg.input(
                                                        single_video_path
                                                    ).output(
                                                        "pipe:", format = "rawvideo", pix_fmt = "rgb24", s = resolution, vsync = 'passthrough',
                                                    ).run(
                                                        capture_stdout = True, capture_stderr = True
                                                    )      # The resize is already included
                    video_np = np.frombuffer(video_stream, np.uint8).reshape(-1, process_height, process_width, 3)
                    video_tensor = torch.tensor(video_np).to(device)
                    print("Gripper shape and video shape is", closed.shape[0], video_np.shape[0])
                    

                    # Prepare the sub store folder
                    parent_folder_path = os.path.dirname(single_video_path)
                    assert(os.path.exists(parent_folder_path))
                    segmentation_folder_path = os.path.join(parent_folder_path, write_name + "_" + video_name)
                    if os.path.exists(segmentation_folder_path):
                        shutil.rmtree(segmentation_folder_path)
                    os.makedirs(segmentation_folder_path)


                    # Init the full masks placeholder 
                    full_masks = np.zeros((len(video_np), process_height, process_width))


                    
                    ######################################  Segment the Robot Arm with the SAM2  #############################################

                    # Select X number of frames from all video frames
                    anchor_frame_indices = np.linspace(0, len(video_np) - 1, anchor_frame_num, dtype=int) 

                    # Run the model and store the area
                    area_size_pair = []
                    for anchor_frame_idx in anchor_frame_indices:

                        # Mask the Robot Out
                        mask_robot = engine_robo_seg.gen_image(image_np = video_np[anchor_frame_idx]).astype(np.uint8)

                        # Outlier Filter
                        # mask_robot = np.uint8(np.round(binary_image_processing(mask_robot) / 255))        

                        # Calculate the area size
                        area_size = np.sum(mask_robot == 1)

                        # Append
                        area_size_pair.append((mask_robot, area_size, anchor_frame_idx))

                    # Sort the size of the video
                    area_size_pair.sort(key=lambda x: x[1])
                    mask_robot, area_size, robot_anchor_frame_idx = area_size_pair[-1]      # Choose the largest area size one 
                    
                    # Sanity Check
                    if np.sum(mask_robot) == 0:
                        all_view_ideal = False  # No object detected at all, no need to run the 
                        break

                    # Video Segment the Robot Arm by SAM2
                    robot_segmentation_masks = SAM2_Process(sam2_predictor, single_video_path, mask_robot, robot_anchor_frame_idx, 
                                                    original_height, original_width, process_height, process_width, row_idx, view_name)

                    # Sanity Check
                    if robot_segmentation_masks is None:
                        print("Jump! Cannot find a robot mask!")        # Must have Robot Mask (can omit object mask)
                        all_view_ideal = False
                        break

                    # Merge mask to one 
                    full_masks = np.logical_or(full_masks, robot_segmentation_masks)

                    ##################################################################################################################################



                    # Iterate all gripper ranges, to adjust long horizon cases
                    obj_instruction_unique = []
                    gripper_tmp = {}
                    for gripper_idx, (start_frame_idx, end_frame_idx) in enumerate(target_gripper_ranges) :
                        print("Gripper range is ", start_frame_idx, end_frame_idx)
                        

                        ################################# 2. Segment the Iteracted Object Out from the video by VLM #####################################

                        # Choose the ideal range
                        adjusted_start_frame_idx = max(0, start_frame_idx - gripper_close_offset)        # With a little bit offset at the beginning
                        cropped_video_tensor = video_tensor[adjusted_start_frame_idx : end_frame_idx]       
                        if len(cropped_video_tensor) == 0:
                            print("No cropped video can be found in this gripper range")
                            continue


                        # Inference
                        if recorded_wrist_view_obj_instruction_list is None and view_name.find("view_wrist") != -1:      # If this is a wrist view

                            # Do VLM Inference
                            obj_instruction_list = VLM_inference(cropped_video_tensor, instruction_prompt, view_name, vlm_model, processor, device)     
                            gripper_tmp[gripper_idx] = obj_instruction_list

                        else:
                            # Copy the wrist view result 
                            obj_instruction_list = recorded_wrist_view_obj_instruction_list[gripper_idx]


                        # Sanity Check
                        if len(obj_instruction_list) == 0:
                            continue

                        # Append to the unique list
                        obj_instruction_unique.extend(obj_instruction_list)


                        ##################################################################################################################################



                        ################################# 3. Segment the Interactive object from the specific frame by Open Vocab #####################################

                        # Adjust for Droid cases; because when robot grasp, their might have few frames that are occluded from the camera view 
                        target_frame_idx = adjusted_start_frame_idx     

                        # Segment Objects out from the frame that the gripper is closed by the RoboEngine Model
                        mask_objs = engine_obj_seg.gen_image(image_np = video_np[target_frame_idx], obj_instruction = obj_instruction_list)       # multiple masks will be returned, corresponding to the length of obj_instruction_list
                        
                        #############################################################################################################################################


                        # Iterate per object mask
                        for mask_idx, mask_obj in enumerate(mask_objs):

                            # Fetch
                            # mask_obj = np.uint8(binary_image_processing(mask_obj) / 255)        # Optimize the mask outlier situation

                            # Sanity Check
                            if np.sum(mask_obj) == 0:
                                continue        # No object detected at all, no need to run the 
                            

                            ################################# 4. Video Segmentation by SAM2 following the object point given at the target frame #####################################
                            
                            # SAM2 inference for each object
                            single_obj_segmentation_masks = SAM2_Process(sam2_predictor, single_video_path, mask_obj, start_frame_idx, 
                                                                            original_height, original_width, process_height, process_width, row_idx, view_name)

                            # Sanity Check 
                            if single_obj_segmentation_masks is None:
                                continue

                            # Merge mask to one 
                            full_masks = np.logical_or(full_masks, single_obj_segmentation_masks)

                            #############################################################################################################################################



                    # Update recorded_wrist_view_obj_instruction_list
                    if recorded_wrist_view_obj_instruction_list is None:
                        recorded_wrist_view_obj_instruction_list = gripper_tmp


                    # Store the full mask 
                    full_masks = np.uint8(full_masks * 255)
                    if user_temporal_smooth:
                        full_masks = temporal_smooth(full_masks)       # input should be in range [0, 255]
                    store_path = os.path.join(segmentation_folder_path, "RobObj_segment.mp4")
                    imageio.mimsave(store_path, full_masks, fps = real_fps)        
                    # imageio.mimsave("instance"+str(row_idx)+"_"+view_name+".mp4", full_masks, fps = real_fps)        # Comment Out Later   (Used most frequently)

                        
                    # Append to the store folder when there is no more bug and expection and filtering
                    segmentation_folder_paths[view_name] = [segmentation_folder_path, list(set(obj_instruction_unique))]     


                # Write to the lists only when all view is ideal
                if all_view_ideal:      
                    info_lists.append(row + [ json.dumps(segmentation_folder_paths) ])
                    print("We have finished instance ", row_idx)
                else:
                    print("Not all view is ideal, so we skip", row_idx)
                

                # Clean cache            gc.collect()
                gc.collect()


            except Exception as error_type:
                print("The execption is ", error_type)
                print("Jump! We will move to next one!\n\n\n")



    # Final Log update
    with open(store_file_path, 'a', newline='', encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(info_lists)




if __name__ == "__main__":


    # Argument
    parser = argparse.ArgumentParser()
    parser.add_argument('--Process_idx', type=int, default=0)
    parser.add_argument('--GPU_offset', type=int, default=0)
    args = parser.parse_args()
    GPU_offset = args.GPU_offset 
    process_idx = args.Process_idx


    # Set GPU device
    torch.cuda.set_device(GPU_offset)  


    # Input Output Setting
    input_csv_folder_path = "csv_files/Droid_filter_basic"              # Input
    store_csv_folder_path = "csv_files/Droid_RoboObj_Segmentation"           # Output         RobObjSegment
    store_prompt_name = "Robot_Obj_Segmentation_Store_Path"
    process_height = 320                # Higher resolution is helpful for the RoboSAM model, empirically speaking
    process_width = 448               
    write_name = "SegmentRobObj"
    user_temporal_smooth = True         # Open for Droid


    # VLM Setting 
    vlm_model_path = "nvidia/Cosmos-Reason1-7B"         
    instruction_prompt = "Provide the object names that is grasped and moved by the gripper of the robot arm in the video. It should not have more than 1 objects. Should not has table. Multiple response should be split by comma. Each object name should be less than 2 words."
    sample_ratio = 0.2        # Relative to the max_num_frames,  will be used with max_num_frames * sample_ratio


    # Gripper Open/Close Detection Setting
    dataset_type = "Droid"              # Libero / BridgeV1 / BridgeV2 / Droid
    gripper_close_offset = 8            # Number of frames to start earlier
    gripper_threshold = 0.4             



    # Open Vocab Segmentation for Robot and the object
    roboengine_path = "michaelyuanqwq/roboengine-sam"
    evfsam_path = "YxZhang/evf-sam2-multitask"
    anchor_frame_num = 5            # For Robot Arm Segmentation; For Droid 5 frames, for others, 3 should be good


    # Video Segment Setting
    sam2_checkpoint_path = "weights/sam2.1_hiera_large.pt"
    sam2_config_path = "configs/sam2.1/sam2.1_hiera_l.yaml"             # No need to care
    point_selection_ratio = 0.1         # for SAM2 point sampling from the RoboEngine detected Mask
    n_cluster_range = [4, 18]           # For Droid [4, 20]; Others, [4, 10] should be good; cluster number 
    


    # Prepare the folder
    if not os.path.exists(store_csv_folder_path):
        os.makedirs(store_csv_folder_path, exist_ok=True)


    # Inferece Process
    single_process(input_csv_folder_path, store_csv_folder_path, process_idx)


    print("Finished!")