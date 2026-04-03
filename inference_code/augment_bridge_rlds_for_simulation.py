'''
    This is doing Bridge RLDS structure-based Augmentation. 
    Using Visual Identity As Condition (Main Feature).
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
    tf.config.experimental.set_memory_growth(gpu, True)     # Must set this; else, the TensorFlow consume all GPU mem at once.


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



def get_episode_slice(episodes, n, k):
    """
        n: Total number to spli
        k: Which portion to read
    """
    total = episodes.cardinality().numpy()
    chunk = (total + n - 1) // n
    start = k * chunk
    end = min((k + 1) * chunk, total)
    return episodes.skip(start).take(end - start)



def fetch_robot_iteract_obj_segmentation(actions, camera_video, case_idx):

    # NOTE: Gripper Close Range Fetch is not needed for short and simple episode like Bridge.


    # Iterate all views
    segmentation_results = {}
    for view_name in camera_video:      # view_name is just something like: image0, image1, which cannot show which is the wrist or camera.

        # Write a tmp folder (For SAM2)
        video_np = np.array(camera_video[view_name])
        num_frames, original_height, original_width, _ = video_np.shape
        tmp_video_path = os.path.join(tmp_store_folder, "video"+str(view_name)+".mp4")
        if os.path.exists(tmp_video_path):
            os.remove(tmp_video_path)
        imageio.mimsave(tmp_video_path, video_np, fps=10) 


        # Convert the video numpy to tensor 
        video_tensor = torch.tensor(video_np).to(device)
        

        # Init the full masks placeholder (for Robot + objects)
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
            mask_robot = np.uint8(np.round(binary_image_processing(mask_robot) / 255))          # Input is [0,1] range; Output needs to back to [0, 1] range

            # Calculate the area size
            area_size = np.sum(mask_robot == 1)

            # Append
            area_size_pair.append((mask_robot, area_size, anchor_frame_idx))

        # Sort the size of the video
        area_size_pair.sort(key=lambda x: x[1])
        mask_robot, area_size, robot_anchor_frame_idx = area_size_pair[-1]      # Choose the largest area size one 
        # cv2.imwrite("instance"+str(row_idx)+"_"+str(view_name)+"_anchor"+str(anchor_frame_idx)+".png", mask_robot * 255)     # Comment Out Later


        # Video Segment the Robot Arm by SAM2
        robot_segmentation_masks = SAM2_Process(sam2_predictor, tmp_video_path, mask_robot, robot_anchor_frame_idx, 
                                                    original_height, original_width, process_height, process_width, 0, view_name, 
                                                    point_selection_ratio = point_selection_ratio, n_cluster_range = n_cluster_range,
                                                    input_is_process_resolution = False)        # input_is_process_resolution 

        # Sanity Check
        if robot_segmentation_masks is None:
            print("Jump! Cannot find a robot mask!")        # Robot mask is compulsory (but object mask is optional)
            continue


        # Merge mask to one 
        full_masks = np.logical_or(full_masks, robot_segmentation_masks)

        #######################################################################################################################################



        # Directly use all for Bridge (because it is simpler, so we do not use gripper close range feature here)
        target_gripper_ranges = [[0, len(video_tensor)-1]]      
    

        
        # Iterate all gripper ranges, to adjust long horizon cases
        obj_instruction_unique = []
        for start_frame_idx, end_frame_idx in target_gripper_ranges:
            

            ####################################  Segment the Iteracted Object Out from the video by VLM  #######################################

            # Choose the ideal range
            adjusted_start_frame_idx = max(0, start_frame_idx - gripper_close_offset)        # With a little bit offset at the beginning
            cropped_video_tensor = video_tensor[adjusted_start_frame_idx : end_frame_idx]
            if len(cropped_video_tensor) == 0:
                print("No cropped video can be found in this gripper range")
                continue
            # cv2.imwrite("instance"+str(row_idx)+"_"+str(view_name)+"_frame"+str(start_frame_idx)+".png", cv2.cvtColor(video_np[start_frame_idx], cv2.COLOR_BGR2RGB))     # Comment Out Later


            # Inference
            obj_instruction_list = VLM_inference(cropped_video_tensor, segment_instruction_prompt, cosmos_model, cosmos_processor, device, 
                                                    sample_ratio = sample_ratio, process_height = process_height, process_width = process_width)      
            obj_instruction_unique.extend(obj_instruction_list)
            print("obj_instruction_list is", obj_instruction_list)  


            # Write a log
            with open(os.path.join(visual_store_folder_path, "case" + str(case_idx) + '_instruction_prompt.txt'), 'w') as file:       # Store Text Prompt
                file.write(obj_instruction_list[0])

            ###############################################################################################################################################



            ################################# 3. Segment the Interactive object from the specific frame by Open Vocab #####################################
            
            # Not Wrist view
            target_frame_idx = 0      


            # Segment Objects out from the frame that the gripper is closed by the RoboEngine Model
            mask_objs = engine_obj_seg.gen_image(image_np = video_np[target_frame_idx], obj_instruction = obj_instruction_list)       # multiple masks will be returned, corresponding to the length of obj_instruction_list
            
            ###############################################################################################################################################


            # Iterate per object mask
            for mask_idx, mask_obj in enumerate(mask_objs):

                # Fetch
                mask_obj = np.uint8(binary_image_processing(mask_obj) / 255)        # Optimize the mask outlier situation


                ################################# 4. Video Segmentation by SAM2 following the object point given at the target frame #####################################
                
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

                ##########################################################################################################################################################

            
            # Clean cache
            gc.collect()


        # Convert the full mask 
        full_masks = np.uint8(full_masks * 255)


        # Write
        segmentation_results[view_name] = full_masks    


    # return the segmentation results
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
        video_mask = np.uint8(segmentation_results[view_name]/255)
        left_pixel_amount = ( np.prod(video_mask.shape) - np.sum(video_mask) ) / video_mask.shape[0]
        full_left_pixel_amount.append(left_pixel_amount)
    average_left_pixel_amount = sum(full_left_pixel_amount)     # Consider all views
    max_allowed_pixel_ID = average_left_pixel_amount * 0.33     # ~1/3 left space to put visual identites 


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
        ID_resolution = ID_height * ID_width            # Directly Compute the BBox instead of mask pixel number: a little bit bigger is safer for the space
        if ID_resolution >= 0.4 * max_allowed_pixel_ID:      # Cannot let single ID that is too big to occupy all space 
            # print("This ID is too big!")
            continue    
        if total_size_consumed + ID_resolution > max_allowed_pixel_ID:
            continue

        # Append valid cases
        valid_ID_paths.append(ID_path)
        total_size_consumed += ID_resolution


    # Pack ID imgs like the dataloder
    ID_imgs_np = VideoDataset_Robotics_MV2MV_withID.pack_ID_images(valid_ID_paths, idx = 0, canvas_size = (max_gen_num_views * video_diffusion_height, video_diffusion_width))


    # Only use one Visual Identtiy Page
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
                    "video": np.array(videos[0])[::6],      # sampled by 6 Frames (Hard Code)
                }]  # First fill in with Video


    # Iterate all ID path (Needs to consider ID iamges) 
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




def generate_video(camera_video, segmentation_results, num_frames_raw, caption_prompt, ID_imgs_np, case_idx):

    
    # Find the matched number of frames to the ceiling of 4N+1 scale
    num_frames = 4 * (math.ceil((num_frames_raw - 1) / 4)) + 1
    extra_frames_num = num_frames - num_frames_raw          # If not reaching ceil of 4N+1, we pad with the last frame (will be dropped later)  
    print("Extra gen frames for padding purpose has", extra_frames_num, "number of frames!")


    # Read and Convert camera_video and segmentation_results dictionary
     # Padding to (2*video_diffusion_height, video_diffusion_width) size
    video_robot_segment_merged_np = np.zeros((num_frames, max_gen_num_views * video_diffusion_height, video_diffusion_width, 3)).astype(np.uint8)      # shape is (F, H, W, C)
    valid_view_names = []
    for view_name in sorted(camera_video):

        # Sanity Check: some segmentation_result is empty
        if view_name not in segmentation_results:
            continue        # Must guarantee that view_name exists in segmentation_results
        

        # Fetch and prepare GT numpy
        single_view_gt_np_raw = np.array(camera_video[view_name])
        # Resize to the Generation Setting
        single_view_gt_np = np.empty((num_frames, video_diffusion_height, video_diffusion_width, 3), dtype = single_view_gt_np_raw.dtype)
        for frame_idx in range(num_frames_raw):
            single_view_gt_np[frame_idx] = cv2.resize(single_view_gt_np_raw[frame_idx], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)
        # Add extra frames padding by the number of frames
        for padding_idx in range(extra_frames_num):     # Padding with the last valid frame
            single_view_gt_np[ -1 * (1+padding_idx) ] = cv2.resize(single_view_gt_np_raw[-1], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)



        # Fetch and prepare the Robot mask to bool
        single_view_robot_obj_segment_raw = segmentation_results[view_name]  
        single_view_robot_obj_segment_mask = (np.round(single_view_robot_obj_segment_raw / 255.0)).astype(np.uint8)    # Range needs to be 0-1 for the mask
        # Resize to the Generation Setting
        single_view_robot_obj_segment_mask_np = np.empty((num_frames, video_diffusion_height, video_diffusion_width), dtype = single_view_robot_obj_segment_mask.dtype)
        for frame_idx in range(num_frames_raw):
            single_view_robot_obj_segment_mask_np[frame_idx] = cv2.resize(single_view_robot_obj_segment_mask[frame_idx], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)
        # Add extra frames padding by the number of frames
        for padding_idx in range(extra_frames_num):     # Padding with the last valid frame
            single_view_robot_obj_segment_mask_np[ -1 * (1+padding_idx) ] = cv2.resize(single_view_robot_obj_segment_mask[-1], (video_diffusion_width, video_diffusion_height), interpolation=cv2.INTER_CUBIC)
        


        # Fill in with (mask * gt), the rest pixel will become white color (Means that there is info needs to generate, aligned with the training)
        valid_idx = len(valid_view_names)
        video_robot_segment_merged_np[ : , valid_idx * video_diffusion_height : (valid_idx+1) * video_diffusion_height , \
                                        0 : video_diffusion_width] = single_view_robot_obj_segment_mask_np[..., None] * single_view_gt_np     
        video_robot_segment_merged_np[ : , valid_idx * video_diffusion_height : (valid_idx+1) * video_diffusion_height , \
                                        0 : video_diffusion_width][single_view_robot_obj_segment_mask_np == 0] = 255        # White color as masked region                            
        # align with training align，width dimension has no concatenation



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
                                height = max_gen_num_views * video_diffusion_height, width = video_diffusion_width, 
                                num_frames = video_condition_tensor.shape[1],  # The generated number of frames is corresponding to the number of segmentation provided
                                guidance_scale = 5.0      
                            ).frames[0]     # use_dynamic_cfg = True, 


    # Write as Frames for Generated Video (Padded version)
    video_reuslts = collections.defaultdict(list)
    for frame_idx, frame_np in enumerate(generated_video):

        # Save the gen frame
        # save_path = os.path.join(store_folder_path, "gen_frame"+str(frame_idx)+".png")
        # cv2.imwrite(save_path, cv2.cvtColor(np.uint8(frame_np * 255), cv2.COLOR_BGR2RGB))

        # Convert
        frame_np = np.uint8(frame_np * 255)

        # Split based on the height
        for view_idx, view_name in enumerate(valid_view_names):

            # Fetch the corresponding chunk in height
            single_view_gen_frame = frame_np[view_idx * video_diffusion_height : (view_idx+1) * video_diffusion_height]

            # Resize to the process height and width, which is the original resolution
            single_view_gen_frame = cv2.resize(single_view_gen_frame, (process_width, process_height), interpolation=cv2.INTER_CUBIC)

            # Append
            video_reuslts[view_name].append(single_view_gen_frame)
    

    # Write the results (Commnet Out Later)
    imageio.mimsave( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_video_condition.mp4"), video_robot_segment_merged_np, fps=10) 
    first_frame_seg_image.save( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_first_frame.png") )
    with open(os.path.join(visual_store_folder_path, "case"+str(case_idx)+'_caption_prompt.txt'), 'w') as file:       # Store Text Prompt
        file.write(caption_prompt)
    for view_name in video_reuslts:     # Store Generated and GT video
        imageio.mimsave( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_generated_"+str(view_name)+".mp4"), video_reuslts[view_name], fps=10)
        imageio.mimsave( os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_gt_"+str(view_name)+".mp4"), camera_video[view_name], fps=10)
    for id_idx in range(len(ID_imgs_np)):   # Iterate ID
        cv2.imwrite(os.path.join(visual_store_folder_path, "case"+str(case_idx)+"_ID"+str(id_idx)+".png"), cv2.cvtColor(ID_imgs_np[id_idx], cv2.COLOR_BGR2RGB))
    

    #########################################################################################################################################################


    # Return generated numpy results
    return video_reuslts




def augmentation_pipeline(steps, provided_text_prompt, case_idx):
    '''
        Full Augmentation Pipeline: Video Segmentation -> Visual Identity -> Caption -> Video Generation
    '''

    # Init
    consider_view_names = ["image_0", "image_1", "image_2", "image_3"]
    store_steps = copy.deepcopy(steps)


    # Iterate all temporal frame
    actions = []
    camera_video = collections.defaultdict(list)
    for step_idx, step in enumerate(steps):      # Like Iterate each frame

        # Init
        observation = step["observation"]

        # Write actions
        actions.append(step['action'])


        # Iterate and write all views
        for view_name in consider_view_names:

            # Read the frame
            img_np = observation[view_name]       # RGB form
            # cv2.imwrite("frame"+str(step_idx)+"_view"+obs_key+"_before.png", cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))

            # Sanity Check
            value = np.sum(img_np)
            if value == 0:
                # It means that this is a placeholder case
                continue

            # Write all
            camera_video[view_name].append(img_np)
    

    # Define the number of frames
    num_frames = step_idx + 1
    print("Number of frames has", num_frames)




    ################## After curate all the information needed, we can do the data preparation: Segment Interact objects + Caption => Video Gen of ours model ##################    
    

    # Step1: Segment the interacted objects out (Returned a dictionary: key is the view name, value is the video numpy)
    segmentation_results = fetch_robot_iteract_obj_segmentation(actions, camera_video, case_idx)



    # Step2: Prepare the ID
    ID_imgs_np = select_ID(segmentation_results)    



    # Step3: Caption for Video Generation (might needs to consider ID info)
    caption_prompt = vlm_caption(camera_video, ID_imgs_np)     
    print("Caption Prompt is", caption_prompt)



    # Step4: Video Gen for full sequence and the write it back
    print("\nStart Generation!")
    generated_video_results = generate_video(camera_video, segmentation_results, num_frames, caption_prompt, ID_imgs_np, case_idx)      # returned resolution should match input resolution and number of frames
    
    ####################################################################################################################################################################################



    # Store all the results
    for step_idx, step in enumerate(store_steps):       # step_idx = frame_idx

        # Init
        store_steps[step_idx]["augmented"] = {}
        observation = step["observation"]


        # Write csv
        for view_name in consider_view_names:

            # del to save storage
            del store_steps[step_idx]["observation"][view_name]


            # Check if the view is generated in the video results (at most 2 views available now)
            if view_name not in generated_video_results:
                continue

            
            # Fetch augmented image form
            aug_image = generated_video_results[view_name][step_idx]        # RGB 


            # Compress the aug image to save a lot of the storage
            success, encoded_jpg = cv2.imencode(".jpg", aug_image, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            if not success:
                print("JPEG encode failed!!!")
                jpg_bytes = aug_image      
            else:
                jpg_bytes = encoded_jpg.tobytes()


            # Save encoded bytes of the augmented images. (New Info in this RLDS structure)
            store_steps[step_idx]["augmented"][view_name] = jpg_bytes

        
    # len(pickle.dumps(store_steps))/1024/1024      # File size in MB
    return store_steps

    



def main():
    '''
        Iterate all the dataset
    '''


    # Iterate all episode
    matched_case = 0
    for idx, one_episode_tf in enumerate(episodes):
        

        # Read and Transform
        steps_tf = one_episode_tf['steps']                # tf.data.Dataset
        steps = list(tfds.as_numpy(steps_tf))             # convert inner to numpy
        text_prompt = steps[0]['language_instruction'].decode("utf-8")
        text_prompt = text_prompt.lower()


        # Find keyword (all to lower case)
        can_find_keyword = False
        for keyword in keywords:
            if text_prompt.find(keyword.lower()) != -1:  
                can_find_keyword = True
                # break earlier
                break
        

        # Do the augmentation for this case
        if can_find_keyword:

            # Log
            matched_case += 1
            print("Find keyword for", text_prompt, "and match cases is increased to", matched_case, "out of", (idx+1))
            store_idx = store_base_offset + idx



            # Call augmentation for matched cases
            start_time  = time.time()

            try:

                steps = augmentation_pipeline(steps, text_prompt, case_idx = store_idx)

            except Exception as error:
                print("We face error and skip this case!")      
                continue

            total_time = time.time() - start_time
            print("Total time spent for this augmentation is", total_time / 60, "min")



            # Copy a new one
            new_episode_meta = {k : v for k, v in one_episode_tf.items() if k != "steps"}
            new_episode = {**new_episode_meta, "steps" : steps}


            # Save and close
            store_path_name = os.path.join(store_parent_path, f"episode_{store_idx:06d}.pkl")
            if os.path.exists(store_path_name):
                os.remove(store_path_name)
            with open(store_path_name, "wb") as f:
                pickle.dump(new_episode, f, protocol=pickle.HIGHEST_PROTOCOL)
            print("File size to store has", os.path.getsize(store_path_name)/1024/1024, "MB")
            print("Finish Writing one augmentation results!\n")
            
    print("Total number of match cases has", matched_case)      # ~12185





if __name__ == "__main__":


    # Argument
    parser = argparse.ArgumentParser()
    parser.add_argument('--Process_idx', type=int, default=0)
    parser.add_argument('--GPU_offset', type=int, default=0)
    args = parser.parse_args()
    GPU_offset = args.GPU_offset 
    process_idx = args.Process_idx


    # Set GPU device
    torch.set_grad_enabled(False)



    ################################################ ALL the Setting ############################################################

    # Data Setting
    dataset_path = "bridge_rlds/bridge_orig/1.0.0"                                  # Input for Bridge RLDS
    store_parent_path = "results_augmented_Bridge_RLDS_data_for_simulation"         # Output for the store folder (mandatory)
    visual_store_folder_path = "visual_results_for_simulation"                      # Output for visualization (optional)
    keywords = ["Spoon", "Cloth", "Carrot", "Cube", "Eggplant", "Basket"]           # Sample some subset of the Bridge full dataset
    num_parallel = 1        # Number of GPU parallel process (8 means 8 GPU to parallel process with args of --Process_idx to control)


    # General Setting (including Resulotion, Device, Gripper, etc.)
    process_height = 256                # Higher resolution is helpful for the RoboSAM model, empirically speaking
    process_width = 256                 # Also, this is the SAM2 store resolution
    device = 'cuda'
    gripper_close_offset = 3            # Number of frames to start earlier (Not used for Bridge)
    gripper_threshold = 0.6             # Gripper Setting    (Not used for Bridge)
    

    # Interact Obj Segmentation Setting
    roboengine_path = "michaelyuanqwq/roboengine-sam"           # roboengine-sam     (download from HF)
    evfsam_path = "YxZhang/evf-sam2-multitask"                  # Same as above 
    anchor_frame_num = 3            # For Robot Arm Segmentation 


    # Video Segment Setting
    sam2_checkpoint_path = "weights/sam2.1_hiera_large.pt"          # Download this based on instruction in README
    point_selection_ratio = 0.1                                     # for SAM2 point sampling from the RoboEngine detected Mask
    n_cluster_range = [4, 10] 
    

    # VLM Setting for Interact Obj Detection       
    cosmos_model_path = "nvidia/Cosmos-Reason1-7B"              # Cosmos-Reason1-7B     (download from HF)
    segment_instruction_prompt = "Provide the object names that is grasped and moved by the gripper of the robot arm in the video. It should not have more than 1 objects. Should not has table. Multiple response should be split by comma. Each object name should be less than 2 words."
    sample_ratio = 0.15        # Relative to the max_num_frames,  will be used with max_num_frames * sample_ratio


    # Visual Identity Reference Setting       Choose from a pool and then process
    ID_folder_path = "RoboVIP_data/grouped_ID_Bridge_filter"           # sample Visual Identity Prompt proivided by us
    num_class_ID_selected = 3       # Maximum number of ID to choose for each video


    # Caption Prompt Setting (by Qwen3-VL)
    qwen3_model_path = "Qwen/Qwen3-VL-32B-Instruct"       # Qwen3-VL-32B-Instruct is the version we use in our paper  (download from HF)    (8B version is also ok to save GPU memory)
    caption_instruction_prompt = (
                                    "You will be given with a video and one or more images. The video is a robot arm doing some tasks. " 
                                    "Provided image(s) is several identity reference (ID) images that we want to put in the empty environment. "
                                    "Please write a scene setup prompt within 40 words to put these ID images surround the robot arm. "
                                    "Then, describe the task the the robot arm is doing. All response should be natural language form without using colon and double asterisks. "
                                )        

        
    # Video Generation Setting
    base_model_id = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"          # Use the 720P version of Wan2.1-I2V (Wan-AI/Wan2.1-I2V-14B-720P-Diffusers)   
    RoboVIP_weight_path = "HikariDawn/RoboVIP_Bridge"               # HF of RoboVIP (Bridge version)
    num_inference_steps = 50            # Default setting was 50
    video_diffusion_height = 256        # Training resolution for Bridge V2 is already 256x256, so just use this one is enough
    video_diffusion_width = 256   
    max_gen_num_views = 2               # Max 2 views


    ###########################################################################################################################################




    ####################################################### Init all the Auxiliary Model ################################################################
    print("Start loading the Pre-Processing Models!")


    # Init the VLM model: Cosmos-Reason-7B
    print("We are loading VLM used for detecting interacted objects for RoboSAM...")
    cosmos_processor = AutoProcessor.from_pretrained(cosmos_model_path)
    # bnb_config = BitsAndBytesConfig(
    #                                     load_in_4bit = True,
    #                                     bnb_4bit_compute_dtype = torch.float16,  # Use float16 for computations
    #                                     bnb_4bit_use_double_quant = True,
    #                                     bnb_4bit_quant_type = 'nf4',  # NormalFloat4 quantization
    #                                 )
    cosmos_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                                                                        cosmos_model_path, torch_dtype=torch.bfloat16, 
                                                                        # quantization_config = bnb_config,     # For int4 version, comment if no needs
                                                                    ).to(device)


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
    bnb_config = BitsAndBytesConfig(
                                        load_in_4bit = True,
                                        bnb_4bit_compute_dtype = torch.float16,  # Use float16 for computations
                                        bnb_4bit_use_double_quant = True,
                                        bnb_4bit_quant_type = 'nf4',  # NormalFloat4 quantization
                                    )
    qwen3_model = Qwen3VLForConditionalGeneration.from_pretrained(
                                                                    qwen3_model_path, dtype=torch.bfloat16,
                                                                    quantization_config = bnb_config,     # For int4 version, comment if no needs
                                                                ).to(device)
    
    print("Finish loading all auxiliary models!")
    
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
    pipe.load_lora_weights(RoboVIP_weight_path, adapter_name = "Wan-lora")
    pipe.set_adapters(["Wan-lora"], [lora_scaling])
    
    # Increase the efficiency
    pipe.enable_model_cpu_offload()


    print("Finish loading the Video Diffusion Model!")
    ######################################################################################################################################




    #################################################### Read and Prepare the dataset ##########################################################

    # Prepare folder
    os.makedirs(store_parent_path, exist_ok=True)


    # Visual folder     (Optional)
    if visual_store_folder_path is not None:
        os.makedirs(visual_store_folder_path, exist_ok=True)


    # tmp folder path for SAM2
    tmp_store_folder = "tmp_augment_bridge_for_simulation/instance" + str(process_idx)
    if os.path.exists(tmp_store_folder):
        shutil.rmtree(tmp_store_folder)
    os.makedirs(tmp_store_folder)

    

    # Read the dataset
    builder = tfds.builder_from_directory(dataset_path)
    full_episodes = builder.as_dataset(split="train", shuffle_files=False)       # Must use shuffle_files = False to make the setting complete
    print("\nOriginal Full edisotes is",len(full_episodes))


    # Split the episode based on the length needed
    episodes = get_episode_slice(full_episodes, num_parallel, process_idx)
    print("This partition needs to deal with", len(episodes), "\n")
    store_base_offset = process_idx * len(episodes)
    print("The store offset is starting from", store_base_offset)

    ##############################################################################################################################################  




    # Call main
    main()