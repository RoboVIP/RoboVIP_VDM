import os, sys, shutil
from typing import List, Optional, Tuple, Union
from pathlib import Path
import csv
import random
import numpy as np
import ffmpeg
import copy
import math
import json
import collections
import cv2
import pdb
import PIL.Image as Image
csv.field_size_limit(13107200)       # Default setting is 131072, 100x expand should be enough

import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Import files from the local folder
root_path = os.path.abspath('.')
sys.path.append(root_path)



# Init paramter and global shared setting
# Data Transforms
train_transforms = transforms.Compose(
                                        [
                                            transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0),
                                        ]
                                    )



class VideoDataset_Robotics_MV2MV_withID(Dataset):

    def __init__(
        self,
        config,
        csv_folder_path,
        view_name_choices,
        is_val_testing = False,
        is_diy_test = False,
        parent_folder_path = None, 
    ) -> None:
        super().__init__()

        # Fetch fundamental setting
        self.unit_height = config["unit_height"]
        self.unit_width = config["unit_width"]
        self.max_num_frames = config["max_num_frames"]
        self.empty_text_prompt = config["empty_text_prompt"]          # Set to be 6
        self.caption_type = config["caption_type"]
        self.interpolation_frame_num = config["interpolation_frame_num"]
        self.num_unit_on_row = config["num_unit_on_row"]
        self.num_unit_on_column = config["num_unit_on_column"]
        self.ID_resize_range = config["ID_resize_range"]
        self.max_num_ID_page = config["max_num_ID_page"]
        self.is_diy_test = is_diy_test
        self.parent_folder_path = parent_folder_path            # Default to be None, if not empty, we will os path join it with the read relative path from the csv files
        self.config = config
        self.is_val_testing = is_val_testing
        self.view_name_choices = view_name_choices
        

        if self.is_val_testing:
            self.text_mask_ratio = 0.0          # In testing, all prompt should be provided
            self.empty_text_prompt = False      # No capbility to be empty prompt
        else:
            self.text_mask_ratio = self.config["text_mask_ratio"]
        


        # Read the CSV files
        info_lists = []
        for csv_file_name in os.listdir(csv_folder_path):       # Read all csv files
            csv_file_path  = os.path.join(csv_folder_path, csv_file_name)
            with open(csv_file_path) as file_obj: 
                reader_obj = csv.reader(file_obj) 
                
                # Iterate over each row in the csv  
                for idx, row in enumerate(reader_obj): 
                    if idx == 0:
                        elements = dict()
                        for element_idx, key in enumerate(row):
                            elements[key] = element_idx
                        continue

                    # Read the important information
                    info_lists.append(row)

        # Organize
        self.info_lists = info_lists
        self.element_idx_dict = elements

        # Log
        print("The number of videos for ", csv_folder_path, " is ", len(self.info_lists))
        # print("The memory cost is ", sys.getsizeof(self.info_lists))



    def __len__(self):
        return len(self.info_lists)



    @staticmethod
    def read_video(video_path, height, width):

        # Define the fetched resolution as the unit size resolution
        resolution = str(width) + "x" + str(height)

        # Check existence of the csv path
        assert(os.path.exists(video_path))
        
        # Read the video by ffmpeg; the FPS has no need to input, just use the default one
        video_stream, err = ffmpeg.input(
                                            video_path
                                        ).output(
                                            "pipe:", format = "rawvideo", pix_fmt = "rgb24", s = resolution, vsync = 'passthrough',
                                        ).run(
                                            capture_stdout = True, capture_stderr = True
                                        )      # The resize is already included, the read is already RGB
        video_np = np.frombuffer(video_stream, np.uint8).reshape(-1, height, width, 3)


        # Return
        return video_np


    @staticmethod
    def pack_ID_images(
                        image_paths: List[str], 
                        idx,
                        canvas_size: Tuple[int, int] = (256, 384), 
                        background_color: Tuple[int, int, int] = (0, 0, 0),         # Whole Black Background Color
                        ID_resize_range = [1.0 , 2.0],              
                        padding: int = 20,
                    ) -> None:
        """
        Stick Multiple visual identity images to one
        
        Params:
            image_paths: Paths
            canvas_size: Which is (Height, Width)
            background_color: Color order (B, G, R)
            padding: padding distance (in pixle) between each ID 

        Returns:
            Canvas_imgs: list of every possible canvas needed
        """

        
        canvas_h, canvas_w = canvas_size
        current_x, current_y = padding, padding
        current_row_height = 0
        canvas_num = 1
        

        # Build the first Canvas
        canvas = np.full((canvas_h, canvas_w, 3), background_color, dtype=np.uint8)
        

        # Iterate all ID images to process
        ID_imgs_info = []
        for img_idx, img_path in enumerate(image_paths):

            # File Check
            assert(os.path.exists(img_path))
            
            # Read the ID image
            ID_reference_img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)         # Follow Video + Segment to be RGB form.
            old_h, old_w = ID_reference_img.shape[:2]


            # Rescale the image 
            rescaled_size = random.uniform(*ID_resize_range)
            new_h = min(canvas_h - padding, int(old_h * rescaled_size))       # Cannot be over canvas height - padding
            new_w = min(canvas_w - padding, int(old_w * rescaled_size))       # Cannot be over canvas width - padding
            ID_reference_img = cv2.resize( ID_reference_img, (new_w, new_h))



            # Append the img and its area
            ID_imgs_info.append( (ID_reference_img, new_h * new_w, new_h, new_w) )


        # Sort the Canvas imgs from the smallest to the biggest to save the ID canvas needed
        ID_imgs_info.sort(key = lambda x: x[1])


        # Append for all the ID imgs
        canvas_imgs = []
        for (ID_reference_img, area, h, w) in ID_imgs_info:

            # Check if the ID image itself is already too large; if it is, we have to do resize
            if h + padding > canvas_h or w + padding > canvas_w:

                # Resize to the same size as the video 
                target_height = canvas_h - padding
                target_width = canvas_w - padding
                scale_h = target_height / max(h, w)
                scale_w = target_width / max(h, w)
                new_h, new_w = int(h * scale_h), int(w * scale_w)
                ID_reference_img = cv2.resize(ID_reference_img, (new_w, new_h), interpolation = cv2.INTER_AREA)

                # Calculate padding amounts on all direction
                pad_height1 = (target_height - ID_reference_img.shape[0]) // 2
                pad_height2 = target_height - ID_reference_img.shape[0] - pad_height1
                pad_width1 = (target_width - ID_reference_img.shape[1]) // 2
                pad_width2 = target_width - ID_reference_img.shape[1] - pad_width1

                # Apply padding to same resolution as the training farmes
                ID_reference_img = np.pad(
                                            ID_reference_img, 
                                            ((pad_height1, pad_height2), (pad_width1, pad_width2), (0, 0)), 
                                            mode = 'constant', 
                                            constant_values = 0
                                        )
                h, w = ID_reference_img.shape[:2]

            
            # Check if we need to change a row
            if current_x + w > canvas_w:
                current_x = padding
                current_y += current_row_height + padding
                current_row_height = 0
                
                
            # Check if we need a new Cnavs
            if current_y + h > canvas_h:

                # Save the Current Canvas
                canvas_imgs.append(canvas)
                canvas_num += 1
                
                # Build a new Canvas and renew all parameter
                canvas = np.full((canvas_h, canvas_w, 3), background_color, dtype=np.uint8)
                current_x, current_y = padding, padding
                current_row_height = 0
            

            # Put the picture in the canvas
            canvas[current_y : current_y+h, current_x : current_x+w] = ID_reference_img
            

            # Update the position
            current_x += w + padding
            if h > current_row_height:      # Store the max height image in this row
                current_row_height = h
        

        # Save the last canvas image
        if current_x > 0 or current_y > 0:
            canvas_imgs.append(canvas)


        # Visualize the Canvas (Comment Out Later)
        # for img_idx, canvas in enumerate(canvas_imgs):
        #     cv2.imwrite("canvas" + str(idx) + "_obj" + str(img_idx) + ".png", cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

        return np.array(canvas_imgs)




    def __getitem__(self, idx):

        while True:     # Iterate until there is a valid video read

            try:

                # Fetch the information
                info = self.info_lists[idx]
                instance_path = info[self.element_idx_dict["instance_path"]] if self.parent_folder_path is None else os.path.join(self.parent_folder_path, info[self.element_idx_dict["instance_path"]])
                camera_video_path_dict = json.loads(info[self.element_idx_dict["camera_video_path_dict"]])
                Robot_Obj_Segmentation_Store_Path = json.loads(info[self.element_idx_dict["Robot_Obj_Segmentation_Store_Path"]])
                original_height = int(info[self.element_idx_dict["height"]])
                original_width = int(info[self.element_idx_dict["width"]])
                video_total_num_frames = int(info[self.element_idx_dict["num_frames"]])       
                real_fps = float(info[self.element_idx_dict["fps"]])
                ID_PanopticSeg_Store_Info = json.loads(info[self.element_idx_dict["ID_PanopticSeg_Store_Path"]])

                

                # Read Video total number of frame; Mandatory to have the view view_main1
                # sample_video_path = os.path.join(camera_video_path_dict["view_main1"])
                # single_video_np = self.read_video(camera_video_path_dict["view_main1"], self.unit_height, self.unit_width)
                # video_total_num_frames = len(single_video_np)



                ################################## Define the text prompt and section to process ##########################################

                # Fetch the text prompt
                text_prompt_info = json.loads(info[self.element_idx_dict[self.caption_type]])
                scene_prompt, full_video_prompt, partial_video_prompts = text_prompt_info


                # Decide the Idx Start and End range && Corresponding Text Prompt
                if video_total_num_frames <= self.max_num_frames:       # If the video number of frames is less than max_num_frames, Just use Full

                    range_idx_start = 0                         # This case always start from 0
                    range_idx_end = video_total_num_frames
                    robot_arm_prompt = full_video_prompt        # Use the full prompt for short cases

                else:
                    
                    # Fetch a start place, should based on partial_video_prompts index
                    if self.is_val_testing:
                        range_idx_start, partial_prompt = partial_video_prompts[0]      # Select the first one in the partial prompt collections
                    else:
                        # Randomly choose one and use the index provided as the start idx
                        range_idx_start, partial_prompt = random.choice(partial_video_prompts)

                    # End is Start + max_step_frames_num
                    range_idx_end = min(video_total_num_frames, range_idx_start + self.max_num_frames)      # Cannot Get Over the max number of frames available

                    # Define the partial prompt in the range
                    robot_arm_prompt = partial_prompt
                # print("Video Range is", range_idx_start, range_idx_end)
                

                # Compose the text prompt: Scene Prompt + Partial Video Prompt
                text_prompt = scene_prompt + " " + robot_arm_prompt


                # Empty text prompt by chance
                if self.empty_text_prompt or random.random() < self.text_mask_ratio:
                    text_prompt = ""
                
                ###################################################################################################################################################




                #################################################  Read the video by ffmpeg and Segment Robot  ##########################################################


                # Make a placeholder for the stitched video
                instance_num_frames = math.ceil((range_idx_end - range_idx_start) / self.interpolation_frame_num)       # Take the ceiling
                video_gt_np = np.zeros((instance_num_frames, self.num_unit_on_row * self.unit_height, self.num_unit_on_column * self.unit_width, 3))      # shape is (F, H, W, C)
                video_robot_segment_merged_np = np.zeros((instance_num_frames, self.num_unit_on_row * self.unit_height, self.num_unit_on_column * self.unit_width, 3)).astype(np.uint8)
                
                

                # Record available views
                available_view_names = [view_name for view_name in camera_video_path_dict]


                # Iterate all views
                used_view_names = []       
                for row_idx, row in enumerate(self.view_name_choices):
                    
                    for col_idx, view_name in enumerate(row):       # Iterate each row in the list designed

                        # PlaceHolder is skipped
                        if view_name == "NAN":    
                            continue


                        # Check if it is arbitrary view setting?
                        if view_name == "ANY":
                            # This means that we can use any view in the dictionary as long as there is no repeat with previous results  
                            if available_view_names:    # As long as there is one view that is not consumed
                                view_name = random.choice(available_view_names)
                            else:
                                # No available views, we don't want repeat views being used
                                continue


                        # Some dataset is very random on the nubmer of view (To Be Specific, Bridge V2)
                        if view_name not in camera_video_path_dict:
                            # print("[LOG]: Cannot find view", view_name, "in the metadata for", instance_path)      # Log Check       
                            continue
                        else:
                            # Double Check to remove from the available_view_names and appended to the used_view_names
                            used_view_names.append(view_name)
                            available_view_names.remove(view_name)  # This view is consumed



                        single_video_path = camera_video_path_dict[view_name] if self.parent_folder_path is None else os.path.join(self.parent_folder_path, camera_video_path_dict[view_name])
                        # Sanity Check
                        if not os.path.exists(single_video_path):
                            raise Exception("This video path", single_video_path, "doesn't exists!")
                        

                        # Prepare Robot Segment video
                        robot_segment_video_path = os.path.join(Robot_Obj_Segmentation_Store_Path[view_name][0], "RobObj_segment.mp4") \
                                                        if self.parent_folder_path is None else os.path.join(self.parent_folder_path, Robot_Obj_Segmentation_Store_Path[view_name][0], "RobObj_segment.mp4")
                        # Sanity Check
                        if not os.path.exists(robot_segment_video_path):
                            raise Exception("This video path", robot_segment_video_path, "doesn't exists!")
                        


                        # Read the RGB video
                        single_video_np = self.read_video(single_video_path, self.unit_height, self.unit_width)

                        # Read the Segment video
                        robot_segment_video_np = self.read_video(robot_segment_video_path, self.unit_height, self.unit_width)       
                        # Unify to 0/1 binary mask; First Round, then Cast
                        robot_segment_video_np = (np.round(robot_segment_video_np/255.0)).astype(np.uint8)



                        # Crop to the target duration for **RGB** video
                        partial_video_np = single_video_np[range_idx_start : range_idx_end : self.interpolation_frame_num]

                        # Crop to the target duration for **Robot Segment** video
                        partial_robot_segment_video_np = robot_segment_video_np[range_idx_start : range_idx_end : self.interpolation_frame_num]

                        # Sniary Check that to video length should be the same
                        assert(len(partial_video_np) == len(partial_robot_segment_video_np))


                        # Append to the corresponding zone of the stitched video np
                        video_gt_np[ : , row_idx * self.unit_height : (row_idx+1) * self.unit_height , \
                                        col_idx * self.unit_width : (col_idx+1) * self.unit_width] = partial_video_np


                        # Merge segmentation mask and the GT video part of the Robot Arm (and possibly the interacted objects);     The base BG is used as white
                        video_robot_segment_merged_np[ : , row_idx * self.unit_height : (row_idx+1) * self.unit_height , \
                                                        col_idx * self.unit_width : (col_idx+1) * self.unit_width] = partial_robot_segment_video_np * partial_video_np
                        video_robot_segment_merged_np[ : , row_idx * self.unit_height : (row_idx+1) * self.unit_height , \
                                                        col_idx * self.unit_width : (col_idx+1) * self.unit_width][partial_robot_segment_video_np == 0] = 255                                  


                # Crop based on the max length allowed && the 4N + 1 pattern required
                valid_frame_num = min(self.max_num_frames,  4 * ((instance_num_frames - 1) // 4) + 1)       # Rounded to the closest 4N + 1 size
                video_gt_np = video_gt_np[ : valid_frame_num]       
                video_robot_segment_merged_np = video_robot_segment_merged_np[ : valid_frame_num]


                # Fetch the First Frame
                first_frame_seg_np = video_robot_segment_merged_np[0]

                
                # Select Frames and Convert to Tensor
                video_tensor = torch.tensor(video_gt_np)   # Convert to tensor
                if len(video_tensor) > self.max_num_frames:
                    raise Exception("The fetched RGB video is more than the max number of frames set!")
                
                robot_segment_tensor = torch.tensor(video_robot_segment_merged_np)   # Convert to tensor
                if len(robot_segment_tensor) > self.max_num_frames:
                    raise Exception("The fetched Robot Segment video is more than the max number of frames set!")


                # Data transforms and shape organize
                video_tensor = video_tensor.float() 
                video_tensor = torch.stack([train_transforms(frame) for frame in video_tensor], dim=0)
                video_tensor = video_tensor.permute(0, 3, 1, 2).contiguous()  # [F, C, H, W]

                robot_segment_tensor = robot_segment_tensor.float() 
                robot_segment_tensor = torch.stack([train_transforms(frame) for frame in robot_segment_tensor], dim=0)
                robot_segment_tensor = robot_segment_tensor.permute(0, 3, 1, 2).contiguous()  # [F, C, H, W]

                ###################################################################################################################################




                ##################################################### Prepare ID reference #######################################################

                # Itearte all views to collect ID paths
                ID_paths = []

                # Choose Visual Identity only from one view, to avoid ambiguity
                chosen_view_names = [random.choice(used_view_names)]      
                
                # Iterate all views
                for sub_view_name in chosen_view_names:
                    # Some dataset is very random on the nubmer of view (To Be Specific, Bridge V2)
                    if sub_view_name not in ID_PanopticSeg_Store_Info:
                        continue

                    # Extract the ID segmentation information
                    single_view_ID_PanopticSeg_Store_Info_lists = ID_PanopticSeg_Store_Info[sub_view_name]


                    # Read the right clip
                    single_view_ID_PanopticSeg_Info = None
                    for (clip_start_idx, content) in single_view_ID_PanopticSeg_Store_Info_lists:
                        if clip_start_idx == range_idx_start:
                            single_view_ID_PanopticSeg_Info = content    
                            break
                    
                    # Check 
                    if single_view_ID_PanopticSeg_Info is None:
                        continue
                        # raise Exception("Cannot match any ", range_idx_start, " Must have bug!")

                    # Curate all paths
                    for (single_view_ID_Segmentation_Store_Path, text_name, boundary_info) in single_view_ID_PanopticSeg_Info:
                        single_view_ID_Segmentation_Store_Path = single_view_ID_Segmentation_Store_Path  if self.parent_folder_path is None else os.path.join(self.parent_folder_path, single_view_ID_Segmentation_Store_Path)
                        ID_paths.append(single_view_ID_Segmentation_Store_Path)


                # Pack imgs
                if len(ID_paths) != 0:

                    # Pack Images to be compact enough to save tokens
                    ID_imgs_np = self.pack_ID_images(ID_paths, idx, canvas_size = (self.num_unit_on_row * self.unit_height, self.num_unit_on_column * self.unit_width), ID_resize_range = self.ID_resize_range)

                    # Limit the max number of page (Multi-Page might be too costly)
                    ID_imgs_np = ID_imgs_np[:self.max_num_ID_page]

                    # Data transforms and shape organize
                    ID_tensor = torch.tensor(ID_imgs_np)
                    ID_tensor = ID_tensor.float() 
                    ID_tensor = torch.stack([train_transforms(frame) for frame in ID_tensor], dim=0)
                    ID_tensor = ID_tensor.permute(0, 3, 1, 2).contiguous()  # [F, C, H, W]

                else:

                    # As a Place Holder
                    ID_imgs_np = np.zeros((0, self.unit_height, self.unit_width, 3))
                    ID_tensor = torch.tensor(ID_imgs_np)

                #############################################################################################################################


            except Exception as e:
                print("The exception is ", e)
                old_idx = idx
                idx = random.randint(0, len(self.info_lists))
                print("We cannot process the video", old_idx, " and we choose a new idx of ", idx)
                continue     # For any error occurs, we run it again with new idx proposed (a random int less than current value)


            # If everything is ok, we should break at the end
            break
        

        # Return the information
        return {
                    "video_tensor": video_tensor,
                    "text_prompt": text_prompt,
                    "robot_segment_tensor": robot_segment_tensor,
                    "ID_tensor": ID_tensor,
                    "first_frame_seg_np": first_frame_seg_np,

                    # The rest are auxiliary data for the validation/testing purposes
                    "video_gt_np": video_gt_np,
                    "ID_imgs_np": ID_imgs_np,
                    "robot_segment_video_np": video_robot_segment_merged_np,
                    "camera_video_path_dict": camera_video_path_dict,
                }
    



    