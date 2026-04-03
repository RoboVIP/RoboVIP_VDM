import os, sys, shutil
import pandas as pd
import time
import csv
import ffmpeg
import imageio
import json
import numpy as np
from multiprocessing import Process
import multiprocessing
import cv2
import argparse


def get_video_length(cap, method="looping"):
    assert method in ["header", "set", "looping"]

    if method == "header":
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    elif method == "looping":
        length = 0
        while True:
            ret, frame = cap.read()
            
            # If 'ret' is False, then the video has ended or there's an error
            if not ret:
                break
            
            length += 1
        
    else:
        cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1)
        length = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

    return length



def convert_iso_duration_to_seconds(duration):
    # Remove the 'PT' prefix
    time_part = duration[2:]
    
    hours = minutes = seconds = 0
    
    # Extract hours
    if 'H' in time_part:
        hours, time_part = time_part.split('H')
        hours = int(hours)
    
    # Extract minutes
    if 'M' in time_part:
        minutes, time_part = time_part.split('M')
        minutes = int(minutes)
    
    # Extract seconds
    if 'S' in time_part:
        seconds = int(time_part[:-1])
    
    # Convert all to seconds
    total_seconds = (hours * 3600) + (minutes * 60) + seconds
    return total_seconds



def single_process( csv_folder_path,
                    store_folder_path,
                    process_id, 
                    min_num_frames_needed, 
                    max_num_frames_needed,
                    valid_aspect_ratio,
                    min_width_threshold,
                    ):

    # Setting
    store_freq = 10


    # Read the csv file
    csv_file_path = os.path.join(csv_folder_path, "sub" + str(process_id) + ".csv")
    store_file_path = os.path.join(store_folder_path, "sub" + str(process_id) + ".csv")
    print("We are processing ", csv_file_path)


    # Prepare the folder
    if os.path.exists(store_file_path):
        os.remove(store_file_path)


    # Read all row in the csv file
    info_lists = []
    start_time = time.time()
    invalid_num_frames_too_small, invalid_num_frames_too_many, invalid_aspect_ratio, invalid_resolution, invalid_fps, invalid_duration = [], [], [], [], [], []
    with open(csv_file_path) as file_obj: 
    
        reader_obj = csv.reader(file_obj) 
        
        # Iterate over each row in the csv  
        for idx, row in enumerate(reader_obj): 
            if idx == 0:    # The first line is the title of content

                elements = dict()
                for element_idx, key in enumerate(row):
                    elements[key] = element_idx

                # Append the first row with all index information
                row.extend(["height", "width", "num_frames", "fps", "total_seconds"])   # Add all new elements   "num_frames" is already incuded
                info_lists.append(row)
                print("The first row is ", row)
                continue

            elif idx % store_freq == 0:    # Store and update the log
                
                # Log
                print("We have processed ", idx / 1000, "K videos")
                print("The number of valid videos we found in this iter is ", len(info_lists))
                full_time_spent = int(time.time() - start_time)
                print("Time spent is %d min %d s" %(full_time_spent//60, full_time_spent%60))

                # Store the csv
                with open(store_file_path, 'a', newline='', encoding="utf-8") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerows(info_lists)

                # Restart the info_lists
                info_lists = []    




            # Fetch the needed and important information
            instance_path = row[elements["instance_path"]]        
            camera_video_path_dict = json.loads(row[elements["camera_video_path_dict"]])

            # Consider One video as the anchor
            video_path = camera_video_path_dict["view_main1"]


            # Try to read basic information and see if it is still valid
            try:
                cap = cv2.VideoCapture(video_path)
            except Exception:
                print("Invalid read for the video at ", video_path)
                continue


            # Get basic setting
            height, width, fps = (
                                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                    float(cap.get(cv2.CAP_PROP_FPS)),
                                )
            

            # Read number of frames by ffmpeg
            resolution = str(width) + "x" + str(height)
            video_stream, err = ffmpeg.input(
                                                video_path
                                            ).output(
                                                "pipe:", format = "rawvideo", pix_fmt = "rgb24", s = resolution
                                            ).run(
                                                capture_stdout = True, capture_stderr = True
                                            )      # The resize is already included
            
            video_np = np.frombuffer(video_stream, np.uint8).reshape(-1, height, width, 3)
            num_frames = len(video_np)
            

            # Read the Duration
            if fps != 0:
                total_seconds = num_frames / fps
            else:
                total_seconds = 0


            # Set threshold for the invalid fps
            aspect_ratio = width/height
            if aspect_ratio < valid_aspect_ratio:
                print("The aspect ratio is not ideal:", aspect_ratio)
                invalid_aspect_ratio.append([video_path, "Invalid Aspect Ratio at " + str(aspect_ratio)])
                continue


            # Filter for those whose resolution is too small
            if width < min_width_threshold or height < 0.7 * min_width_threshold:
                print("The width is too small:", width)
                invalid_resolution.append([video_path, "Invalid Resolution with width and height " + str(width) + ", " + str(height)])
                continue


            # Set threshold for frame num
            if num_frames <= min_num_frames_needed:
                print("The number of frames is too small:", num_frames, " from video ", video_path)
                invalid_num_frames_too_small.append([video_path, "Invalid Number of frame of " + str(num_frames)])
                continue
            

            # For more frames available, we can choose to crop the video
            if num_frames >= max_num_frames_needed:
                print("The number of frames is too many:", num_frames)
                invalid_num_frames_too_many.append([video_path, "Invalid Number of frame of " + str(num_frames)])

                # Crop the video
                if crop_long_frames:

                    # Iterate each file
                    new_camera_video_path_dict = {}
                    for view_name in camera_video_path_dict:

                        sub_video_path = camera_video_path_dict[view_name]


                        # Read number of frames by ffmpeg
                        resolution = str(width) + "x" + str(height)
                        video_stream, err = ffmpeg.input(
                                                            sub_video_path
                                                        ).output(
                                                            "pipe:", format = "rawvideo", pix_fmt = "rgb24", s = resolution, vsync = 'passthrough',         # vsync = 'passthrough' is crucial in accurately reading video with fps like 29.97 fps etc.
                                                        ).run(
                                                            capture_stdout = True, capture_stderr = True
                                                        )      # The resize is already included
                        video_np = np.frombuffer(video_stream, np.uint8).reshape(-1, height, width, 3)


                        # Crop videos that is too long to save valuable datsets
                        crop_video_np = video_np[:max_num_frames_needed]
                        num_frames = len(crop_video_np)
                        crop_video_path = os.path.join(instance_path, sub_video_path.split('.')[0] + "_crop.mp4")
                        if os.path.exists(crop_video_path):
                            os.remove(crop_video_path)
                        imageio.mimsave(crop_video_path, crop_video_np, fps=fps)    # Align the real fps


                        # Write to the new camera video path dictionary
                        new_camera_video_path_dict[view_name] = crop_video_path
                        print("The new crop path is ", crop_video_path)
                    

                    # Replace the video path dictionary in row
                    row[elements["camera_video_path_dict"]] = json.dumps(new_camera_video_path_dict)


                else:
                    continue


            # Record the valid one
            row.extend([height, width, num_frames, fps, total_seconds])
            info_lists.append(row)
            print("Finished Instance ", idx)



    print("invalid_num_frames_too_small, invalid_num_frames_too_many, invalid_aspect_ratio, invalid_resolution, invalid_fps, and invalid_duration is ", 
          len(invalid_num_frames_too_small), len(invalid_num_frames_too_many), len(invalid_aspect_ratio), len(invalid_resolution), len(invalid_fps), len(invalid_duration))



    # Store the csv
    with open(store_file_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(info_lists)



if __name__ == "__main__":


    # Argument
    parser = argparse.ArgumentParser()
    parser.add_argument('--GPU_offset', type=int, default=0)
    parser.add_argument('--Process_idx', type=int, default=0)
    args = parser.parse_args()
    

    # Fundamental Setting
    csv_folder_path = "csv_files/BridgeV2_new_raw"                # Input
    store_folder_path = "csv_files/BridgeV2_filter_basic"         # Output
    GPU_offset = args.GPU_offset


    # Filter Setting
    min_num_frames_needed = 20      # Add more frames needed.  Recommend 20 for Bridge Dataset, other can be longer 
    max_num_frames_needed = 550     # If there are too many frames, it is not very ideal then; Prepared for the Droid dataset
    crop_long_frames = True         # Whether we crop video that is too long? This is store a new NAME_crop.mp4 video as cropped on
    valid_aspect_ratio = 1.0        # Here we set 1:1
    min_width_threshold = 200       # The height is 0.7 * min_width_threshold
    


    # Prepare the csv file
    if not os.path.exists(store_folder_path):
        os.makedirs(store_folder_path, exist_ok = True)


    # Single Process
    single_process(csv_folder_path, store_folder_path, GPU_offset, min_num_frames_needed, max_num_frames_needed, valid_aspect_ratio, min_width_threshold)
