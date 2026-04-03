'''
    Video Caption by Qwen2.5-VL-Instruct 32B, Targeting at Multiview
'''

import os, sys, shutil
import csv
import gc
import time
import argparse
import signal
import ffmpeg
import json
import numpy as np
import math

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
csv.field_size_limit(1310720)       # Default setting is 131072, 10x expand should be enough


# Handler function that raises TimeoutError
def timeout_handler(signum, frame):
    raise TimeoutError("Time exceeded for function execution")



def qwen_generate_text(qwen_model, processor, target_video_tensor, instruction_prompt, frame_sample_num, num_views, device):


    # Messages containing a local video path and a text query
    messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                # "video": video_path,
                                "max_pixels": num_views * target_height * target_width,     # *2 because we sticked vertically for MV
                            },
                            {
                                "type": "text", 
                                "text": instruction_prompt,
                            },
                        ],
                    }
                ]


    # Define the fetch indices
    fetch_indices = np.linspace(0, len(target_video_tensor) - 1, frame_sample_num, dtype=int) 



    # Crop the video length based on the needs in training to speed up process
    crop_video_inputs = [target_video_tensor[fetch_indices].permute(0, 3, 1, 2)]



    # In Qwen 2.5 VL, frame rate information is also input into the model to align with absolute time.
    qwen_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # image_inputs, video_inputs = process_vision_info(messages)        # HACK: deprecated, memory leak occurs


    # Final Pre-Process
    inputs = processor(
                            text = [qwen_text],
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


    # Qwen Generate
    generated_ids = qwen_model.generate(**inputs, max_new_tokens = 128)
    generated_ids_trimmed = [
                                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                            ]
    output_text = processor.batch_decode(
                                            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                                        )[0]


    return output_text.encode("utf-8").decode("utf-8")



def single_process(input_csv_folder_path, store_csv_folder_path, target_height, target_width):
    

    # Setting
    store_freq = 10
    device = 'cuda'


    # Read the csv file
    csv_idx = process_idx
    csv_file_path = os.path.join(input_csv_folder_path, "sub" + str(csv_idx) + ".csv")
    print("CSV file we read is ", csv_file_path)


    # Prepare the store file path
    store_file_path = os.path.join(store_csv_folder_path, "sub" + str(csv_idx) + ".csv")
    if not resume and os.path.exists(store_file_path):
        # Remove existing csv
        print("We will remove ", store_file_path)
        os.system("rm -rf " + store_file_path)


    # Resume the store csv  
    find_resume = True
    if resume:      # Read the last store row
        find_resume = False
        with open(store_file_path, 'r') as file:
            reader = csv.reader(file)
            store_rows = list(reader)
            last_store_row = store_rows[-1]
            print("The number of rows we have processed in the store csv is ", len(store_rows))
            

    # Init the model
    processor = AutoProcessor.from_pretrained(model_path)
    # bnb_config = BitsAndBytesConfig(
    #                                     load_in_4bit=True,
    #                                     bnb_4bit_compute_dtype=torch.float16,  # Use float16 for computations
    #                                     bnb_4bit_use_double_quant=True,
    #                                     bnb_4bit_quant_type='nf4',  # NormalFloat4 quantization
    #                                 )             # NOTE: this is Int4 quant, not very needed for 32B, slight performance Drop
    qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                                                                        model_path, torch_dtype = "auto", 
                                                                        # quantization_config = bnb_config,
                                                                    ).to(device)
    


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
                if not resume:
                    with open(store_file_path, 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerows([row + new_addition_content])
                continue

            
            try:    

                # Read important information
                camera_video_path_dict = json.loads(row[elements["camera_video_path_dict"]])
                # num_frames = int(row[elements["num_frames"]])
                # real_fps = float(row[elements["fps"]])
                # provided_text = str(row[elements["provided_text"]])
                

                videos = []
                print()     # Change line for the log
                for view_name in camera_video_path_dict:

                    # Fetch
                    if view_name.find("wrist") != -1:
                        print("We only choose main view for caption, not wrist view!")
                        continue
                    if view_name.find("main3") != -1:       
                        print("This is main view3 and will be skipped!")
                        continue
                    single_video_path = camera_video_path_dict[view_name]
                    print("Video path is ", single_video_path)

                
                    # Read the video by ffmpeg, not decod
                    resolution = str(target_width) + "x" + str(target_height)
                    video_stream, err = ffmpeg.input(
                                                        single_video_path,
                                                    ).output(
                                                        "pipe:", format = "rawvideo", pix_fmt = "rgb24", s = resolution, vsync = 'passthrough',
                                                    ).run(
                                                        capture_stdout = True, capture_stderr = True
                                                    )      # The resize is already included
                    video_np = np.frombuffer(video_stream, np.uint8).reshape(-1, target_height, target_width, 3)

                    # Append
                    videos.append(video_np)


                # Stitch the video vertically
                num_views = len(videos)
                if num_views != 1:          # Multi-View Case

                    minimum_length = min([len(video) for video in videos])      # Unify the length
                    stitched_video = []
                    for frame_idx in range(minimum_length):
                        frames = [video[frame_idx] for video in videos]
                        stitched_frame = np.vstack(tuple(frames))
                        stitched_video.append(stitched_frame)
                    stitched_video = np.array(stitched_video)
                    stitched_video_tensor = torch.tensor(stitched_video).to(device)

                else:       # Only single view is available
                    stitched_video_tensor = torch.tensor(np.array(videos[0])).to(device)

                # Other fetch
                fetched_num_frames = len(stitched_video_tensor)
                print("Full Number of frame is", fetched_num_frames)




                ## Step1: Scene Prompt Generation 
                scene_prompt = qwen_generate_text(qwen_model, processor, stitched_video_tensor, scene_prompt_instruction, scene_prompt_frame_sample_num, num_views, device)
                print("Scene Prompt is ", scene_prompt)



                ## Step2: Video Full Prompt Generation
                full_video_prompt = qwen_generate_text(qwen_model, processor, stitched_video_tensor, full_video_prompt_instruction, full_video_prompt_frame_sample_num, num_views, device)
                print("Full Video Prompt is ", full_video_prompt)



                ## Step3: Patial Prompt based on the duration clip
                partition_prompts = []
                step_size = max(fetched_num_frames // sample_num_per_video, partial_video_prompt_frame_range)
                start_idx = 0
                while start_idx + partial_video_prompt_frame_range < fetched_num_frames:
                    
                    # Crop the partition needed
                    partition_video_tensor = stitched_video_tensor[ start_idx : start_idx + partial_video_prompt_frame_range]
                    sample_idx = np.linspace(0, len(partition_video_tensor) - 1, partial_video_prompt_frame_sample_num, dtype=int)     
                    partition_video_tensor = partition_video_tensor[sample_idx]

                    # Generate partition prompts
                    partition_video_prompt = qwen_generate_text(qwen_model, processor, partition_video_tensor, partial_video_prompt_instruction, partial_video_prompt_frame_sample_num, num_views, device)
                    print("Partition Video Prompt of frame index ", start_idx, " is ", partition_video_prompt)

                    # Append
                    partition_prompts.append((start_idx, partition_video_prompt))

                    # Update
                    start_idx += step_size


                # Append all prompts
                prompts = [scene_prompt, full_video_prompt, partition_prompts]


                # Update the text prompt
                info_lists.append(row + [json.dumps(prompts)])      # Use json.loads

                # Clean cache
                gc.collect()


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


            except Exception as error:
                print("There is exception!", error)
                print("We Jump this one!")
                continue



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


    # Model and inputs outputs Setting       
    model_path = "Qwen/Qwen2.5-VL-32B-Instruct"          # Qwen/Qwen2.5-VL-32B-Instruct  NOTE: You can also tried Qwen3, but that usually require few modification
    input_csv_folder_path = "csv_files/BridgeV2_filter_basic"                # Input
    store_csv_folder_path = "csv_files/BridgeV2_filter_basic_caption"        # Output     
    store_prompt_name = "Qwen_prompts"          # This should match the key name note inside the config yaml
    is_multi_view = True                        # Important!!!        NOTE: If you want to do Multi-view Caption, you need to put this to be True (For BridgeV2 + Droid)
    resume = False                              # Long time not used, use with care!


    # Video Processing Setting for each Video
    target_height = 384         # 360x420 is the default resolution
    target_width = 480


    # Scene Prompt Setting (Multi-view version has slight difference in caption)
    if is_multi_view:
        scene_prompt_instruction = "Describe the scene setup in the video (exclude the robot arm) within 15 words. The inputs is a vertically stitched multi-view video. Only provide information with high confidence."
    else:
        scene_prompt_instruction = "Describe the scene setup in the video (exclude the robot arm) within 15 words. Only provide information with high confidence."
    scene_prompt_frame_sample_num = 3


    # Full Video Setting
    if is_multi_view:
        full_video_prompt_instruction = "Describe the action of the robot arm briefly in the video within 15 words. The inputs is a vertically stitched multi-view video. Only provide information with high confidence."
    else:
        full_video_prompt_instruction = "Describe the action of the robot arm briefly in the video within 15 words. Only provide information with high confidence."
    full_video_prompt_frame_sample_num = 15


    # Partial Prompt Setting
    if is_multi_view:
        partial_video_prompt_instruction = "Describe the action of the robot arm briefly in the video within 10 words. Do not predict what will happen. Just focus on what has been done. The inputs is a vertically stitched multi-view video. Only provide information with high confidence."
    else:
        partial_video_prompt_instruction = "Describe the action of the robot arm briefly in the video within 10 words. Do not predict what will happen. Just focus on what has been done. Only provide information with high confidence."
    sample_num_per_video = 4                            # How many split in a clip
    partial_video_prompt_frame_range = 24               # Original Max Fetch Duration number of frames 
    partial_video_prompt_frame_sample_num = 5           # Equally Sampled Frames for VLM input
    

    


    # Prepare the folder
    if not os.path.exists(store_csv_folder_path):
        os.makedirs(store_csv_folder_path, exist_ok=True)



    # Inferece Process
    single_process(input_csv_folder_path, store_csv_folder_path, target_height, target_width)



    print("Finished!")