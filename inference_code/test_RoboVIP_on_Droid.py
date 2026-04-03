import os, sys, shutil
import csv
import numpy as np
import ffmpeg
import cv2
import time
import collections
import json
import random
import PIL
import imageio

# Some Environment Setting
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true" 


import torch
from torch.utils.data import DataLoader, Dataset
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel
from omegaconf import OmegaConf
from diffusers.utils import export_to_video, load_image
from diffusers import AutoencoderKLWan
from transformers import CLIPVisionModel
from huggingface_hub import hf_hub_download

# Import files from the local fodler
root_path = os.path.abspath('.')
sys.path.append(root_path)
from pipelines.pipeline_wan_v2v_withID import WanVideoToVideoPipeline
from architecture.transformer_wan import WanTransformer3DModel
from data_loader.dataset_mv2mv_withID import VideoDataset_Robotics_MV2MV_withID




if __name__ == "__main__":


    # Data and Output Setting
    robovip_data_folder_path = "RoboVIP_data"                               # Input (Follow Readme to download this one)    
    store_parent_folder_name = "RoboVIP_Test_on_Droid"                      # Output Path (auto delete for each run)
    view_name_choices = [ [ "view_wrist1" ], [ "view_main1" ] ]             # Fix View in Testing to be consistent


    # Model Setting
    base_model_id = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"          # Use the 720P version of Wan2.1-I2V (Wan-AI/Wan2.1-I2V-14B-720P-Diffusers)        
    RoboVIP_weight_path = "HikariDawn/RoboVIP_Droid"                # HuggingFace of RoboVIP (Droid version)


    # Basic Inference Setting
    evaluation_folder_path = os.path.join(robovip_data_folder_path, "evaluation_Droid_dataset")
    test_csv_folder_path = os.path.join(evaluation_folder_path, "csv_evaluation_Droid")    
    base_config_path = "config/train_Wan_14B_MV2MV_withID_Droid.yaml"
    num_inference_steps = 50        # Default setting was 50
    preset_height = 320             # Same as our training resolution
    preset_width = 416   
    num_views = 2
    preset_num_frames = 49
    num_test = 300         




    # Auxiliary Setting: Replace information (Especially the height and width information, if needed)
    config = OmegaConf.load(base_config_path)
    config['unit_height'] = preset_height
    config['unit_width'] = preset_width
    config['num_frames'] = preset_num_frames



    # Prepare the Folder
    store_json_path = "results_" + store_parent_folder_name + ".json"
    store_parent_folder_path = os.path.join(".", "results_" + store_parent_folder_name)    
    if os.path.exists(store_parent_folder_path):
        shutil.rmtree(store_parent_folder_path)
    os.makedirs(store_parent_folder_path)

    

    ###################################################### Load the Model Unit ###########################################################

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

    ######################################################################################################################################


    # Prepare the Test Dataloader
    test_dataset = VideoDataset_Robotics_MV2MV_withID(
                                                        config, 
                                                        test_csv_folder_path, 
                                                        parent_folder_path = evaluation_folder_path,        
                                                        view_name_choices = view_name_choices, 
                                                        is_val_testing = True,
                                                    )
    test_dataloader = DataLoader(
                                    test_dataset,
                                    batch_size = 1,
                                    shuffle = False,        # For the testing, we set shuffle to be False for a consistent results
                                    num_workers = 1,
                                )  



    # Iterate the test dataloader
    start_time = time.time()
    for instance_idx, batch in enumerate(test_dataloader):

        if instance_idx >= num_test:
            break
        print("This is instance", str(instance_idx))
        

        # Prepare the folder
        store_folder_path = os.path.join(store_parent_folder_path, "instance" + str(instance_idx))
        os.makedirs(store_folder_path)


        ## Fetch and Only Read the first batch size
        first_frame_seg_np = np.asarray(batch["first_frame_seg_np"][0])
        robot_segment_video_np = np.uint8(np.asarray(batch["robot_segment_video_np"][0]))     
        video_gt_np = np.uint8(np.asarray(batch["video_gt_np"][0]))
        ID_imgs_np = np.uint8(np.asarray(batch["ID_imgs_np"][0]))

        ## Condition tensor
        robot_segment_tensor = batch["robot_segment_tensor"]
        ID_tensor = batch["ID_tensor"]

        ## Text prompt
        text_prompt = batch["text_prompt"][0] 



        # Save the GT 
        assert(video_gt_np.shape[0] == preset_num_frames)
        imageio.mimsave(os.path.join(store_folder_path, "gt_video.mp4"), video_gt_np, fps=12)
        # for frame_idx, gt_img_frame in enumerate(video_gt_np):        # Save per frame
        #     save_path = os.path.join(store_folder_path, "gt_frame"+str(frame_idx)+".png")
        #     cv2.imwrite(save_path, cv2.cvtColor(gt_img_frame, cv2.COLOR_RGB2BGR))

        
        # Convert first frame np to image form
        first_frame_seg_path = os.path.join(store_folder_path, "first_frame_segment.png")
        cv2.imwrite(first_frame_seg_path, cv2.cvtColor(first_frame_seg_np, cv2.COLOR_RGB2BGR))


        # Wirte the full Robot Segment
        imageio.mimsave(os.path.join(store_folder_path, "segment.mp4"), robot_segment_video_np, fps=6)


        # Save the ID reference
        for id_idx, ID_img in enumerate(ID_imgs_np):
            cv2.imwrite(os.path.join(store_folder_path, "ID" + str(id_idx) + ".png"), cv2.cvtColor(ID_img, cv2.COLOR_BGR2RGB))


        # Save the text prompt
        with open(os.path.join(store_folder_path, 'text_prompt.txt'), 'w') as file:
            file.write(text_prompt)


        # Call the Inference Pipeline
        first_frame_seg_image = load_image(first_frame_seg_path)
        video = pipe(
                        cond_video = robot_segment_tensor, 
                        cond_ID = ID_tensor,
                        first_frame_seg_image = first_frame_seg_image, 
                        prompt = text_prompt,
                        height = num_views * preset_height, width = preset_width, 
                        num_frames = len(robot_segment_video_np),   # The generated number of frames is corresponding to the number of segmentation provided
                        guidance_scale = 5.0      
                    ).frames[0]     # Negative text prompt is set to empty for Robotics case


        # Store the result
        export_to_video(video, os.path.join(store_folder_path, "generated_video.mp4"), fps=8)


        # Write as Frames for Generated Video (padded version)
        # for frame_idx, frame_np in enumerate(video):
        #     # Save the gen frame
        #     save_path = os.path.join(store_folder_path, "gen_frame"+str(frame_idx)+".png")
        #     cv2.imwrite(save_path, cv2.cvtColor(np.uint8(frame_np*255), cv2.COLOR_BGR2RGB))
            

    full_time_spent = int(time.time() - start_time)
    print("Time spent for Inference is %d min %d s" %(full_time_spent//60, full_time_spent%60))



    print("Finished!")