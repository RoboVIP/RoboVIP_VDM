
'''
    This file is used to segment multiple frames in the video by panoptic segmentation. We still store sampled points at the end.
    "conda activate oneformer" with oneformer environment is needed.
'''

import os, sys, shutil
import argparse
import numpy as np
from PIL import Image
import gc
import cv2
import random
import imutils
import time
import ffmpeg
import json
import collections
import csv
import subprocess
import torch
from detectron2.config import get_cfg
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.data import MetadataCatalog
from huggingface_hub import hf_hub_download


# Import files from the local path
root_path = os.path.abspath('.')
sys.path.append(root_path)
from preprocess.oneformer_code.oneformer import (
    add_oneformer_config,
    add_common_config,
    add_swin_config,
    add_dinat_config,
)
from preprocess.oneformer_code.demo.defaults import DefaultPredictor
from preprocess.oneformer_code.demo.visualizer import Visualizer, ColorMode



KEY_DICT = {
            "COCO (133 classes)": "coco",
            }

SWIN_CFG_DICT = {
                    "coco": "preprocess/oneformer_code/configs/coco/oneformer_swin_large_IN21k_384_bs16_100ep.yaml",        # Local Path
                }

SWIN_MODEL_DICT = {
                     "coco": hf_hub_download(repo_id="shi-labs/oneformer_coco_swin_large", 
                                                    filename="150_16_swin_l_oneformer_coco_100ep.pth"),    
                }

DINAT_CFG_DICT = {
                    "coco": "oneformer_code/configs/coco/oneformer_dinat_large_bs16_100ep.yaml",        # Local Path
                }

DINAT_MODEL_DICT = {
                    "coco": hf_hub_download(repo_id="shi-labs/oneformer_coco_dinat_large", 
                                                    filename="150_16_dinat_l_oneformer_coco_100ep.pth"),   
                    }

MODEL_DICT = {"DiNAT-L": DINAT_MODEL_DICT,
                "Swin-L": SWIN_MODEL_DICT }

CFG_DICT = {"DiNAT-L": DINAT_CFG_DICT,
            "Swin-L": SWIN_CFG_DICT }

WIDTH_DICT = {
                "coco": 512,
            }

cpu_device = torch.device("cpu")

PREDICTORS = {
    "DiNAT-L": {
                    "COCO (133 classes)": None,
                },
    "Swin-L": {
                "COCO (133 classes)": None,
            }
}

METADATA = {
    "DiNAT-L": {
                    "COCO (133 classes)": None,
                },
    "Swin-L": {
                    "COCO (133 classes)": None,
                }
}



REFERENCE_OBJECT_CLASS = [
                            'bus', 'boat', 
                            'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 
                            'handbag', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',  'baseball bat', 
                            'baseball glove', 'tennis racket', 'bottle', 'wine glass', 'cup',
                            'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 
                            'cake', 'chair', 'laptop','remote', 
                            'keyboard', 'cell phone', 'book', 'clock', 
                            'scissors', 'teddy bear', 'blanket', 'cardboard',
                            'flower', 'fruit', 'pillow', 'towel', 'food-other-merged', 
                            # Below are newly added:
                            'microwave', 'oven', 'toaster', 'refrigerator', 'potted plant', 'couch',
                            'banner', 'net', 'platform', 'bench', 
                            'mirror-stuff', 'bed', 'vase', 'tent', 
                            'paper-merged', 'cabinet-merged', 'curtain'
                            # Not sure for the following:    
                            # 'cabinet-merged', 'table-merged', 'dining table', 'fire hydrant', 'stop sign', 'counter', 'airplane', 'bicycle', 
                            # 'car', 'cat', 'bird', 'dog', 'fork', 'hair drier', 'horse', 'kite', 'knife', 'motorcycle', 'mouse', 'parking meter', 
                            # 'pizza', 'donut', 'shelf', 'sink', 'skateboard', 'snowboard', 'stairs', 'surfboard', 'tie', 'toothbrush', 
                            # 'train', 'truck', 'tv', 'umbrella', 
                        ]


def setup_modules():

    # Only load one kinds of model
    dataset = "COCO (133 classes)"
    backbone = "Swin-L"


    cfg = setup_cfg(dataset, backbone)

    metadata = MetadataCatalog.get(
                                    cfg.DATASETS.TEST_PANOPTIC[0] if len(cfg.DATASETS.TEST_PANOPTIC) else "__unused"
                                )

    PREDICTORS[backbone][dataset] = DefaultPredictor(cfg)
    METADATA[backbone][dataset] = metadata

    return metadata


def setup_cfg(dataset, backbone):

    # load config from file and command-line arguments
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_common_config(cfg)
    add_swin_config(cfg)
    add_oneformer_config(cfg)
    add_dinat_config(cfg)
    dataset = KEY_DICT[dataset]
    cfg_path = CFG_DICT[backbone][dataset]
    cfg.merge_from_file(cfg_path)
    if torch.cuda.is_available():
        cfg.MODEL.DEVICE = 'cuda'
    else:
        raise Exception('You must have the CUDA GPU!')
    cfg.MODEL.WEIGHTS = MODEL_DICT[backbone][dataset]
    cfg.freeze()
    
    return cfg


def panoptic_run(img, predictor, metadata, debug = False):

    # Inference Execute
    predictions = predictor(img, "panoptic")
    panoptic_seg, segments_info = predictions["panoptic_seg"]


    # Visualize Segmentation with labels
    visualizer = Visualizer(img[:, :, ::-1], metadata = metadata, instance_mode=ColorMode.IMAGE)
    out = visualizer.draw_panoptic_seg_predictions(
                                                    panoptic_seg.to(cpu_device), segments_info, alpha=0.5
                                                )
    out = Image.fromarray(out.get_image())
    
        
    return panoptic_seg, segments_info, out




@torch.no_grad()
def segment(img, dataset, backbone, debug):

    # Set the model
    predictor = PREDICTORS[backbone][dataset]
    metadata = METADATA[backbone][dataset]

    # Read the image
    width = WIDTH_DICT[KEY_DICT[dataset]]
    img = imutils.resize(img, width = width)

    # Inference
    panoptic_seg, segments_info, out_map = panoptic_run(img, predictor, metadata, debug)


    return panoptic_seg, segments_info, metadata, out_map




def mask_to_bbox(mask):
    
    # Find rows and columns where the mask is not zero
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        # If there are no nonzero values in the mask, return None
        return None

    # Find the bounding box's edges
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    # Return the bounding box coordinates
    return int(xmin), int(ymin), int(xmax), int(ymax)




@torch.no_grad()
def single_process(csv_folder_path, store_folder_path, process_idx):

    # Setting
    store_freq = 20
    device = "cuda"
    backbone = "Swin-L"
    dataset = "COCO (133 classes)"
    debug = False


    # Read the csv file
    csv_idx = process_idx
    csv_file_path = os.path.join(csv_folder_path, "sub" + str(csv_idx) + ".csv")
    print("CSV file we read is ", csv_file_path)


    # Prepare the store file path
    store_file_path = os.path.join(store_folder_path, "sub" + str(csv_idx) + ".csv")
    if os.path.exists(store_file_path):
        # Remove existing csv
        print("We will remove ", store_file_path)
        os.remove(store_file_path)



    # Read all row in the csv file
    start_time = time.time()
    info_lists = []
    with open(csv_file_path) as file_obj: 
        reader_obj = csv.reader(file_obj) 
        
        # Iterate over each row in the csv  
        for row_idx, row in enumerate(reader_obj): 
            global cur_idx
            cur_idx = row_idx

            # For the first row case (With all title content)
            if row_idx == 0:        # The first line is the title of content
                elements = dict()
                for element_idx, key in enumerate(row):
                    elements[key] = element_idx

                print("The first row is ", row + [store_csv_column_name])

                # Store the csv
                with open(store_file_path, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerows([row + [store_csv_column_name]])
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


            

            # Read important information
            original_height = int(row[elements["height"]])
            original_width = int(row[elements["width"]])
            real_fps = float(row[elements["fps"]])
            camera_video_path_dict = json.loads(row[elements["camera_video_path_dict"]])
            all_prompts = json.loads(row[elements["Qwen_prompts"]])
            scene_prompt = all_prompts[0]
            partial_text_prompt = all_prompts[2]

            print("Scene Prompt is ", scene_prompt)


            # Iterate all videos
            segmentation_store_info = {}
            all_view_ideal = True
            for view_name in camera_video_path_dict:

                # Exclude the Wrist Camera View to save compute
                # if view_name == "view_wrist1":
                #     continue
                print("We are processing view", view_name)
                
                # Fetch
                single_video_path = camera_video_path_dict[view_name]
                video_name = single_video_path.split('/')[-1].split('.')[0]

                print("video path we are processing is ", single_video_path)
                if not os.path.exists(single_video_path):
                    print("Cannot find", single_video_path)
                    # breakpoint()
                    continue


                # Read the Video by ffmpeg, not decod
                resolution = str(original_width) + "x" + str(original_height)
                video_stream, err = ffmpeg.input(
                                                    single_video_path
                                                ).output(
                                                    "pipe:", format = "rawvideo", pix_fmt = "rgb24", s = resolution, vsync = 'passthrough',
                                                ).run(
                                                    capture_stdout = True, capture_stderr = True
                                                )      # The resize is already included
                video_np = np.frombuffer(video_stream, np.uint8).reshape(-1, original_height, original_width, 3)
                frames_num, frames_height, frames_width, _ = video_np.shape



                # Prepare the store folder for each view
                parent_folder_path = os.path.dirname(single_video_path)
                assert(os.path.exists(parent_folder_path))
                segmentation_folder_path = os.path.join(parent_folder_path, write_name + "_" + video_name)
                if os.path.exists(segmentation_folder_path):
                    shutil.rmtree(segmentation_folder_path)
                os.makedirs(segmentation_folder_path)



                
                # While loop until the last feasible frame
                mask_store_info = []
                for frame_start_idx, prompt in partial_text_prompt:

                    # Read the start frame for all views 
                    print("Prompt we use is ", prompt)
                    print("We are processing frame idx of ", frame_start_idx)
                    frame = video_np[frame_start_idx]       # NOTE: this is already cropped video by valid duration
                


                    ###################################### Process the Panoptic Segmentation ######################################

                    panoptic_seg, segments_info, metadata, out_map = segment(frame, dataset, backbone, debug)        

                    ##################################################################################################################



                    # Iterate all the segment info that match the criteria
                    partial_mask_store_info = []
                    for segment_idx, segment_info in enumerate(segments_info):
                        
                        # Read the value
                        id_num = segment_info['id']         # This is the unique id number
                        category_id = segment_info['category_id']
                        text_name = metadata.stuff_classes[category_id]         # metadata.stuff_classes has All classes 
                        height_panoptic, width_panoptic = panoptic_seg.shape
                        

                        # Calculate the relative area and  Check if the area is too small or too big
                        mask = (panoptic_seg == id_num).cpu().numpy()
                        mask = np.uint8(np.repeat(mask[:, :, np.newaxis], 3, axis=2) * 255)
                        mask = cv2.resize(mask, (original_width, original_height))


                        # Must have the class type in pre-defined case
                        if not text_name in REFERENCE_OBJECT_CLASS:
                            print("This object type is not what we want:", text_name)
                            continue
                        

                        # Crop the ID to the smallest size that is possible
                        status = mask_to_bbox(mask)
                        if status is None:      # Sometimes, we cannot detect one there
                            print("Cannot detect any BBox")
                            continue
                        xmin, ymin, xmax, ymax = status
                        effective_mask = np.uint8(mask[ymin:ymax, xmin:xmax] / 255)
                        mask_height, mask_width, _ = effective_mask.shape



                        # Check if the mask is too small or too big
                        if mask_height <= obj_min_height or mask_width <= obj_min_width:
                            print("The object is too small for", text_name)
                            continue
                        
                        # Check if the object is too big (like a full desk); this is not ideal without segmentation, because a lot of unrelated contents will be included!
                        if mask_height >= obj_max_ratio_height * frames_height or mask_width >= obj_max_ratio_width * frames_width:
                            print("The objet is too big for", text_name)
                            continue

                        # Check if the image is not very dominant from the mask perspective
                        if np.sum(effective_mask == 0) >= 3 * max_black_factor * mask_height * mask_width:        # NOTE: Must multiply 3 for the number of channels in RGB
                            print("Too many black pixels for", text_name)
                            continue
                        


                        # Dilate the ID range to have a wider zone
                        # print("BBox before:", xmin, ymin, xmax, ymax)
                        bbox_width = xmax - xmin
                        bbox_height = ymax - ymin
                        width_enlarge = bbox_width * dilate_factor / 2
                        height_enlarge = bbox_height * dilate_factor / 2
                        ## Apply enlargement
                        xmin = int(max(0, xmin - width_enlarge))
                        ymin = int(max(0, ymin - height_enlarge))
                        xmax = int(min(frames_width, xmax + width_enlarge))
                        ymax = int(min(frames_height, ymax + height_enlarge))
                        # print("BBox after dilation:", xmin, ymin, xmax, ymax)



                        # Choice 1: Crop the ID as a whole with the background
                        # cropped_ID = frame[ymin:ymax, xmin:xmax]

                        # Choice 2: Merge the segmentation map
                        cropped_ID = np.uint8(mask[ymin:ymax, xmin:xmax] / 255) * frame[ymin:ymax, xmin:xmax]



                        # Save the ID image
                        ID_store_path = os.path.join(segmentation_folder_path, "ID_frame" + str(frame_start_idx) + "_obj" + str(segment_idx) + ".png")
                        cv2.imwrite(ID_store_path, cv2.cvtColor(cropped_ID, cv2.COLOR_BGR2RGB))


                        # Visualize (Comment Out Later)
                        # cv2.imwrite("VisImg_case" + str(row_idx) + "_" + view_name + "_segment" + str(segment_idx) + "_" + text_name + ".png", cv2.cvtColor(cropped_ID, cv2.COLOR_BGR2RGB))


                        # Store to the list
                        partial_mask_store_info.append((ID_store_path, text_name, (xmin, ymin, xmax, ymax)))
                        print("Success Case for ", text_name)


                    # Append to the full list
                    mask_store_info.append([frame_start_idx, partial_mask_store_info])


                # Append to the store folder
                segmentation_store_info[view_name] = mask_store_info  



            # Write to the lists
            info_lists.append(row + [ json.dumps(segmentation_store_info) ])
            print("We have finished instance ", row_idx)

            # Clean cache
            gc.collect()



        # Final Log update
        with open(store_file_path, 'a', newline='') as csvfile:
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


    # Basic Setting  
    input_csv_folder_path = "csv_files/Droid_RoboObj_Segmentation"                          # Input
    store_csv_folder_path = "csv_files/BridgeV2_RoboObj_Segmentation_panoptic"              # Output
    store_csv_column_name = "ID_PanopticSeg_Store_Path"         # Fixed
    write_name = "Obj_PanopticSeg"                              # sub folder store name



    # Visual ID Cropping Setting
    obj_min_height = 20                 # We do not want objects that are too small
    obj_min_width = 20
    obj_max_ratio_height = 0.8          # If either height or width of the object is 0.8X of the image height, it is too big, not an ideal ID
    obj_max_ratio_width = 0.7           # for Droid, we set 0.55; for Bridge & Fractal, we set 0.7
    max_black_factor = 0.6              # we use black pixels to filter ID images where most area is unrelated objects; for Droid, we set at 0.5; for Bridge & Fractal, we set at 0.6
    dilate_factor = 0.0
    




    # First, let us setup the modules
    setup_modules()


    # Prepare the folder
    if not os.path.exists(store_csv_folder_path):
        os.makedirs(store_csv_folder_path, exist_ok=True)


    # Process
    single_process(input_csv_folder_path, store_csv_folder_path, process_idx)


    print("Finished!")
