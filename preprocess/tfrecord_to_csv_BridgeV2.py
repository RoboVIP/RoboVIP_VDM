
import os, sys, shutil
import cv2
import time
import numpy as np
import imageio
import pickle
import csv
import json
import copy
import tensorflow as tf
import tensorflow_datasets as tfds

# Import files from the local fodler
root_path = os.path.abspath('.')
sys.path.append(root_path)
from preprocess.utils import dataset_to_path, clean_task_instruction, euler_to_quaternion, euler_to_rotation_matrix, rotation_matrix_to_ortho6d




if __name__ == "__main__":


    # Setting
    DATASET_DIR = 'manipulation_data/oxe'     # No need to write bridge here, the dataset_name will be combined with bridge later on
    DATASET_NAME = 'bridge_v2'
    store_data_folder_path = "manipulation_data/BridgeV2"       # Output (Transform to explicit data structure we want)
    store_csv_folder_path = "csv_files/Bridge_V2_raw"           # Output (Store CSV path)


    # Other Setting
    title_conent = ["ID", "instance_path", "camera_video_path_dict", "provided_text"]
    store_freq = 100


    # Prepare folder
    if os.path.exists(store_data_folder_path):
        shutil.rmtree(store_data_folder_path)
    os.makedirs(store_data_folder_path)
    if os.path.exists(store_csv_folder_path):
        shutil.rmtree(store_csv_folder_path)
    os.makedirs(store_csv_folder_path)
    sub_csv_path = os.path.join(store_csv_folder_path, "sub0.csv")  # Only consider one csv for now



    # Load the dataset
    dataset = tfds.builder_from_directory(
                                            builder_dir = os.path.join(DATASET_DIR, DATASET_NAME)
                                        )
    dataset = dataset.as_dataset(split='all')



    # Inspect the dataset
    start_time = time.time()
    info_lists = [title_conent]
    instance_idx = 0
    for video_idx, episode in enumerate(dataset):

        # Prepare the folder path
        store_folder_path = os.path.join(store_data_folder_path, "instance"+str(instance_idx))
        if os.path.exists(store_folder_path):
            shutil.rmtree(store_folder_path)
        os.makedirs(store_folder_path)

        # This should be one video
        video_gt_view1, video_gt_view2, video_gt_view3 = [], [], []
        meta_info = []      # This is a list with all dicts
        for frame_idx, step in enumerate(episode['steps']):

            # Extract the text prompt
            if frame_idx == 0:
                provided_text = str(step["language_instruction"].numpy().decode('UTF-8'))

            # Process View 1
            frame = np.uint8(step["observation"]["image_0"])
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_gt_view1.append(frame)

            # Process View 2
            frame = np.uint8(step["observation"]["image_1"])
            if np.mean(frame) >= 1:     # NOTE: 一些view是全黑的，这种要filter掉
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_gt_view2.append(frame)

            # Process View 3
            if np.mean(frame) >= 1:     # NOTE: 一些view是全黑的，这种要filter掉
                frame = np.uint8(step["observation"]["image_2"])
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_gt_view3.append(frame)


            # Deep Copy and delete vision information 
            meta_per_frame = copy.deepcopy(step)
            del meta_per_frame['observation']
            del meta_per_frame["language_embedding"]
            meta_info.append(meta_per_frame)
        

        # Init Camera Dict
        camera_video_path_dict = {}


        # Save the video for main View 1
        video_gt_np = np.asarray(video_gt_view1)
        video_view1_path = os.path.join(store_folder_path, "view_main1.mp4")
        camera_video_path_dict["view_main1"] = video_view1_path 
        imageio.mimsave(video_view1_path, video_gt_np, fps=5)


        # Save the video for main View 2
        if len(video_gt_view2) == len(video_gt_view1):
            video_gt_np = np.asarray(video_gt_view2)
            video_view2_path = os.path.join(store_folder_path, "view_main2.mp4")
            camera_video_path_dict["view_main2"] = video_view2_path 
            imageio.mimsave(video_view2_path, video_gt_np, fps=5)


        # Save the video for main View 3
        if len(video_gt_view3) == len(video_gt_view1):
            video_gt_np = np.asarray(video_gt_view3)
            video_view3_path = os.path.join(store_folder_path, "view_main3.mp4")
            camera_video_path_dict["view_main3"] = video_view3_path 
            imageio.mimsave(video_view3_path, video_gt_np, fps=5)


        # Store the meta data files
        meta_data_json_path = os.path.join(store_folder_path, "meta_info.pkl")
        with open(meta_data_json_path, 'wb') as file:
            pickle.dump(meta_info, file)
        

        # Store the csv
        info_lists.append([video_idx, store_folder_path, json.dumps(camera_video_path_dict), provided_text])
        print("Finished ", video_idx)
        instance_idx += 1


        # Log update (The update will be quite random for this file, because we may skip earlier on)
        if video_idx % store_freq == 0:
            
            print("We have processed ", float(video_idx/1000), "K video")
            print("The number of valid videos we found in this iter is ", len(info_lists))
            full_time_spent = int(time.time() - start_time)
            print("Time spent is %d min %d s" %(full_time_spent//60, full_time_spent%60))

            # Store the csv
            with open(sub_csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerows(info_lists)

            # Restart the info_lists
            info_lists = []    


    print("All Finished!")

    # Save the remaining csv path
    with open(sub_csv_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(info_lists)
