'''
    Collect all Visual Identity Images after panoptic segmentation. 
    Collect all to one folder.
'''
import os, sys, shutil
import csv
import json
import pickle
import ffmpeg
import cv2
import numpy as np
from multiprocessing import Pool, Manager, cpu_count



def process_single_csv(args):

    # Prepare
    sub_csv_file_path, store_ID_folder_path = args
    correspond_info_local = {}
    ID_idx_local = 0


    # Iterate all sub csv
    with open(sub_csv_file_path) as file_obj:
        reader_obj = csv.reader(file_obj)

        for idx, row in enumerate(reader_obj):

            if idx == 0:        # header
                elements = {key: i for i, key in enumerate(row)}
                continue

            instance_path = row[elements["instance_path"]]
            original_height = int(row[elements["height"]])
            original_width = int(row[elements["width"]])
            camera_video_path_dict = json.loads(row[elements["camera_video_path_dict"]])
            ID_PanopticSeg_Store_Path_dict = json.loads(row[elements["ID_PanopticSeg_Store_Path"]])
            instance_name = instance_path.split('/')[-1]

            for view_name in ID_PanopticSeg_Store_Path_dict:

                for (frame_idx, ID_PanopticSeg_Store_Path_list) in ID_PanopticSeg_Store_Path_dict[view_name]:
                    if len(ID_PanopticSeg_Store_Path_list) == 0:
                        continue


                    for (ID_img_path, type_name, bbox_info) in ID_PanopticSeg_Store_Path_list:
                        
                        if not os.path.exists(ID_img_path):
                            print("[WARN] Missing ID image:", ID_img_path)
                            continue


                        # Prepare the store the sub folder
                        store_ID_sub_folder_path = os.path.join(store_ID_folder_path, type_name)
                        if not os.path.exists(store_ID_sub_folder_path):
                            os.makedirs(store_ID_sub_folder_path)

                        
                        # Prepare the store name
                        ID_store_path = os.path.join(
                                                        store_ID_sub_folder_path,
                                                        f"ID_{os.getpid()}_{ID_idx_local}_{instance_name}_{view_name}_{frame_idx}.png"
                                                    )
                        if os.path.exists(ID_store_path):
                            print("Must be unique ID path name. There might be a bug!")
                        

                        # Copy
                        shutil.copyfile(ID_img_path, ID_store_path)
                        print("Copy ID path to", ID_store_path)
                        

                        # Update
                        ID_idx_local += 1

    return



if __name__ == "__main__":

    # Setting
    full_csv_folder_paths = [
                                "csv_files/BridgeV1_RoboObj_Segmentation_panoptic",
                                "csv_files/BridgeV2_RoboObj_Segmentation_panoptic",
                            ]           # Inputs
    store_ID_folder_path = "Visual_ID_Pool_Bridge"          # Output
    multi_process_num = 8            


    # Prepare folder
    if os.path.exists(store_ID_folder_path):
        shutil.rmtree(store_ID_folder_path)
    os.makedirs(store_ID_folder_path)


    # Collect all csv inside
    all_csvs = []
    for folder in full_csv_folder_paths:
        for f in os.listdir(folder):
            if f.endswith(".csv"):
                all_csvs.append((os.path.join(folder, f), store_ID_folder_path))
    print(f"[INFO] Found {len(all_csvs)} CSV files. Using {multi_process_num} cores.")


    # Multi-Process starts
    with Pool(processes=min(multi_process_num, len(all_csvs))) as pool:
        results = pool.map(process_single_csv, all_csvs)
    # process_single_csv(all_csvs[0])   # Single Process to Debug


    print("Finished!")
