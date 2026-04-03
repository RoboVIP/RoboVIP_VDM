'''
    This file is prepared for copying folders of folders dataset of Droid to the target location
'''

import os, sys, shutil
import json
import cv2
import csv
import time


if __name__ == "__main__":


    # Setting
    input_folder = "manipulation_data/droid_dataset/1.0.1"          # Input
    output_folder = "manipulation_data/Droid_HD"                    # Output (video path)
    store_csv_folder_path = "csv_files/Droid_HD_raw"                # Output (csv file path)
    store_freq = 100
    remove_while_downloading = False
    

    # Prepare the folder
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder)

    if os.path.exists(store_csv_folder_path):
        os.system("rm -rf " + store_csv_folder_path)
    os.makedirs(store_csv_folder_path)
    

    # Only consider one csv for now
    sub_csv_path = os.path.join(store_csv_folder_path, "sub0.csv")  



    # Mark the first row of the table
    info_lists = [["ID", "instance_path", "camera_video_path_dict"]]    



    # Iterate each lab name
    store_idx = 0
    start_time = time.time()
    for lab_name in sorted(os.listdir(input_folder)):       
        sub_folder_path_lab = os.path.join(input_folder, lab_name)
        if not os.path.isdir(sub_folder_path_lab):
            print("We cannot find folder", sub_folder_path_lab)
            continue


        # Iterate the success status, only has success/fail
        for status in os.listdir(sub_folder_path_lab):
            sub_folder_path_lab_status = os.path.join(sub_folder_path_lab, status)
            if not os.path.isdir(sub_folder_path_lab_status):
                print("We cannot find folder", sub_folder_path_lab_status)
                continue


            # Iterate each date sequence
            for date_seq in sorted(os.listdir(sub_folder_path_lab_status)):
                sub_folder_path_lab_status_date = os.path.join(sub_folder_path_lab_status, date_seq)
                if not os.path.isdir(sub_folder_path_lab_status_date):
                    print("We cannot find folder", sub_folder_path_lab_status_date)
                    continue


                # Iterate each specific time
                for specific_time in sorted(os.listdir(sub_folder_path_lab_status_date)):
                    sub_folder_path_lab_status_date_time = os.path.join(sub_folder_path_lab_status_date, specific_time)
                    if not os.path.isdir(sub_folder_path_lab_status_date_time):
                        print("We cannot find folder", sub_folder_path_lab_status_date_time)
                        continue


                    ################### Upon this point, we find the smallest unit of one instrance of video to save ######################

                    # Prepare the store folder
                    store_folder = os.path.join(output_folder, "instance" + str(store_idx))
                    if os.path.exists(store_folder):
                        shutil.rmtree(store_folder)
                    os.makedirs(store_folder)



                    # Find the metadata file (json)
                    metadata_file_name = None
                    for file_name in os.listdir(sub_folder_path_lab_status_date_time):
                        if file_name.find("metadata") != - 1:
                            metadata_file_name = file_name
                    if metadata_file_name is None:
                        print("We cannot find metadata file!")
                        continue

                    # Read the metadata
                    metadata_file_path = os.path.join(sub_folder_path_lab_status_date_time, metadata_file_name)
                    with open(metadata_file_path, 'r') as file:
                        metadata = json.load(file)


                    # Copy the metadata file to the target location with indent
                    with open(os.path.join(store_folder, "metadata.json"), "w") as f:
                        json.dump(metadata, f, indent=4)


                    # Copy Trjectory
                    trajectory_path = os.path.join(sub_folder_path_lab_status_date_time, "trajectory.h5")
                    if not os.path.exists(trajectory_path):
                        print("We cannot find", trajectory_path)
                        continue
                    shutil.copyfile(trajectory_path, os.path.join(store_folder, "trajectory.h5"))

                    

                    # Check if provided text exists
                    if "current_task" in metadata:
                        provided_text = metadata["current_task"]
                    


                    # Prepare each camera view: main_view1, main_view2, wrist_view1
                    camera_video_path_dict = {}
                    view_names = ["ext1_cam_serial", "ext2_cam_serial", "wrist_cam_serial"]
                    corresponding_names = ["view_main1", "view_main2", "view_wrist1"]

                    all_ideal = True
                    for view_idx, view_name in enumerate(view_names):
                        corresponding_name = corresponding_names[view_idx]
                        
                        # Check if this name exists
                        if view_name not in metadata:
                            all_ideal = False
                            print("Cannot find the key in metadata:", view_name)
                            break
                        
                        # Copy 
                        source_view_path = os.path.join(sub_folder_path_lab_status_date_time, "recordings", "MP4", metadata[view_name] + ".mp4")
                        if not os.path.exists(source_view_path):
                            all_ideal = False
                            print("Cannot find the camera view video of:", source_view_path)
                            break
                        store_view_path = os.path.join(store_folder, corresponding_name + ".mp4")
                        shutil.copyfile(source_view_path, store_view_path)

                        # Write
                        camera_video_path_dict[corresponding_name] = store_view_path

                    # CHeck if all ideals, else jumpt this one
                    if not all_ideal:
                        continue


                    
                    # Add to the store info
                    info_lists.append([store_idx, store_folder, json.dumps(camera_video_path_dict)])
                    

                    # Update
                    print("We finished instance ", store_idx)
                    store_idx += 1 


                    # Remove Folders While Downloading to save the storage
                    if remove_while_downloading:
                        shutil.rmtree(sub_folder_path_lab_status_date_time)


                    # Log update (The update will be quite random for this file, because we may skip earlier on)
                    if store_idx % store_freq == 0:
                        
                        print("We have processed ", float(store_idx/1000), "K video")
                        print("The number of valid videos we found in this iter is ", len(info_lists))
                        full_time_spent = int(time.time() - start_time)
                        print("Time spent is %d min %d s" %(full_time_spent//60, full_time_spent%60))

                        # Store the csv
                        with open(sub_csv_path, 'a', newline='') as csvfile:
                            writer = csv.writer(csvfile)
                            writer.writerows(info_lists)

                        # Restart the info_lists
                        info_lists = []  


    
    # Save the remaining csv path
    with open(sub_csv_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(info_lists)