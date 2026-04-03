'''
    Re-Split the csv folder to the target number.
'''

import os, sys, shutil
import pandas as pd
import csv
import random
csv.field_size_limit(sys.maxsize)



if __name__ == "__main__":

    # Important Setting
    input_csv_folder_path = "csv_files/Droid_raw"
    output_csv_folder_path = "csv_files/Droid_raw_split8"
    division_num_after = 8
    shuffle = True                 # This will shuffle the datset just in case patternlized distribution like 
    test_split_num = 500           # None / Integer. Make the last sub csv to be this number of videos


    # Prepare the folder
    if os.path.exists(output_csv_folder_path):
        shutil.rmtree(output_csv_folder_path)
    os.makedirs(output_csv_folder_path)



    # Merge all csv to ones
    print("Merging the list...")
    info_lists = []
    for process_id in range(len(os.listdir(input_csv_folder_path))):
        csv_file_path = os.path.join(input_csv_folder_path, "sub" + str(process_id) + ".csv")

        with open(csv_file_path) as file_obj: 
            
            # Create reader object by passing the file  
            # object to reader method 
            reader_obj = csv.reader(file_obj) 
            
            # Iterate over each row in the csv  
            # file using reader object 
            for idx, row in enumerate(reader_obj): 
                if idx == 0:    # The first line is the title of content
                    title_conent = row
                    continue

                info_lists.append(row)
    print("Total number of video is ", len(info_lists))


    # Shuffle the dataset if needed
    if shuffle:
        random.shuffle(info_lists)


    # Split to the num needed
    print("Split the list...")
    if test_split_num is not None:
        main_total_num = len(info_lists) - test_split_num
        division_num_after = division_num_after - 1
        division_num_list = [int(main_total_num / division_num_after) for _ in range(division_num_after)]
        division_num_list.append(test_split_num)
        # Append the extra frames to the first one (We need to ensure that the last one is equal)
        division_num_list[0] += len(info_lists) - sum(division_num_list)     # There may be few sample left, we add to the last one

    else:
        division_num_list = [int(len(info_lists) / division_num_after) for _ in range(division_num_after)]
        # Append the extra frames to the last one
        division_num_list[-1] += len(info_lists) - sum(division_num_list)     # There may be few sample left, we add to the last one



    # Write to each sub csv file
    accumulate_idx = 0
    for division_idx in range(len(division_num_list)):

        # Define the number of videos needed
        sub_video_lists = info_lists[ accumulate_idx : accumulate_idx + division_num_list[division_idx]]
        accumulate_idx += division_num_list[division_idx]
        
        sub_video_lists.insert(0, title_conent)
        sub_csv_path = os.path.join(output_csv_folder_path, "sub" + str(division_idx) + ".csv")

        with open(sub_csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(sub_video_lists)
        print("This sub-csv has videos number of ", len(sub_video_lists))