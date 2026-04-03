'''
    Filter the score of each ID; This file specifically store the filtered ID in a new folder.
'''
import os, sys, shutil
import pickle



def find_filter_threshold(full_list, left_ratio, higher_better=True):

    # Sort from the lowest to the highest
    full_list = sorted(full_list)
    print("Min Max Score Range is", min(full_list), max(full_list))


    # Filter based on the value
    if higher_better:
        threshold_idx = -1 * int(len(full_list) * left_ratio)
    else:
        threshold_idx = int(len(full_list) * left_ratio)

    
    return float(full_list[threshold_idx])



def find_area_size_threshold(full_list, area_size_range):

    # Sort from the lowest to the highest
    full_list = sorted(full_list)
    bottom_ratio, top_ratio = area_size_range

    bottom_area_size = float(full_list[int(len(full_list) * bottom_ratio)])
    top_area_size = float(full_list[int(len(full_list) * top_ratio)])

    return bottom_area_size, top_area_size



if __name__ == "__main__":


    # Setting
    results_scoring_path = "results_scoring_Bridge.pkl"        # Input
    new_write_ID_path = "Visual_ID_Pool_Bridge_filter"        # Output for the filterred


    # Threshold Setting
    area_size_range = [0.05, 0.95]          # Left Range     
    clarity_score_left_ratio = 0.8          # Clarity Score left ratio;     this metric is higher better;      For Droid, we set 0.7; For Bridge, we set 0.8
    iqa_score_left_ratio = 0.8              # Image Quality Assessment left ratio;  this metric is higher better;   For Droid, we set 0.5; For Bridge, we set 0.8
    clip_score_left_ratio = 0.5             # Clip Score left ratio;    this metric is higher better;       For Droid, we set 0.4; For Bridge, we set 0.5           NOTE: Maybe this value is too low, keep more should be fine 


    # Prepare the folder 
    if os.path.exists(new_write_ID_path):
        shutil.rmtree(new_write_ID_path)
    os.makedirs(new_write_ID_path)


    # Read the pkl file
    with open(results_scoring_path, "rb") as f:
        results_scoring = pickle.load(f)    



    # Init
    all_area_sizes, all_clarity_scores, all_iqa_scores, all_clip_scores = [], [], [], []


    # Re-Organize the scoring list (it was list in list format)
    num_inputs = 0
    for results_scoring_chunk in results_scoring:
        for combo in results_scoring_chunk:     # Iterate chunk from the big chunk 

            # Fetch
            ID_img_path, class_type, height, width, clarity_score, iqa_score, clip_score = combo
            num_inputs += 1

            # Curate all scores
            all_area_sizes.append( height * width )
            all_clarity_scores.append(clarity_score)
            all_iqa_scores.append(iqa_score)
            all_clip_scores.append(clip_score)
    print("We have", num_inputs, "number of inputs\n")



    # Measure Area Size
    bottom_area_size, top_area_size = find_area_size_threshold(all_area_sizes, area_size_range)


    # Measure the threshold point
    clarity_score_threhold = find_filter_threshold(all_clarity_scores, clarity_score_left_ratio)
    print("Clarity score threshold is", clarity_score_threhold, "\n")

    iqa_score_threshold = find_filter_threshold(all_iqa_scores, iqa_score_left_ratio)
    print("IQA score threshold is", iqa_score_threshold, "\n")

    clip_score_threshold = find_filter_threshold(all_clip_scores, clip_score_left_ratio)
    print("Clip score threshold is", clip_score_threshold, "\n")
    



    # Read Once Again and filter based on the threshold measured
    valid_resulsts = []
    for results_scoring_chunk in results_scoring:       
        for combo in results_scoring_chunk:     # Iterate chunk from the big chunk 

            # Fetch
            ID_img_path, class_type, height, width, clarity_score, iqa_score, clip_score = combo
            

            # Check Area Size
            area_size = height * width
            if area_size < bottom_area_size or area_size > top_area_size:
                continue

            # Check others
            if clarity_score < clarity_score_threhold or iqa_score < iqa_score_threshold or clip_score < clip_score_threshold:
                continue
            

            # Save filterred ID to the new path
            original_ID_path = combo[0]
            sub_folder_path = os.path.join(new_write_ID_path, original_ID_path.split('/')[-2])
            os.makedirs(sub_folder_path, exist_ok = True)       # Make Class Type SubFolder dir if needed
            new_ID_path = os.path.join(sub_folder_path, original_ID_path.split('/')[-1])
            shutil.copyfile(original_ID_path, new_ID_path)
            combo[0] = new_ID_path

            valid_resulsts.append(combo)
    print("We have", len(valid_resulsts), "number of valid results, across", num_inputs, "number of inputs")



    print("Finished!")

   

