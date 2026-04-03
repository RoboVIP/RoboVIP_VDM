'''
    Scoring the image level quality of the ID images.
'''

import os, sys, shutil
import numpy as np
import torch
import pickle
import time
import clip
import random
import pyiqa
import cv2
from PIL import Image
import multiprocessing as mp
from multiprocessing import Pool, cpu_count
mp.set_start_method("spawn", force=True)    # Must Do for the Multi-Process Setting


# Import files from the local folder
root_path = os.path.abspath('.')
sys.path.append(root_path)



def split_list(lst, n):
    """Split list `lst` into `n` roughly equal chunks."""
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]



def evaluate_clip_score(clip_model, clip_preprocess, image_path, label, device):

    # Preprocess
    image = clip_preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    # Form Clip Prompt
    text = clip.tokenize([f"a photo of a {label}"]).to(device)          

    # 2.3 计算相似度
    with torch.no_grad():
        image_features = clip_model.encode_image(image)
        text_features  = clip_model.encode_text(text)

    # 2.4 归一化 + cosine similarity
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features  /= text_features.norm(dim=-1, keepdim=True)

    similarity = (image_features @ text_features.T).item()
    return similarity  # [-1,1]之间，越接近1说明越匹配



@torch.no_grad()
def single_process(args):


    # Init
    gpu_idx, chunks = args
    store_freq = 1000
    device = "cuda:"+str(gpu_idx)


    # Load the model
    print("Start Loading the Model...")
    iqa_metric = pyiqa.create_metric('clipiqa+', device = device)     # For Image Quality Assessment
    # aesthetic_metric = pyiqa.create_metric('nima', device="cpu")       # For Aesthetic Assessment
    clip_model, clip_preprocess = clip.load("ViT-B/32", device = device)        # For Clip Image-Text Similarity Filter          NOTE: I believe that there is better than 2021 Clip, we recommend you to explore and choose a better one.
    print("Finish Init the Model")


    # Iterate all instance in each chunk
    print("We will process", len(chunks), "number of cases!")
    results = []
    start_time = time.time()
    for process_idx, combo in enumerate(chunks):

        # Update Log
        if process_idx != 0 and process_idx % store_freq == 0:    # Store and update the log

            print("We have processed", process_idx / 1000, "K videos")
            print("The number of valid cases we found for now is", len(results))
            full_time_spent = int(time.time() - start_time)
            print("Time spent is %d min %d s" %(full_time_spent//60, full_time_spent%60))


        try:

            # Fetch Data
            ID_img_path, class_type, min_border_len, max_border_len = combo



            # Read the image and resolution Check
            ID_img = cv2.imread(ID_img_path)
            height, width, _ = ID_img.shape
            # Check if it is too small
            if height < min_border_len or width < min_border_len:
                print("The ID img is too small", height, width)
                continue
            # Check if it is too small (like including table or else)
            if height > max_border_len or width > max_border_len:
                print("The ID img is too big", height, width)
                continue


            # Clarity Score
            grayscale_img = cv2.imread(ID_img_path, cv2.IMREAD_GRAYSCALE)
            clarity_score = cv2.Laplacian(grayscale_img, cv2.CV_64F).var()        # Higher Better


            # Image Quality Assessment  
            iqa_score = float(iqa_metric(ID_img_path).detach().cpu().numpy()[0][0])         # Higher Better


            # Clip Model Assessment (evaluate if the model looks complete)
            clip_score = evaluate_clip_score(clip_model, clip_preprocess, ID_img_path, class_type, device)          # Higher Better


            # Updates for success case
            results.append([ID_img_path, class_type, height, width, clarity_score, iqa_score, clip_score])     # Append the key and appended dict for each cas


        except Exception as e:
            print(f"[Error] Failed with the error: {e}")
            continue

    
    # Return
    print("Finished with", len(results), "number of cases that are valid!")
    return results




if __name__ == "__main__":


    # Fundamental Setting
    ID_folder_path = "Visual_ID_Pool_Bridge"        # Input
    evaluation_results_store_path = "results_scoring_Bridge.pkl"      # Output (Meta Data Collections)
    num_workers = 1             # Corresponds to the number of GPU available (Auto Mutli-GPU)
    min_border_len = 35         # The sum of width and height of ID images must be bigger than this; For Droid, we use 70; For Bridge, we use 35
    max_border_len = 384        # Either the ID images cannot be too big;  NOTE: these are empirical setting, feel free to edit


    # Read all ID path with their class type info stored
    print("Start Curating all ID cases!")
    process_instances = []
    for class_type in os.listdir(ID_folder_path):
        
        # Iterate each subfolder of one class type
        sub_ID_folder_path = os.path.join(ID_folder_path, class_type)
        for ID_img_name in os.listdir(sub_ID_folder_path):
            
            # Fetch ID img path
            ID_img_path = os.path.join(sub_ID_folder_path, ID_img_name)

            # Append to the process list
            process_instances.append((ID_img_path, class_type, min_border_len, max_border_len))
    print("Total nubmer of parallel process has", len(process_instances))



    # Split the long list based on the Number of Workers
    random.shuffle(process_instances)
    chunks = split_list(process_instances, num_workers)     


    # Append GPU idx
    for chunk_idx in range(len(chunks)):
        chunks[chunk_idx] = [chunk_idx, chunks[chunk_idx]]



    # Call Multi Process
    print("Start encoding all as DINO features (multi-process)...")
    all_results = []
    with Pool(processes=num_workers) as pool:
        single_chunk_result = list(pool.imap_unordered(
                                                        single_process,
                                                        chunks,         # Info combo
                                                    ))
        all_results.extend(single_chunk_result)         # Merge to one list
    print("The total valid length is", len(all_results))



    
    # Prepare the folder
    if os.path.exists(evaluation_results_store_path):
        os.remove(evaluation_results_store_path)



    # Store the meta info pkl
    with open(evaluation_results_store_path, "wb") as f:
        pickle.dump(all_results, f)




    print("All Finished!")
