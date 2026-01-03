import glob
import os
import json

# # 多个case训练
base_path = "./data/different_types"
# dir_names = glob.glob(f"experiments/*")
# for dir_name in dir_names:
#     case_name = dir_name.split("/")[-1]

#     os.system(
#         f"python inference_warp.py --base_path {base_path} --case_name {case_name}"
#     )

# 单个case训练
case_name = "double_lift_cloth_3"
os.system(
        f"python inference_warp.py --base_path {base_path} --case_name {case_name}"
    )