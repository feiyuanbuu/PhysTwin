import glob
import os
import json

# 多个case训练
base_path = "./data/different_types"
# dir_names = glob.glob(f"{base_path}/*")
# for dir_name in dir_names:
#     case_name = dir_name.split("/")[-1]
    
#     # Read the train test split
#     with open(f"{base_path}/{case_name}/split.json", "r") as f:
#         split = json.load(f)

#     train_frame = split["train"][1]

#     os.system(
#         f"python optimize_cma.py --base_path {base_path} --case_name {case_name} --train_frame {train_frame}"
#     )


# 单个case训练
case_name = "double_lift_cloth_3"
with open(f"{base_path}/{case_name}/split.json", "r") as f:
    split = json.load(f)

train_frame = split["train"][1]

os.system(
        f"python optimize_cma.py --base_path {base_path} --case_name {case_name} --train_frame {train_frame}"
    )
