import sys
from huggingface_hub import snapshot_download
p = snapshot_download("xiannovoa/poultry-weight-dataset", repo_type="dataset", local_dir=sys.argv[1], max_workers=2)
print(p)
