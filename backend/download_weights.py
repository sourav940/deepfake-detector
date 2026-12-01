from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="dkarageo/sidbench",
    filename="cnndetect/blur_jpg_prob0.5.pth",
    local_dir="weights"
)
print(f"Downloaded to: {path}")