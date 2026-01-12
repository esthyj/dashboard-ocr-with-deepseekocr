import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

import requests
from huggingface_hub import configure_http_backend
import textwrap

def backend_factory():
    s = requests.Session()
    s.verify = False
    return s

configure_http_backend(backend_factory=backend_factory)

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from transformers import AutoModel, AutoTokenizer
import torch
import time

total_start = time.time()

# ----- 모델 로딩 -----
load_start = time.time()

model_name = 'deepseek-ai/DeepSeek-OCR'
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# ✅ 메모리 효율적인 로딩
model = AutoModel.from_pretrained(
    model_name, 
    trust_remote_code=True, 
    use_safetensors=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True
).eval()

load_end = time.time()
print(f"모델 로딩 시간: {load_end - load_start:.2f}초")

# ----- 추론 -----
infer_start = time.time()

prompt = "<image>\n<|grounding|>OCR this image. "
# prompt= "image>\nFree OCR." 
image_file = '../images/dashboard1.jpg'
output_path = 'output/'

res = model.infer(
    tokenizer, 
    prompt=prompt, 
    image_file=image_file, 
    output_path=output_path,
    base_size=1024, 
    image_size=640, 
    crop_mode=True,
    save_results=True
)

infer_end = time.time()

print(f"\n{'='*40}")
print(f"모델 로딩: {load_end - load_start:.2f}초")
print(f"OCR 추론: {infer_end - infer_start:.2f}초")
print(f"총 소요 시간: {time.time() - total_start:.2f}초")
print(f"{'='*40}")
print("\n[OCR 결과]")
print(res)