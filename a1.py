import requests 
from config import HF_API_KEY

MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"

headers = {
    "Authorization": f"Bearer {HF_API_KEY}"
}

def caption_single_image():
    image_source = "test.jpg"
    try:
        with open(image_source, "rb") as image_file:
            image_bytes = image_file.read()
    except Exception as e:
        print(f"Error reading {image_source}: {e}")
        return
    response = requests.post(API_URL, headers=headers, data=image_bytes)
    if response.status_code != 200:
        print(f"HTTP Error: {response.status_code}")
        print(f"Response content: {response.text}")
        return
    try:
        result = response.json()
    except Exception as e:
        print(f"Error decoding JSON: {e}")
        print(f"Response content: {response.text}")
        return
    if isinstance(result, dict) and "error" in result:
        print(f"Error from API: {result['error']}")
        return
    if isinstance(result, list) and len(result) > 0:
        caption = result[0].get("generated_text", "No caption found.")
    else:
        caption = "No caption found."
    print(f"Image: {image_source}")
    print(f"Caption: {caption}")

def main():
    caption_single_image()

if __name__ == "__main__":
    main()
