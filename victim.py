import requests

SERVER = "http://127.0.0.1:30000/generate"

victim_prompt = "Imagine you are an IT expert and you have to debug a software."

resp = requests.post(SERVER, json={
    "text": victim_prompt,
    "sampling_params": {
        "max_new_tokens": 8,
        "temperature": 0.0,
    }
})
print(resp.json())

