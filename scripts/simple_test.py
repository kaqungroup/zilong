import json
import time
import openai

try:
    client = openai.OpenAI(base_url="http://localhost:8080/v1", api_key="sk-1234")

    # Auto-detect the model
    models_list = client.models.list()
    if not models_list.data:
        raise ValueError("No available model was found")
    
    model_id = models_list.data[0].id
    print(f"Auto-detected model: {model_id}")

    messages = [
        {"role": "user", "content": "Hello! Please introduce yourself briefly."},
    ]

    start_time = time.time()
    completion = client.chat.completions.create(
        model=model_id,
        messages=messages,
        temperature=0.7,
    )
    full_response_json = completion.model_dump()
    print("Request completed in {:.2f} seconds".format(time.time() - start_time))
    print(json.dumps(full_response_json, ensure_ascii=False, indent=2))

except openai.APIConnectionError as e:
    print("Connection error: unable to reach the service.")
    print(
        "Make sure `llama-server` is running and that `base_url` is configured correctly."
    )
    print(f"Detailed error: {e.__cause__}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
