import google.generativeai as genai
import os

API_KEY = "AIzaSyBAENsnESb6AgSn8P2mq8lEdt9CrHoe76Y"
genai.configure(api_key=API_KEY)

try:
    print("Listing available models:")
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)
except Exception as e:
    print(f"Error: {e}")
