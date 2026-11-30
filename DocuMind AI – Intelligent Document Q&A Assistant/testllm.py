# import os
# from dotenv import load_dotenv
# from openai import OpenAI

# load_dotenv()

# api_key= os.getenv("HF_TOKEN")

# client= OpenAI(
#     base_url="https://router.huggingface.co/v1",
#     api_key=api_key,
# )

# completion=client.chat.completions.create(
#     model="meta-llama/Llama-3.3-70B-Instruct",
#     messages=[
#         {
#         "role":"user",
#         "content":"What is the capital of France?"
#         }
#     ]
# )

# print(completion.choices[0].message)

import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

api_key = os.getenv("HF_TOKEN")

# Initialize client
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=api_key,
)

print("Chatbot Started!")
print("Type 'exit' or 'quit' to stop.\n")

while True:
    # Get user input
    user_input = input("You: ")

    prompt = f"""
    You are a helpful assistant. Answer the following question:
    {user_input}

    Context:
    Faiss is vector database library for efficient similarity search and clustering of dense vectors. 
    It is written in C++ with bindings for Python, and it is designed to handle large datasets that 
    do not fit into RAM. Faiss provides several algorithms for nearest neighbor search, including exact and 
    approximate methods, and it supports GPU acceleration for faster computations. 
    It is widely used in machine learning applications, particularly 
    in natural language processing and computer vision, where it can be used to 
    find similar items or to cluster data points based on their vector representations.

    If the question is not related to the context, respond with "I don't know."

    """

    # Exit condition
    if user_input.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    try:
        # Send request to the model
        completion = client.chat.completions.create(
            model="meta-llama/Llama-3.3-70B-Instruct",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
        )

        # Print assistant response
        print("Assistant:", completion.choices[0].message.content)
        print()

    except Exception as e:
        print(f"Error:{e}")