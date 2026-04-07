import os, requests, time
from huggingface_hub import InferenceClient

HF_TOKEN = os.environ.get('HF_TOKEN', '')
URL = os.environ.get('HF_SPACE_URL', 'http://localhost:7860')

def run_inference():
    res = requests.post(f'{URL}/reset').json()
    ep_id, obs = res['episode_id'], res['observation']
    print(f'Task: {obs}')
    # Simple Mock Inference / LLM call here
    answer = "alice_gram" if "posted" in obs else "7 PM"
    step_res = requests.post(f'{URL}/step', json={'episode_id': ep_id, 'answer': answer}).json()
    print(f'Reward: {step_res["reward"]} | Correct: {step_res["correct_answer"]}')

if __name__ == '__main__':
    for _ in range(int(os.environ.get('NUM_EPISODES', 3))):
        run_inference()