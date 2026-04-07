from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import json, uuid, random, os

app = FastAPI(title='Personal Social Memory Agent', version='1.0.0')
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'sample_data.json')

class StepRequest(BaseModel):
    episode_id: str
    answer: str

episodes = {}

with open(DATA_PATH) as f:
    DATA = json.load(f)

def generate_task():
    category = random.choice(['posts', 'threads', 'chats'])
    items = DATA.get(category, [])
    if not items: return "No data available", "N/A"
    item = random.choice(items)
    if category == 'posts':
        return f"Who posted: '{item['caption']}'?", item['username']
    elif category == 'threads':
        return f"What did {item['username']} say about their reading?", item['content']
    else:
        msg = item['messages'][0]
        return f"What time is dinner in {item['chat_name']}?", msg['message']

@app.post('/reset')
def reset():
    ep_id = str(uuid.uuid4())
    obs, ans = generate_task()
    episodes[ep_id] = {'observation': obs, 'correct_answer': ans, 'done': False}
    return {'episode_id': ep_id, 'observation': obs}

@app.post('/step')
def step(req: StepRequest):
    if req.episode_id not in episodes: raise HTTPException(status_code=404)
    ep = episodes[req.episode_id]
    reward = 1.0 if req.answer.lower() in ep['correct_answer'].lower() else 0.0
    ep['done'] = True
    return {'episode_id': req.episode_id, 'reward': reward, 'done': True, 'correct_answer': ep['correct_answer']}

@app.get('/state')
def state(episode_id: Optional[str] = None):
    if episode_id: return episodes.get(episode_id, {})
    return {'total_episodes': len(episodes), 'episodes': episodes}

@app.get('/')
def root(): return {'Status': 'Active'}