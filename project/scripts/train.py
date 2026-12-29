import torch
import encode
from model import make_batch, Model
import env
import random
import config
import math

class ReplayBuffer():
    def __init__(self, capacity):
        self.capacity = capacity
        self.storage = [None] * capacity
        self.stored = 0
        self.head = 0

    def push(self, state, action, reward, next_state, terminated, discount):
        if self.head == self.capacity:
            self.head = 0
        self.storage[self.head] = ([state, action, reward, next_state, terminated, discount])
        self.head += 1
        if self.stored != self.capacity:
            self.stored += 1

    def sample(self, batch_size):
        indices = random.sample(range(self.stored), k=batch_size)
        state, action, reward, next_state, terminated, discount = [], [], [], [], [], []

        for transition in [self.storage[i] for i in indices]:
            state.append(transition[0])
            action.append(transition[1])
            reward.append(float(transition[2]))
            next_state.append(transition[3])
            terminated.append(transition[4])
            discount.append(transition[5])

        return (state, action, reward, next_state, terminated, discount)
        
    def __len__(self):
        return self.stored 

def break_tie(q_values):
    q_list = q_values[0].tolist()
    best = max(q_list)

    tied = []
    for i in range(len(q_list)):
        if q_list[i] == best:
            tied.append(i)

    return random.choice(tied)

def choose_action(encoded_board, actions_list, epsilon, model):
    if random.random() < epsilon:
        kinds = set([action['kind'] for action in actions_list])
        kind = random.choice(sorted(kinds))

        same_kind_actions = [action for action in actions_list if action['kind'] == kind]
        chosen_action = random.choice(same_kind_actions)

        a = actions_list.index(chosen_action)

        return a

    with torch.no_grad():   
        batch = make_batch([encoded_board])
        q_list = model(*batch)
        a = break_tie(q_list)

    return a





