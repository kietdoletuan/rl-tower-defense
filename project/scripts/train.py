import torch
from encode import encode
from model import make_batch, Model
import env
import random
import config
import bridge
import time
import saving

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

def choose_action(encoded_board, actions_list, epsilon, online):
    if random.random() < epsilon:
        kinds = set([action['kind'] for action in actions_list])
        kind = random.choice(sorted(kinds))

        same_kind_actions = [action for action in actions_list if action['kind'] == kind]
        chosen_action = random.choice(same_kind_actions)

        a = actions_list.index(chosen_action)

        return a

    with torch.no_grad():   
        batch = make_batch([encoded_board])
        q_list = online(*batch)
        a = break_tie(q_list)

    return a

def remove_action(encoded_board, actions_list, index):

    actions_list.pop(index)
    encoded_board[3].pop(index)

def update(online, target, optimizer, criterion, samples):

    states, actions, rewards, next_states, terminateds, discounts = samples

    states = make_batch(states)
    next_states = make_batch(next_states)
    actions = torch.tensor(actions)
    rewards = torch.tensor(rewards)
    terminateds = torch.tensor(terminateds, dtype=torch.float32)
    discounts = torch.tensor(discounts)

    with torch.no_grad():
        online_next_qs = online(*next_states)
        best_next_actions = torch.argmax(online_next_qs, dim=-1)
            
        target_q_out = target(*next_states)
        target_q = torch.gather(target_q_out, dim=1, index=best_next_actions.unsqueeze(1)).squeeze(1)
        y = rewards + discounts * (1 - terminateds) * target_q

    online_q_out = online(*states)
    action_q_values = torch.gather(online_q_out, dim=1, index=actions.unsqueeze(1)).squeeze(1)
    loss = criterion(action_q_values, y)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()

def train(iters, lr, folder, hours):

    online_network = Model()
    target_network = Model()

    buffer = ReplayBuffer(config.BUFFER_SIZE)
    optimizer = torch.optim.Adam(online_network.parameters(), lr = lr)
    criterion = torch.nn.HuberLoss(delta=config.HUBER_DELTA)

    current_map = None

    moves = 0
    updates = 0
    games = 0
    epsilon = 1
    failed_in_a_row = 0
    start = time.time()

    for i in range(iters):
        if time.time() - start > hours * 3600:
            print("time is up")
            break

        game = True
        games += 1
        game_start = time.time()
        record = []
        losses = []
        total_reward = 0
        refusals = 0

        try:
            state, spots, catalog = env.reset()

            if current_map == None:
                current_map = bridge.get("/api/v1/map")

            actions = env.possible_actions(state, spots, catalog)
            encoded_board = encode(state, current_map, actions)

            while game == True:   

                if updates % 500 == 0:
                    target_network.load_state_dict(online_network.state_dict())
        
                epsilon = max([0.05, 1 - (0.95/ config.EPSILON_DECAY)*moves])


                chosen_action = choose_action(encoded_board, actions, epsilon, online_network)

                played_actions = actions
                next_state, r, done, refused, discount = env.step(state, actions[chosen_action])
            
                if refused:
                    refusals += 1
                    if actions[chosen_action]['kind'] == 'start_round':
                        game = False
                        break
                    else:
                        remove_action(encoded_board, actions, chosen_action)
                        continue

                if done:
                    game = False
                    next_encoded_board = encoded_board
                else:
                    actions = env.possible_actions(next_state, spots, catalog)
                    next_encoded_board = encode(next_state, current_map, actions)

                moves += 1

        
                buffer.push(encoded_board, chosen_action, r, next_encoded_board, done, discount)
                total_reward += r
                record.append({"state": state, "actions": played_actions, "chosen": chosen_action, "reward": r, "done": done, "discount": discount})

                encoded_board = next_encoded_board
                state = next_state

                if len(buffer) >= 1000:
                    samples = buffer.sample(32)
                    updates += 1
                    loss = update(online_network, target_network, optimizer, criterion, samples)
                    losses.append(loss)
                    if updates % 500 == 0:
                        print(f"Loss on Game({games}) - Update ({updates}): {loss}")

            failed_in_a_row = 0
            mean_loss = sum(losses) / len(losses) if len(losses) > 0 else None
            row = {"game": games, "result": next_state["match"]["result"], "round": next_state["round"]["index"], "lives": next_state["lives"],
                   "reward": round(total_reward, 3), "moves": len(record), "refused": refusals, "epsilon": round(epsilon, 3),
                   "loss": mean_loss, "seconds": round(time.time() - game_start, 1), "error": ""}
            print(row)
            saving.save_row(folder, row)
            saving.save_game(folder, games, record)

            if games % 25 == 0:
                saving.save_checkpoint(folder, online_network, target_network, optimizer, games, moves, updates)

        except KeyboardInterrupt:
            print("stopped by hand")
            break

        except Exception as error:
            failed_in_a_row += 1
            print("GAME", games, "FAILED:", repr(error))
            saving.save_row(folder, {"game": games, "moves": len(record), "seconds": round(time.time() - game_start, 1), "error": repr(error)})
            if failed_in_a_row == 30:
                print("30 failed games in a row, stopping")
                break
            time.sleep(10)

    saving.save_checkpoint(folder, online_network, target_network, optimizer, games, moves, updates)
