import os
import random
import sys
import time

import torch

import bridge
import env
import saving
from encode import encode
from model import Model
from train import choose_action, remove_action

GAMES = 100     
SEED = 1000     

OUTPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")


PLAYERS = {"trained": 0, "random": 1}


def play(network, epsilon, current_map):
    state, spots, catalog = env.reset()
    record = []
    refusals = 0
    done = False

    while not done:
        actions = env.possible_actions(state, spots, catalog)
        encoded_board = encode(state, current_map, actions)

        refused = True
        while refused:
            chosen = choose_action(encoded_board, actions, epsilon, network)
            next_state, reward, done, refused, discount = env.step(state, actions[chosen])
            if refused:
                refusals += 1
                if actions[chosen]["kind"] == "start_round":
                    raise RuntimeError("the game refused to start the round")
                remove_action(encoded_board, actions, chosen)

        record.append({"state": state, "actions": actions, "chosen": chosen, "reward": reward, "done": done, "discount": discount})
        state = next_state

    return state, record, refusals


def main():
    checkpoint_path = sys.argv[1]
    games = {"trained": GAMES, "random": GAMES}
    seed = SEED
    if len(sys.argv) > 2:
        games = {"trained": int(sys.argv[2]), "random": int(sys.argv[3])}
        seed = int(sys.argv[4])

    random.seed(seed)
    torch.manual_seed(seed)

    network = Model()
    network.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["online"])
    network.eval()

    folder = os.path.join(OUTPUTS, "eval_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
    for name in PLAYERS:
        os.makedirs(os.path.join(folder, name))
    print("checkpoint", os.path.abspath(checkpoint_path))
    print("saving to", os.path.abspath(folder), flush=True)

    current_map = None
    finished = {"trained": 0, "random": 0}
    wins = {"trained": 0, "random": 0}
    failed_in_a_row = 0

    while finished != games:
        for name in PLAYERS:
            if finished[name] == games[name]:
                continue
            start = time.time()
            try:
                if current_map is None:
                    env.reset()
                    current_map = bridge.get("/api/v1/map")
                state, record, refusals = play(network, PLAYERS[name], current_map)
            except Exception as error:
                failed_in_a_row += 1
                print(name, "FAILED:", repr(error), flush=True)
                saving.save_row(os.path.join(folder, name), {"seconds": round(time.time() - start, 1), "error": repr(error)})
                if failed_in_a_row == 30:
                    print("30 failed games in a row, stopping")
                    return
                time.sleep(10)
                continue

            failed_in_a_row = 0
            finished[name] += 1
            result = state["match"]["result"]
            wins[name] += result == "victory"
            row = {"game": finished[name], "result": result, "round": state["round"]["index"], "lives": state["lives"],
                   "reward": round(sum(move["reward"] for move in record), 3), "moves": len(record), "refused": refusals,
                   "epsilon": PLAYERS[name], "seconds": round(time.time() - start, 1), "error": ""}
            saving.save_row(os.path.join(folder, name), row)
            saving.save_game(os.path.join(folder, name), finished[name], record)
            print(name, "game", finished[name], result, "round", row["round"], "| wins", wins[name], "of", finished[name], flush=True)

    print("done:", wins, "of", finished)


if __name__ == "__main__":
    main()
