import json
import os
import bridge
import placement
import random
import math
from concurrent.futures import ThreadPoolExecutor

POOL = ThreadPoolExecutor(24)

BANNED = ["MortarMonkey", "DartlingGunner"]
SPOTS_PER_TOWER = 30
RUN = "run1"
GAMMA = 0.99

OUTPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")

random.seed(42)

spots = None
catalog = None

def load_spots(state, catalog):
    file_name = "spots_" + RUN + "_" + state["match"]["map"] + "_" + str(placement.GRID_STEP) + ".json"
    path = os.path.join(OUTPUTS, file_name)

    spots = {}
    if os.path.exists(path):
        with open(path) as file:
            spots = json.load(file)

    missing = []
    for tower in catalog["towers"]:
        usable = tower["in_inventory"] and tower["unlocked"] and tower["id"] not in BANNED
        if usable and tower["id"] not in spots:
            missing.append(tower["id"])

    if len(missing) == 0:
        return spots

    if len(state["towers"]) > 0:
        raise RuntimeError("no saved spots for " + str(missing) + ": run this once on an empty board")

    points, _ = placement.find_box()
    for tower_id in missing:
        spots[tower_id] = placement.find_valid_spots(points, tower_id)

    with open(path, "w") as file:
        json.dump(spots, file)
    return spots

def sample_spots(spots, tower_id):
    saved = spots[tower_id]
    count = min(2 * SPOTS_PER_TOWER, len(saved))
    picked = random.sample(saved, count)
    still_valid = placement.find_valid_spots(picked, tower_id)
    return still_valid[:SPOTS_PER_TOWER]

def reset():
    global spots, catalog
    bridge.start_new_game(100)

    state = bridge.wait_for_build_phase(30)

    if spots is None:
        catalog = bridge.get("/api/v1/catalog")
        spots = load_spots(state, catalog)

    return state, spots, catalog


def possible_actions(state, spots, catalog):
    current_cash = state['cash']

    actions = [{"kind" : "start_round"}]

    available_towers = [tower_dict for tower_dict in catalog['towers'] if tower_dict['in_inventory'] == True and tower_dict['cost'] <= current_cash and tower_dict['unlocked'] == True and not tower_dict['id'] in BANNED]

    def check(tower):
        return sample_spots(spots, tower['id'])

    all_spots = POOL.map(check, available_towers)

    placed_towers = [tower for tower in state['towers'] if not tower['is_hero']]

    for available_tower, tower_spots in zip(available_towers, all_spots):
        if len(placed_towers) < len(state['towers']) and available_tower['is_hero'] == True:
            continue
        for x, y in tower_spots:
            place_action = {
                "kind" : "place",
                "tower" : available_tower['id'],
                "x" : x,
                "y" : y,
                "cost" : available_tower['cost']
            }   
            actions.append(place_action)

    if len(placed_towers) > 0:
        for placed_tower in placed_towers:
            for upgrade in placed_tower['next_upgrades']:
                if upgrade['cost'] <= current_cash and upgrade['unlocked'] == True:
                    upgrade_action = {
                        "kind" : "upgrade",
                        "tower_id" : placed_tower['id'],
                        "path" : upgrade['path'],
                        "cost" : upgrade['cost']
                    }
                    actions.append(upgrade_action)

    return actions
        
def do_action(state, action):
    try:
        if action["kind"] == "place":
            _, next_state = bridge.place_tower(state, action["tower"], action["x"], action["y"])
        elif action["kind"] == "upgrade":
            _, next_state = bridge.upgrade_tower(state, action["tower_id"], action["path"])
        else:
            bridge.start_round(state)
    except RuntimeError as error:
        print("refused:", error)
        next_state = bridge.wait_for_build_phase(60)
        return next_state, True

    if action["kind"] == "start_round":
        bridge.wait_for_round_start(state["round"]["index"], 10)
        next_state = bridge.wait_for_build_phase(120)

    return next_state, False

def lives_score(state, next_state):

    lives_reward = 10 * math.sqrt(max(0, next_state['lives']) / next_state['starting_lives']) - 10 * math.sqrt(state['lives'] / state['starting_lives'])

    return lives_reward

def invest_score(state, next_state, done):

    new_invst = sum([tower['worth'] for tower in next_state['towers']]) / 10000 if not done else 0

    old_invst = sum([tower['worth'] for tower in state['towers']]) / 10000

    invest_reward = GAMMA * new_invst - old_invst

    return invest_reward


def step(state, action):
    next_state, refused = do_action(state, action)

    done = True if next_state['match']['result'] == 'victory' or next_state['match']['result'] == 'defeat' else False

    live_reward = lives_score(state, next_state)
    invest_reward = invest_score(state, next_state, done)
    round_reward = 1 if action['kind'] == "start_round" and next_state['match']['result'] != 'defeat' and not refused else 0
    win_reward = 10 if next_state['match']['result'] == 'victory' else 0

    r = live_reward + invest_reward + round_reward + win_reward

    return next_state, r, done, refused

def main():
    print("TEST 1: place a Dart, then clear a round")
    state, spots, catalog = reset()
    actions = possible_actions(state, spots, catalog)
    print("actions on the empty board:", len(actions))
    
    dart = None
    for action in actions:
        if action["kind"] == "place" and action["tower"] == "DartMonkey":
            dart = action
            break
    
    state, r, done, refused = step(state, dart)
    print("place    reward", round(r, 4), "| towers", len(state["towers"]), "| done", done, "| refused", refused)

    state, r, done, refused = step(state, {"kind": "start_round"})
    print("round    reward", round(r, 4), "| lives", state["lives"], "| index", state["round"]["index"], "| done", done, "| refused", refused)
    
    print("TEST 2: empty board until it loses")
    state, spots, catalog = reset()
    done = False
    while not done:
        state, r, done, refused = step(state, {"kind": "start_round"})
        print("round    reward", round(r, 4), "| lives", state["lives"], "| result", state["match"]["result"], "| done", done, "| refused", refused)
    
    print("TEST 3: reset after a defeat")
    state, spots, catalog = reset()
    print("cash", state["cash"], "| lives", state["lives"], "| index", state["round"]["index"], "| towers", len(state["towers"]))
    
    print("TEST 4: is the round already active right after start_round?")
    bridge.start_round(state)
    state = bridge.get("/api/v1/state")
    print("active", state["round"]["active"], "| index", state["round"]["index"])




if __name__ == "__main__":
    main()    
