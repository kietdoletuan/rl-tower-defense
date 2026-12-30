import json
import os
import bridge
import placement
import config
import random
import math
from concurrent.futures import ThreadPoolExecutor

POOL = ThreadPoolExecutor(24)


OUTPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")

random.seed(config.SEED)

spots = None
catalog = None

def load_spots(state, catalog):
    file_name = "spots_" + config.RUN + "_" + state["match"]["map"] + "_" + str(config.GRID_STEP) + ".json"
    path = os.path.join(OUTPUTS, file_name)

    spots = {}
    if os.path.exists(path):
        with open(path) as file:
            spots = json.load(file)

    missing = []
    for tower in catalog["towers"]:
        usable = tower["in_inventory"] and tower["unlocked"] and tower["id"] in config.ALLOWED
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
    count = min(2 * config.SPOTS_PER_TOWER, len(saved))
    picked = random.sample(saved, count)
    still_valid = placement.find_valid_spots(picked, tower_id)
    return still_valid[:config.SPOTS_PER_TOWER]

def reset():
    global spots, catalog
    bridge.start_new_game(config.SPEED)

    state = bridge.wait_for_build_phase(30)

    if spots is None:
        catalog = bridge.get("/api/v1/catalog")
        spots = load_spots(state, catalog)

    return state, spots, catalog


def possible_actions(state, spots, catalog):
    current_cash = state['cash']

    actions = [{"kind" : "start_round"}]

    available_towers = [tower_dict for tower_dict in catalog['towers'] if tower_dict['in_inventory'] == True and tower_dict['cost'] <= current_cash and tower_dict['unlocked'] == True and tower_dict['id'] in config.ALLOWED]

    def under_limit(tower):
        limit = config.TOWER_LIMITS.get(tower['id'])
        placed = [t for t in state['towers'] if t['base_id'] == tower['id']]
        return limit is None or len(placed) < limit

    available_towers = [tower for tower in available_towers if under_limit(tower)]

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

    lives_reward = config.LIVES_REWARD * math.sqrt(max(0, next_state['lives']) / next_state['starting_lives']) - config.LIVES_REWARD * math.sqrt(state['lives'] / state['starting_lives'])

    return lives_reward

def invest_score(state, next_state, done, discount):

    new_invst = sum([tower['worth'] for tower in next_state['towers']]) / config.INVEST_SCALE if not done else 0

    old_invst = sum([tower['worth'] for tower in state['towers']]) / config.INVEST_SCALE

    invest_reward = discount * new_invst - old_invst

    return invest_reward


def step(state, action):
    next_state, refused = do_action(state, action)

    done = True if next_state['match']['result'] == 'victory' or next_state['match']['result'] == 'defeat' else False

    discount = config.GAMMA if action['kind'] == 'start_round' else 1
    
    live_reward = lives_score(state, next_state)
    invest_reward = invest_score(state, next_state, done, discount)
    round_reward = config.ROUND_REWARD if action['kind'] == "start_round" and next_state['match']['result'] != 'defeat' and not refused else 0
    win_reward = config.WIN_REWARD if next_state['match']['result'] == 'victory' else 0

    r = live_reward + invest_reward + round_reward + win_reward

    

    return next_state, r, done, refused, discount

def main():
    state, spots, catalog = reset()
    actions = possible_actions(state, spots, catalog)
    print("actions on the empty board:", len(actions))

if __name__ == "__main__":
    main()