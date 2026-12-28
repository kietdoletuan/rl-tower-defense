import bridge
import math
from config import ALLOWED, KINDS, BOARD_SCALE, TRACK_POINTS, CASH_SCALE, MAX_TIER, MAX_HERO_LEVEL

track = None

def load_track(current_map):
    total_length = 0
    lines = []

    global track

    if track != None:
        return track

    track = []

    for path in current_map['paths']:
        points = path['points']
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if length == 0:
                continue
            total_length += length
            lines.append([x1, y1, x2, y2, length])

    for point in range(TRACK_POINTS):
        distance = total_length * point / (TRACK_POINTS - 1)
        for line in lines:
            if line[4] < distance:
                distance -= line[4]
            else:
                part = distance / line[4]
                x = line[0] + part * (line[2] - line[0])
                y = line[1] + part * (line[3] - line[1])
                track.append([x/BOARD_SCALE, y/BOARD_SCALE, point/(TRACK_POINTS-1)])
                break
        else:
            track.append([line[2]/BOARD_SCALE, line[3]/BOARD_SCALE, 1.0])

    return track

def one_hot(name, slots):
    row = [0] * len(slots)
    row[slots[name]] = 1
    return row

def calculate_cash(cash):
    return math.log(cash + 1) / math.log(CASH_SCALE)

def load_game_row(state):
    cash = calculate_cash(state['cash'])

    lives = max(0, state['lives'] / state['starting_lives'])    

    rounds = state['round']['index'] / state['match']['model_end_round']

    return [cash, lives, rounds]

def load_tower_row(state):
    
    tower_row = []

    for tower in state['towers']:
        tower_type = one_hot(tower['base_id'], ALLOWED)
        if tower['is_hero'] == True:
            tiers = [tier/MAX_HERO_LEVEL for tier in tower['tiers']]
        else:
            tiers = [tier/MAX_TIER for tier in tower['tiers']]

        x, y = tower['x'] / BOARD_SCALE, tower['y'] / BOARD_SCALE
        tower_range = tower['range'] / BOARD_SCALE

        tower_row.append(tower_type + tiers + [x, y, tower_range])
    
    return tower_row

def encode_actions(state, actions):
    encoded_actions = []

    for action in actions:
        action_kind = one_hot(action['kind'], KINDS)
        path = [0, 0, 0]
        tower_type = [0] * len(ALLOWED)
        x, y = 0.0, 0.0
        cost = 0.0

        if action['kind'] == 'place':
            tower_type = one_hot(action['tower'], ALLOWED)
            x, y = action['x'], action['y']
            cost = calculate_cash(action['cost'])

        elif action['kind'] == 'upgrade':
            cost = calculate_cash(action['cost'])
            path[action['path']] = 1

            for tower in state['towers']:
                if tower['id'] == action['tower_id']:
                    tower_type = one_hot(tower['base_id'], ALLOWED)
                    x, y = tower['x'], tower['y']
                
        x, y = x/BOARD_SCALE, y/BOARD_SCALE
        encoded_actions.append(action_kind + tower_type + path  + [x, y, cost])

    return encoded_actions

def encode(state, current_map, actions):
    track = load_track(current_map)
    game_row = load_game_row(state)
    tower_row = load_tower_row(state)

    encoded_actions = encode_actions(state, actions)

    return track, game_row, tower_row, encoded_actions

if __name__ == "__main__":
    import env
    state, spots, catalog = env.reset()
    actions = env.possible_actions(state, spots, catalog)
    cmap = bridge.get("/api/v1/map")

    print(encode(state, cmap, actions))
