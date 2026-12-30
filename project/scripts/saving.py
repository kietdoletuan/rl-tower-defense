import csv
import gzip
import json
import os

import torch

COLUMNS = ["game", "result", "round", "lives", "reward", "moves", "refused", "epsilon", "loss", "seconds", "error"]


def save_row(folder, row):
    # one line per game in games.csv; opened and closed each time, so a crash loses nothing
    path = os.path.join(folder, "games.csv")
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def save_game(folder, game, record):
    # every move of one game, with the raw state and the raw action list
    path = os.path.join(folder, "game_" + str(game) + ".json.gz")
    with gzip.open(path, "wt", compresslevel=1) as file:
        json.dump(record, file)


def save_checkpoint(folder, online, target, optimizer, games, moves, updates):
    path = os.path.join(folder, "checkpoint_" + str(games) + ".pth")
    torch.save({
        "online": online.state_dict(),
        "target": target.state_dict(),
        "optimizer": optimizer.state_dict(),
        "games": games,
        "moves": moves,
        "updates": updates,
    }, path)
