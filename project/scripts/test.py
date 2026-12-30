import ctypes
import os
import sys
import time

import torch

import config
import train

HOURS = 9
GAMES = 100000          
LEARNING_RATE = 0.0001

OUTPUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")

def main():
    games = GAMES
    if len(sys.argv) > 1:
        games = int(sys.argv[1])

    # a new folder for every run, so no run can overwrite another
    folder = os.path.join(OUTPUTS, "train_" + time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(folder)
    print("saving to", os.path.abspath(folder))

    torch.manual_seed(config.SEED)
    train.train(games, LEARNING_RATE, folder, HOURS)


if __name__ == "__main__":
    main()
