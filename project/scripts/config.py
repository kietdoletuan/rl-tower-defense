ALLOWED = {
    "DartMonkey": 0,
    "NinjaMonkey": 1,
    "SniperMonkey": 2,
    "MonkeySub": 3,
    "Quincy": 4,
}

# most of each tower allowed on the board; towers not listed have no limit
TOWER_LIMITS = {"SniperMonkey": 0}

KINDS = {"start_round": 0, "place": 1, "upgrade": 2}

BOARD_SCALE = 150
TRACK_POINTS = 60
CASH_SCALE = 100000
MAX_TIER = 5
MAX_HERO_LEVEL = 20

BASE = "http://127.0.0.1:15527"
MAP = "Cubism"
MODE = "Standard"
DIFFICULTY = "Medium"
HERO = "Quincy"
SPEED = 100

GRID_STEP = 5
BOX_TOWER = "DartMonkey"
SPOTS_PER_TOWER = 30

RUN = "run1"
SEED = 42
BUFFER_SIZE = 50000
EPSILON = 0.4
EPSILON_DECAY = 30000

HUBER_DELTA = 50
GAMMA = 0.99
ROUND_REWARD = 1
LIVES_REWARD = 10
INVEST_SCALE = 10000
WIN_REWARD = 10
