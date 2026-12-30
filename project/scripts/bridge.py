import json
import time
import urllib.error
import urllib.request
import uuid
import config

BUTTON_FOR = {
    "level_up": "continue",
    "xp_notice": "continue",
    "hero_unlock_notice": "continue",
    "tower_unlock_notice": "continue",
    "tower_unlock_choice": "pick_first",
    "victory": "home",
    "defeat": "home",
    "match_rewards": "next",
    "daily_rewards": "back",
    "collection_event": "back",
    "update_notice": "ok",
    "title_screen": "start",
    "modded_client_notice": "continue",
    "mode_rules_notice": "ok",
    "tutorial_notice": "ok",
    "store_ad": "close",
}

def get(path):
    delays = [0.25, 0.5]
    attempt = 0
    request = urllib.request.Request(config.BASE + path)
    while True:
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                text = response.read().decode("utf-8")
            return json.loads(text)
        except urllib.error.HTTPError as error:
            msg = error.read().decode("utf-8")
            if error.code != 503 or attempt == len(delays):
                print("HTTP", error.code, "on GET", path, ":", msg)
                raise 
        time.sleep(delays[attempt])
        attempt += 1

def post(path, body):
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(config.BASE+path, data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        msg = error.read().decode("utf-8")
        print("HTTP", error.code, "on POST", path, ":" , msg)
        raise
    return json.loads(text)

def send(action, fields, expect):
    body = {"command_id" : uuid.uuid4().hex, "action":action}
    for key in fields:
        body[key] = fields[key]
    if expect is not None:
        body['expect'] = expect
    record = post("/api/v1/command", body)
    polls = 0
    while record["status"] == "queued" and polls <= 500:
        time.sleep(0.001)
        record = get("/api/v1/commands/" + record["command_id"])
        polls += 1
    if record["status"] != "executed":
        print("   ", action, "->", record["status"], record["reason"])
    return record

def match_expect(state):
    return {"match_id" : state["match"]["id"]}

def tower_expect(state):
    return {"match_id" : state["match"]["id"], "towers_hash" : state["towers_hash"]}

def clear_popup(state):
    popup = state["popup"]
    if popup is None or popup["class"] is None:
        return
    if popup["kind"] not in BUTTON_FOR:
        print("NOT A BUTTON I CAN CLICK", popup["class"], popup["kind"], "DO IT BY HAND GOT LIKE A SECOND")
        time.sleep(20)
        return
    button = BUTTON_FOR[popup["kind"]]
    expect = {"popup_class" : popup["class"]}
    if popup["scope"] == "match":
        expect["match_id"] = state["match"]["id"]
    print("-> POPUP", popup["kind"], "PRESSING BUTTON", button)
    send("dismiss_popup", {"popup": popup["kind"], "button": button}, expect)

def wait_for_main_menu(limit_in_seconds):
    start = time.time()
    while time.time() - start < limit_in_seconds:
        state = get("/api/v1/state")
        if state["popup"] is not None:
            clear_popup(state)
        elif state["main_menu"] and not state["loading"]:
            return state
        time.sleep(0.2)
    raise RuntimeError("main menu not reached in " + str(limit_in_seconds) + " s")

def wait_for_build_phase(limit_in_seconds):
    start = time.time()
    while time.time() - start < limit_in_seconds:
        state = get("/api/v1/state")
        if state["match"] is not None and state["match"]["result"] is not None:
            return state
        elif state["popup"] is not None:
            clear_popup(state)
        elif state["ready"] and state["round"] is not None and not state["round"]["active"]:
            return state
        time.sleep(0.01)
    raise RuntimeError("build phase not reached in " + str(limit_in_seconds) + " s")

def wait_for_round_start(old_index, limit_in_seconds):
    start = time.time()
    while time.time() - start < limit_in_seconds:
        state = get("/api/v1/state")
        if state["match"] is not None and state["match"]["result"] is not None:
            return
        if state["round"] is not None:
            if state["round"]["active"] or state["round"]["index"] != old_index:
                return
        time.sleep(0.01)
    raise RuntimeError("round did not start in " + str(limit_in_seconds) + " s")

def start_round(state):
    record = send("start_round", {}, tower_expect(state))
    if record["status"] != "executed":
        raise RuntimeError("start_round failed: " + str(record["reason"]) + " " + str(record["detail"]))
    return record

def start_new_game(speed):
    state = get("/api/v1/state")
    if state["match"] is not None:
        send("go_home", {}, match_expect(state))
    wait_for_main_menu(60)
    started = time.time()
    fields = {"map": config.MAP, "difficulty": config.DIFFICULTY, "mode": config.MODE, "hero": config.HERO, "replace_saved": True}
    record = send("start_match", fields, None)
    if record.get("reason") == "not_on_main_menu":
        # a screen opened just after the menu check: close it and try once more
        wait_for_main_menu(60)
        record = send("start_match", fields, None)
    if record["status"] != "executed":
        raise RuntimeError("start_match refused: " + str(record["reason"]) + " " + str(record["detail"]))
    state = wait_for_build_phase(120)
    reset_seconds = time.time() - started
    tries = 0
    while True:
        send("set_auto_start", {"enabled": False}, match_expect(state))
        send("set_speed", {"fast_forward": True, "multiplier": speed}, match_expect(state))
        time.sleep(1.5)
        state = get("/api/v1/state")
        speed_ok = state["fast_forward"] is True and abs(state["multiplier"] - speed) < 0.01
        auto_ok = state["auto_start"] is False
        if speed_ok and auto_ok:
            break
        tries = tries + 1
        print("    speed or auto-start undone by the game, setting again (try", tries, ")")
        if tries == 5:
            raise RuntimeError("speed not set: fast_forward=" + str(state["fast_forward"])
                               + " multiplier=" + str(state["multiplier"])
                               + " auto_start=" + str(state["auto_start"]))
    return reset_seconds

def place_tower(state, tower, x, y):
    fields = {"tower" : tower, "x" : x, "y" : y}
    record = send("place_tower", fields, tower_expect(state))
    if record["status"] != "executed":
        raise RuntimeError("place_tower failed: " + str(record['reason'])+ " " + str(record["detail"]))
    new_state = get("/api/v1/state")
    return record, new_state

def upgrade_tower(state, tower_id, path):
    fields = {"tower_id" : tower_id, "path":path}
    expect = tower_expect(state)
    record = send("upgrade_tower", fields, expect)
    if record["status"] != "executed":
        raise RuntimeError("upgrade_tower failed: " + str(record['reason'])+ " " + str(record["detail"]))
    new_state = get("/api/v1/state")
    return record, new_state
