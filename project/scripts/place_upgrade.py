import bridge
import coverage
import placement

if __name__ == "__main__":
    bridge.start_new_game(1)

    state = bridge.wait_for_build_phase(30)

    print("Empty Board" + "-" * 50)
    print(state['towers'], state['towers_hash'])

    place_record, state = bridge.place_tower(state, "DartMonkey", -23, -40)

    print("Board with one Dart Monkey" + "-" * 50)
    print(f"Place Record: {place_record['towers_hash']}, {place_record['tower_id']}")    

    upgrade_record, state = bridge.upgrade_tower(state, place_record['tower_id'], 0)

    points, track = placement.find_box()
    valid_spots = placement.find_valid_spots(points, "DartMonkey")
    # best_spots = coverage.score(best_spots, track, 32)

    place3_record, state = bridge.place_tower(state, "DartMonkey", valid_spots[0][0], valid_spots[0][1])

