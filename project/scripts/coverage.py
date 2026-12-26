import math

def track_coverage(spot, track, r):
    covered = 0
    for path in track["paths"]:
        points = path["points"]
        for i in range(len(points) - 1):
            x1, y1 = points[i]
            x2, y2 = points[i + 1]
            length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            if length == 0:
                continue
            steps = math.ceil(length)
            for k in range(steps):
                part = (k + 0.5) / steps
                x = x1 + part * (x2 - x1)
                y = y1 + part * (y2 - y1)
                distance = math.sqrt((x - spot[0]) ** 2 + (y - spot[1]) ** 2)
                if distance <= r:
                    covered += length / steps
    return covered

def score(spots, track, r):
    scored = []
    for spot in spots:
        scored.append([track_coverage(spot, track, r), spot[0], spot[1]])
    scored.sort(reverse=True)
    return scored
