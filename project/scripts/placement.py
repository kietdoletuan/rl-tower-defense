from bridge import get, post

TOWER = "DartMonkey"
GRID_STEP = 10

def find_box():
    track = get("/api/v1/map")
    xs = []
    ys = []
    for path in track["paths"]:
        for point in path["points"]:
            xs.append(point[0])
            ys.append(point[1])

    pad = 30
    valid = True
    while valid == True:
        if pad > 1000:
            raise RuntimeError("Padding exceeded cap")

        left = min(xs) - pad
        right = max(xs) + pad
        bottom = min(ys) - pad
        top = max(ys) + pad

        batch = []
        for i in range(0, int(right - left)+GRID_STEP, GRID_STEP):
            batch.append([left+i, top])
            batch.append([left+i, bottom])
        for j in range(0, int(top - bottom)+GRID_STEP, GRID_STEP):
            batch.append([left, bottom+j])
            batch.append([right, bottom+j])
        
        invalid = 0
        start = 0
        while start < len(batch):
            slice = batch[start:start + 400]
            answer = post("/api/v1/placement-check", {"tower": TOWER, "points": slice})
            for result in answer["results"]:
                if not result["valid"]:
                    invalid += 1
            start = start + 400

        if invalid == len(batch):
            valid = False

        pad += GRID_STEP

    points = []
    y = bottom
    while y <= top:
        x = left
        while x <= right:
            points.append([x, y])
            x = x + GRID_STEP
        y = y + GRID_STEP

    return points, track

def find_valid_spots(points, tower):
    valid = []
    start = 0
    while start < len(points):
        batch = points[start:start + 400]
        answer = post("/api/v1/placement-check", {"tower": tower, "points": batch})
        for result in answer["results"]:
            if result["valid"]:
                valid.append([result["x"], result["y"]])
        start = start + 400
    print("  grid:", len(points), "points checked,", len(valid), "valid for", tower)

    return valid
