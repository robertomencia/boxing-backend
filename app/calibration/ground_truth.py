# Ground truth data from Aitor's annotations
# Format: video_id -> {blue: {...}, red: {...}}

GROUND_TRUTH = {
    # OL.0015.Boxing-Men-s-Welter-69kg-Quater-Finals-Rusia&EEUU[Round 3]
    # Video: b9f27db3-51cf-4e4e-a932-09e0305e0ea7_annot
    "OL0015": {
        "blue": {
            "total_punches": 74,
            "impacts": 40,
            "head": 34,
            "body": 6,
            "no_impacts": 34,
            "block": 14,
        },
        "red": {
            "total_punches": 87,
            "impacts": 24,
            "head": 19,
            "body": 5,
            "no_impacts": 63,
            "block": 9,
        }
    },

    # OL.0004.Full Boxing Men's Middle 69-75kg Final_ Tokyo 2020 [Round 1]
    # Video: e09f5985-867a-45cd-b27c-cf133a88362a_annot
    "OL0004": {
        "blue": {
            "total_punches": 83,
            "impacts": 48,
            "head": 34,
            "body": 14,
            "no_impacts": 35,
            "block": 8,
        },
        "red": {
            "total_punches": 122,
            "impacts": 44,
            "head": 32,
            "body": 12,
            "no_impacts": 78,
            "block": 18,
        }
    },

    # OL.0001.Boxing Men's Fly 48-52kg Final Tokyo 2020 - [Round 1]
    # Video: d8522228-fa7f-468b-ba68-47c336194ea9_annot
    "OL0001": {
        "blue": {
            "total_punches": 112,
            "impacts": 58,
            "head": 45,
            "body": 13,
            "no_impacts": 54,
            "block": 14,
        },
        "red": {
            "total_punches": 125,
            "impacts": 45,
            "head": 31,
            "body": 14,
            "no_impacts": 80,
            "block": 28,
        }
    },
}

# Video file mapping
VIDEO_FILES = {
    "OL0015": "b9f27db3-51cf-4e4e-a932-09e0305e0ea7",
    "OL0004": "e09f5985-867a-45cd-b27c-cf133a88362a",
    "OL0001": "d8522228-fa7f-468b-ba68-47c336194ea9",
}
