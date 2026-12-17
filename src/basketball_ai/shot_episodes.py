"""Split repeated shot releases only when measured rim evidence intervenes."""

from copy import deepcopy


def split_releases(proposals, scoreboard=()):
    result = deepcopy(proposals)
    episodes = []
    split_count = 0
    for episode in result["episodes"]:
        wrists = sorted(
            [
                c
                for c in episode["cues"]
                if c["type"] == "wrist_ball_release" and c["confidence"] >= 0.7
            ],
            key=lambda c: c["t"],
        )
        groups = []
        for cue in wrists:
            if groups and cue["t"] - groups[-1][-1]["t"] <= 0.45:
                groups[-1].append(cue)
            else:
                groups.append([cue])
        rims = [c["t"] for c in episode["cues"] if c["type"] == "ball_rim_approach"]
        boundaries = []
        for before, after in zip(groups, groups[1:]):
            a, b = before[-1]["t"], after[0]["t"]
            clocks = [
                s for s in scoreboard if s.get("status") == "temporally_supported"
            ]
            earlier = [s for s in clocks if b - 6 <= s["video_time_s"] <= b]
            later = [s for s in clocks if b <= s["video_time_s"] <= b + 6]
            stopped = bool(
                earlier and later and earlier[-1]["clock"] == later[0]["clock"]
            )
            if (
                earlier
                and later
                and later[0]["video_time_s"] > earlier[-1]["video_time_s"]
            ):

                def seconds(value):
                    minutes, secs = map(int, value.split(":"))
                    return minutes * 60 + secs

                elapsed = later[0]["video_time_s"] - earlier[-1]["video_time_s"]
                clock_elapsed = seconds(earlier[-1]["clock"]) - seconds(
                    later[0]["clock"]
                )
                stopped = stopped or 0 <= clock_elapsed / elapsed < 0.6
            if stopped and b - a < 2.5:
                continue
            if (
                b - a >= 0.7
                and b - 0.15 < episode["end_s"] - 0.1
                and any(a + 0.15 < t < b - 0.1 for t in rims)
            ):
                boundaries.append(b - 0.15)
        if not boundaries:
            episodes.append(episode)
            continue
        split_count += 1
        limits = [episode["start_s"]] + boundaries + [episode["end_s"] + 0.00001]
        for i, (lo, hi) in enumerate(zip(limits, limits[1:])):
            cues = [
                c
                for c in episode["cues"]
                if (i == 0 or lo - 0.01 <= c["t"]) and c["t"] < hi
            ]
            if not cues:
                continue
            release = [
                c["t"]
                for c in cues
                if c["type"] == "wrist_ball_release" and c["confidence"] >= 0.7
            ]
            episodes.append(
                {
                    **episode,
                    "id": episode["id"] + f"-part{i+1}",
                    "start_s": lo,
                    "end_s": min(hi, episode["end_s"]),
                    "cues": cues,
                    "minimum_rim_time_s": min(release) + 0.1 if release else lo,
                    "split_basis": "distinct_neural_release_groups_with_intervening_rim_observations",
                    "continuation_after_rim": i > 0,
                }
            )
    result["episodes"] = episodes
    result["release_split_count"] = split_count
    return result
