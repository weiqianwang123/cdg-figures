"""Rebuild assets/ from CDG's outputs (on a machine with the CDG repository and its outputs; the figure
scripts themselves need only assets/). Run it after the data changes, e.g. a re-collection, then the
figure scripts.

    <CDG's python> make_assets.py [--cdg /home/robin/CDG]

What it writes:
- space.npz, space.json: hook toys' real-world data from three sources (human teleoperation, the program,
  the aligned program; SOURCES): every episode's gripper (TCP) path from the recorded joints, the exterior
  camera's calibration, and every 3-6 s joint window as a vector of the both-stats measure's standardized
  descriptors (time and shape parts, each weighted and scaled as the measure costs it, so that its squared
  length is the measure's cost), with its cost; the same for the measure's held-out DROID windows ("pre").
- median_<source>.jpg: the first exterior frame of each source's median-length episode.
- versions.json: per version of the aligned synthesis, [version, episodes, success rate, share of windows
  under the threshold], from its sandbox/dev/all_validation_results.json.
- sim_paths.npz, sim_v3_start.png, sim_v34_start.png: the gripper path of version 3 and of the final
  version (34) on the same scene (seed 0) in the agent's simulator, with the simulator's exterior camera.
- demo_start.png and the demonstration's gripper path ("demo/..." in sim_paths.npz): the demonstration the
  synthesis was given, from the same camera.
- rollout_<source>_<outcome>.jpg, rollouts.npz, rollouts.json: real-robot trials of the model fine-tuned on
  each source's data (ROLLOUTS), fetched from the Hub (qweiw/cdg-data deployments/): the trial's last exterior
  frame and its gripper path; rollouts.json says which trial and how it was judged.

Not rebuilt here: droid_*.jpg (frames of cadene/droid_1.0.1 episodes 7, 60, 377 at 3 s) and assets/domains
(turn mug and pour rendered with ABC-Sim's Blender renderer; hook toys and pack toys frames of the aligned
programs' real collections); see the README.
"""
import argparse
import glob
import json
import pickle
import re
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parent / "assets"
SOURCES = {                                  # hook toys' real-world data, under CDG's outputs/collections
    "human": "hook_toys_v2",
    "program": "hook_toys_v2_program",
    "aligned": "hook_toys_v2_program_codex_both_stats_1201_15hz",
}
SYNTHESIS = "real_hook_toys_v2_codex_both_stats_1201"   # the aligned program's synthesis
RUNS = {"v3": "v3_0", "v34": "anchored34_0"}             # its versions shown, on seed 0
DEMO = "real_hook_toys_v2_demo"                          # the demonstration it was given (captures/)
MEASURE = "both_stats_droid_v1"                          # outputs/reference/
CAMERA = "exterior_image_1_left"
DEMO_CAMERA = "34032889"
HUB = "qweiw/cdg-data"
ROLLOUTS = {                                 # (source, outcome): (deployment, episode), on the Hub
    ("human", "success"): ("hook_toys_v2_hook_toys_v2_19999_hook_toys_v2_real_2026-12-01_16-06-00",
                           "success/2026-12-01_16-07-23"),
    ("human", "failure"): ("hook_toys_v2_hook_toys_v2_19999_hook_toys_v2_real_2026-12-01_16-37-26",
                           "failure/2026-12-01_17-09-57"),
    ("aligned", "success"): ("hook_toys_v2_program_both_stats_15hz_hook_toys_v2_program_both_stats_15hz_10000"
                             "_hook_toys_v2_real_2026-12-03_16-35-11", "success/2026-12-03_16-36-44"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cdg", type=Path, default=Path("/home/robin/CDG"))
    parser.add_argument("--rollouts-only", action="store_true", help="only the rollouts (from the Hub)")
    args = parser.parse_args()
    cdg = args.cdg
    if args.rollouts_only:
        rollouts()
        return
    import cv2
    from cdg.policy import robot
    from cdg.reference import fingerprint
    from cdg.reference.combined import Combined, prepared
    from cdg.reference.windows import ARMS_OF, grid

    A.mkdir(exist_ok=True)
    ruler = Combined.load(cdg / "outputs/reference" / MEASURE)

    def vector(joints):
        parts = []
        for p in ruler.parts:
            rows = prepared(joints, p.domain, p.min_path)
            if rows is None:
                return None
            found = fingerprint.descriptors(rows, ARMS_OF[p.robot])
            z = (np.array([found[n] for n in p.names], float) - p.mean) / p.std
            parts.append(np.nan_to_num(z) * np.sqrt(p.weight / p.scale))
        return np.concatenate(parts)

    def tcp(joints):
        return np.array([robot.tcp_pose(q)[:3, 3] for q in joints], np.float32)

    # the measure's held-out pretraining windows, and each source's episodes
    out, meta = {}, {"threshold": ruler.threshold, "measure": MEASURE}
    pre = np.load(cdg / "outputs/reference" / MEASURE / "export/human_windows.npz")
    bounds = list(pre["starts"]) + [len(pre["joints"])]
    vs, cs = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        v = vector(pre["joints"][a:b])
        if v is not None:
            vs.append(v); cs.append(ruler.cost_of(pre["joints"][a:b]))
    out["pre/v"], out["pre/cost"] = np.array(vs), np.array(cs)
    for name, collection in SOURCES.items():
        episodes = sorted((cdg / "outputs/collections" / collection / "success").iterdir())
        vs, cs = [], []
        for i, ep in enumerate(episodes):
            q = np.load(ep / "robot_state.npz")["joint_position"]
            cam = json.loads((ep / "_meta.json").read_text())["camera_calibration"]["cameras"][CAMERA]
            out[f"{name}/{i}/tcp"] = tcp(q)
            out[f"{name}/K"], out[f"{name}/T"] = np.array(cam["K"]), np.array(cam["T_base_camera"])
            for w in grid(np.asarray(q, np.float32), ruler.arms, "episode", 0, 0):
                v = vector(w.joints)
                if v is not None:
                    vs.append(v); cs.append(ruler.cost_of(w.joints))
        out[f"{name}/v"], out[f"{name}/cost"] = np.array(vs), np.array(cs)
        lengths = [len(out[f"{name}/{i}/tcp"]) for i in range(len(episodes))]
        median = episodes[int(np.argsort(lengths)[len(episodes) // 2])]
        ok, frame = cv2.VideoCapture(str(median / "external_cam.mp4")).read()
        cv2.imwrite(str(A / f"median_{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
        meta[name] = {"collection": collection, "episodes": len(episodes), "median_episode": median.name,
                      "in_distribution": float(np.mean(np.array(cs) <= ruler.threshold))}
        print(name, meta[name])
    np.savez_compressed(A / "space.npz", **out)
    (A / "space.json").write_text(json.dumps(meta, indent=1))

    # the aligned synthesis: its versions, and two of them on seed 0 in its simulator
    dev = cdg / "outputs/synthesis" / SYNTHESIS / "sandbox/dev"
    record = json.loads((dev / "all_validation_results.json").read_text())
    by = {}
    for run in record["runs"]:
        m = re.search(r"(\d+)$", run.get("version", ""))
        if m:
            by.setdefault(int(m.group(1)), []).append(run)
    threshold = record["metrics"]["threshold"]
    versions = []
    for v in sorted(by):
        runs = by[v]
        costs = [w["cost"] for r in runs for w in (r.get("style") or {}).get("windows", [])]
        versions.append([v, len(runs), sum(bool(r["progress"]["success"]) for r in runs) / len(runs),
                         sum(c <= threshold for c in costs) / len(costs) if costs else None])
    (A / "versions.json").write_text(json.dumps(versions))
    paths = {}
    for name, run in RUNS.items():
        snapshot = pickle.load(open(sorted(glob.glob(str(dev / run / "*.pkl")))[0], "rb"))[0]
        calibration = snapshot["exterior"]["calibration"]
        paths[f"{name}/tcp"] = tcp(np.load(dev / run / "states.npy"))
        paths[f"{name}/K"], paths[f"{name}/T"] = np.array(calibration["K"]), np.array(calibration["T_base_camera"])
        (A / f"sim_{name}_start.png").write_bytes((dev / run / "0000_observe_s.png").read_bytes())

    # the demonstration the synthesis was given
    capture = cdg / "outputs/captures" / DEMO
    trajectory = np.load(capture / "trajectory.npz")
    camera = json.loads((capture / "capture.json").read_text())["cameras"][DEMO_CAMERA]
    paths["demo/tcp"] = tcp(trajectory["joint_positions"])
    paths["demo/K"], paths["demo/T"] = np.array(camera["K"]), np.array(camera["T_base_cam"])
    (A / "demo_start.png").write_bytes((capture / "frames" / DEMO_CAMERA / "00000_left.png").read_bytes())
    np.savez(A / "sim_paths.npz", **paths)
    rollouts()


def rollouts():
    """The fine-tuned models' real-robot trials (ROLLOUTS): last exterior frame, gripper path, judgement."""
    import tempfile

    import cv2
    from huggingface_hub import hf_hub_download
    from cdg.policy import robot

    paths, about = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for (source, outcome), (deployment, episode) in ROLLOUTS.items():
            def get(name):
                return hf_hub_download(HUB, f"deployments/{deployment}/episodes/{episode}/{name}",
                                       repo_type="dataset", cache_dir=tmp)
            meta = json.loads(Path(get("_meta.json")).read_text())
            cam = meta["camera_calibration"]["cameras"][CAMERA]
            q = np.load(get("robot_state.npz"))["joint_position"]
            video = cv2.VideoCapture(get("external_cam.mp4"))
            video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
            ok, frame = video.read()
            key = f"{source}_{outcome}"
            cv2.imwrite(str(A / f"rollout_{key}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
            paths[f"{key}/tcp"] = np.array([robot.tcp_pose(x)[:3, 3] for x in q], np.float32)
            paths[f"{key}/K"], paths[f"{key}/T"] = np.array(cam["K"]), np.array(cam["T_base_camera"])
            result = meta["result"]
            about[key] = {"deployment": deployment, "episode": episode, "official": result.get("official"),
                          "subgoals": result.get("subgoals"), "steps": len(q)}
            print(key, about[key])
    np.savez(A / "rollouts.npz", **paths)
    (A / "rollouts.json").write_text(json.dumps(about, indent=1))


if __name__ == "__main__":
    main()
