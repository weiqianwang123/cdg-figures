"""Rebuild assets/ from CDG's outputs (on a machine with the CDG repository and its outputs; the figure
scripts themselves need only assets/). Run it after the data changes, e.g. a re-collection, then the
figure scripts.

    <CDG's python> make_assets.py [--cdg /home/robin/CDG] [--only space|simulator|rollouts]

What it writes:
- space.npz, space.json: hook toys' real-world data from three sources (human teleoperation, the program,
  the aligned program; SOURCES; CDG's outputs, and the Hub for episodes not there): every episode's gripper (TCP) path from the recorded joints, the exterior
  camera's calibration, and every 3-6 s joint window as a vector of the both-stats measure's standardized
  descriptors (time and shape parts, each weighted and scaled as the measure costs it, so that its squared
  length is the measure's cost), with its cost; the same for the measure's held-out DROID windows ("pre").
- median_<source>.jpg: the first exterior frame of each source's median-length episode.
- sim_paths.npz, sim_v3_start.png, sim_v34_start.png: the gripper path of version 3 and of the final
  version (34) on the same scene (seed 0) in the agent's simulator, with the simulator's exterior camera
  (the real one's calibration; its frames shifted to it, see principal_fixed).
- real_start.jpg, real_ghost.jpg, "real/..." in sim_paths.npz, matched.json: the aligned program's real episode
  whose gripper path is closest to the final version's in the simulator (fetched from the Hub): its first
  frame, the same with the robot ghosted in at the grasp, halfway and the release (GHOST), and its path.
- demo_start.jpg and its gripper path ("demo/..." in sim_paths.npz): a human demonstration of the task
  (DEMO_SHOWN of the human teleoperation, chosen for a path like the aligned program's; the synthesis itself
  was given captures/real_hook_toys_v2_demo, the human episode 2026-11-28_22-48-09), from the same camera.
- rollout_<source>.jpg, rollouts.npz, rollouts.json: a real-robot trial of the model fine-tuned on each
  source's data (ROLLOUTS), fetched from the Hub (qweiw/cdg-data deployments/): the trial's last exterior frame
  and its gripper path; rollouts.json says which trial and how it was judged.

Not rebuilt here: droid_*.jpg (frames of cadene/droid_1.0.1 episodes 7, 60, 377 at 3 s) and assets/domains
(turn mug and pour rendered with ABC-Sim's Blender renderer; hook toys and pack toys frames of the aligned
programs' real collections); see the README.
"""
import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parent / "assets"
SOURCES = {                                  # hook toys' real-world data, under CDG's outputs/collections
    "human": "hook_toys_v2",
    "program": "hook_toys_v2_program",
    "aligned": "hook_toys_v2_program_codex_both_stats_1201_15hz",
}
SYNTHESIS = "real_hook_toys_v2_codex_both_stats_1201"   # the aligned program's synthesis
RUNS = {"v3": "v3_0", "v34": "regress34_0"}              # its versions shown, on seed 0 (the scene of
                                                         # the demonstration, the real layouts' closest)
DEMO_SHOWN = "2026-11-28_23-03-40"                       # Fig. 2's demonstration: a human episode
MEASURE = "both_stats_droid_v1"                          # outputs/reference/
CAMERA = "exterior_image_1_left"
HUB = "qweiw/cdg-data"
GHOST = 0.3                                  # how opaque the robot's later poses are in real_ghost.jpg
ROLLOUTS = {                                 # source: (deployment, episode) on the Hub, a trial of the model
    "human": ("hook_toys_v2_hook_toys_v2_19999_hook_toys_v2_real_2026-12-01_16-06-00",       # fine-tuned on
              "success/2026-12-01_16-07-23"),                                                # its data
    "aligned": ("hook_toys_v2_program_both_stats_15hz_hook_toys_v2_program_both_stats_15hz_10000"
                "_hook_toys_v2_real_2026-12-03_16-35-11", "success/2026-12-03_16-36-44"),
}                                            # program: a typical failure, once its fine-tuned model has run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cdg", type=Path, default=Path("/home/robin/CDG"))
    parser.add_argument("--only", choices=("space", "simulator", "rollouts"), help="rebuild only these")
    args = parser.parse_args()
    A.mkdir(exist_ok=True)
    for part, build in (("space", space), ("simulator", simulator), ("rollouts", rollouts)):
        if args.only in (None, part):
            build(args.cdg)


def tcp(joints):
    """The gripper's (TCP) positions along joint states."""
    from cdg.policy import robot
    return np.array([robot.tcp_pose(q)[:3, 3] for q in joints], np.float32)


def episodes(cdg, collection):
    """A collection's successful episodes, sorted by name, each as a function from a file's name to its path:
    from CDG's outputs/collections where it is there, else from the Hub (a file fetched when asked for)."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    folder = f"collections/{collection}/success"
    local = cdg / "outputs" / folder
    here = {p.name: p for p in local.iterdir()} if local.exists() else {}
    try:
        hub = [f.path.rsplit("/", 1)[1] for f in HfApi().list_repo_tree(HUB, path_in_repo=folder, repo_type="dataset")]
    except EntryNotFoundError:
        hub = []

    def files(episode):
        if episode in here:
            return lambda name: here[episode] / name
        return lambda name: Path(hf_hub_download(HUB, f"{folder}/{episode}/{name}", repo_type="dataset"))

    return {e: files(e) for e in sorted(set(here) | set(hub))}


def space(cdg):
    """space.npz, space.json, median_<source>.jpg."""
    import cv2
    from cdg.reference import fingerprint
    from cdg.reference.combined import Combined, prepared
    from cdg.reference.windows import ARMS_OF, grid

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
        found = episodes(cdg, collection)
        vs, cs = [], []
        for i, get in enumerate(found.values()):
            q = np.load(get("robot_state.npz"))["joint_position"]
            cam = json.loads(get("_meta.json").read_text())["camera_calibration"]["cameras"][CAMERA]
            out[f"{name}/{i}/tcp"] = tcp(q)
            out[f"{name}/K"], out[f"{name}/T"] = np.array(cam["K"]), np.array(cam["T_base_camera"])
            for w in grid(np.asarray(q, np.float32), ruler.arms, "episode", 0, 0):
                v = vector(w.joints)
                if v is not None:
                    vs.append(v); cs.append(ruler.cost_of(w.joints))
        out[f"{name}/v"], out[f"{name}/cost"] = np.array(vs), np.array(cs)
        lengths = [len(out[f"{name}/{i}/tcp"]) for i in range(len(found))]
        median = list(found)[int(np.argsort(lengths)[len(found) // 2])]
        _, frame = cv2.VideoCapture(str(found[median]("external_cam.mp4"))).read()
        cv2.imwrite(str(A / f"median_{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
        meta[name] = {"collection": collection, "episodes": len(found), "median_episode": median,
                      "in_distribution": float(np.mean(np.array(cs) <= ruler.threshold))}
        print(name, meta[name])
    np.savez_compressed(A / "space.npz", **out)
    (A / "space.json").write_text(json.dumps(meta, indent=1))


def simulator(cdg):
    """Versions 3 and 34 on seed 0 in the agent's simulator, the demonstration, and the real episode matched to
    version 34 (sim_paths.npz, sim_*_start.png, demo_start.jpg, real_start.jpg)."""
    import cv2

    dev = cdg / "outputs/synthesis" / SYNTHESIS / "sandbox/dev"
    paths = {}
    for name, run in RUNS.items():
        snapshot = pickle.load(open(sorted(glob.glob(str(dev / run / "*.pkl")))[0], "rb"))[0]
        calibration = snapshot["exterior"]["calibration"]
        paths[f"{name}/tcp"] = tcp(np.load(dev / run / "states.npy"))
        paths[f"{name}/K"], paths[f"{name}/T"] = np.array(calibration["K"]), np.array(calibration["T_base_camera"])
        frame = cv2.imread(str(dev / run / "0000_observe_s.png"))
        cv2.imwrite(str(A / f"sim_{name}_start.png"), principal_fixed(frame, paths[f"{name}/K"]))

    # a human demonstration of the task, as Fig. 2 shows it
    get = episodes(cdg, SOURCES["human"])[DEMO_SHOWN]
    cam = json.loads(get("_meta.json").read_text())["camera_calibration"]["cameras"][CAMERA]
    paths["demo/tcp"] = tcp(np.load(get("robot_state.npz"))["joint_position"])
    paths["demo/K"], paths["demo/T"] = np.array(cam["K"]), np.array(cam["T_base_camera"])
    _, frame = cv2.VideoCapture(str(get("external_cam.mp4"))).read()
    cv2.imwrite(str(A / "demo_start.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])

    # the aligned program's real episode closest to version 34's run: the same layout, nearly the same path
    paths.update(matched(paths["v34/tcp"]))
    np.savez(A / "sim_paths.npz", **paths)


def principal_fixed(frame, K):
    """A simulator frame as its camera's calibration K sees it. The simulator's renderer (R2S2R's
    CameraRenderer, mjrender.py) offsets the principal point vertically the wrong way, drawing everything
    (h - 1) - 2 cy pixels lower than K projects it (17 px in the 640x360 exterior camera); the same camera
    with another principal point is the image shifted, so shifting it back is exact."""
    import cv2
    h, w = frame.shape[:2]
    dy = (h - 1) - 2 * K[1, 2]
    return cv2.warpAffine(frame, np.float32([[1, 0, 0], [0, 1, -dy]]), (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def matched(sim_tcp):
    """Of the aligned program's real episodes (SOURCES["aligned"] on the Hub), the one whose gripper path is
    closest to sim_tcp (mean distance to the nearest point, both ways): real_start.jpg (its first exterior
    frame), its path ("real/..."), matched.json."""
    import tempfile

    import cv2
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.spatial import cKDTree

    def distance(a, b):
        return (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2

    folder = f"collections/{SOURCES['aligned']}/success"
    episodes = [f.path for f in HfApi().list_repo_tree(HUB, path_in_repo=folder, repo_type="dataset")]
    with tempfile.TemporaryDirectory() as tmp:
        def get(episode, name):
            return hf_hub_download(HUB, f"{episode}/{name}", repo_type="dataset", cache_dir=tmp)

        paths = {e: tcp(np.load(get(e, "robot_state.npz"))["joint_position"]) for e in episodes}
        best = min(episodes, key=lambda e: distance(sim_tcp, paths[e]))
        cam = json.loads(Path(get(best, "_meta.json")).read_text())["camera_calibration"]["cameras"][CAMERA]
        gripper = np.load(get(best, "robot_state.npz"))["gripper_position"].ravel()
        video = cv2.VideoCapture(get(best, "external_cam.mp4"))
        frames = []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
    cv2.imwrite(str(A / "real_start.jpg"), frames[0], [cv2.IMWRITE_JPEG_QUALITY, 93])
    closed = (gripper > 0.5).astype(int)
    grasp, release = (np.flatnonzero(np.diff(closed)) + 1)[[0, -1]]
    cv2.imwrite(str(A / "real_ghost.jpg"), ghosted(frames, [grasp, (grasp + release) // 2, release]),
                [cv2.IMWRITE_JPEG_QUALITY, 93])
    about = {"episode": best, "sim_run": RUNS["v34"], "distance_cm": round(100 * distance(sim_tcp, paths[best]), 2),
             "of": len(episodes)}
    (A / "matched.json").write_text(json.dumps(about, indent=1))
    print("matched", about)
    return {"real/tcp": paths[best], "real/K": np.array(cam["K"]), "real/T": np.array(cam["T_base_camera"])}


def ghosted(frames, moments):
    """The first frame with what moved by each of the moments (the robot, what it holds) blended in at GHOST."""
    import cv2
    base = frames[0].astype(np.float32)
    out = base.copy()
    for i in moments:
        frame = frames[int(i)].astype(np.float32)
        moved = cv2.GaussianBlur(np.abs(frame - base).max(2), (0, 0), 4) > 30
        alpha = cv2.GaussianBlur(moved.astype(np.float32), (0, 0), 5)[..., None] * GHOST
        out = out * (1 - alpha) + frame * alpha
    return out.clip(0, 255).astype(np.uint8)


def rollouts(cdg):  # pylint: disable=unused-argument
    """The fine-tuned models' real-robot trials (ROLLOUTS, on the Hub): rollout_<source>.jpg (the last exterior
    frame), rollouts.npz (gripper path), rollouts.json (which trial, how it was judged)."""
    import tempfile

    import cv2
    from huggingface_hub import hf_hub_download

    paths, about = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for source, (deployment, episode) in ROLLOUTS.items():
            def get(name):
                return hf_hub_download(HUB, f"deployments/{deployment}/episodes/{episode}/{name}",
                                       repo_type="dataset", cache_dir=tmp)
            meta = json.loads(Path(get("_meta.json")).read_text())
            cam = meta["camera_calibration"]["cameras"][CAMERA]
            q = np.load(get("robot_state.npz"))["joint_position"]
            video = cv2.VideoCapture(get("external_cam.mp4"))
            video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
            _, frame = video.read()
            cv2.imwrite(str(A / f"rollout_{source}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
            paths[f"{source}/tcp"] = tcp(q)
            paths[f"{source}/K"], paths[f"{source}/T"] = np.array(cam["K"]), np.array(cam["T_base_camera"])
            result = meta["result"]
            about[source] = {"deployment": deployment, "episode": episode, "official": result.get("official"),
                             "subgoals": result.get("subgoals"), "steps": len(q)}
            print(source, about[source])
    np.savez(A / "rollouts.npz", **paths)
    (A / "rollouts.json").write_text(json.dumps(about, indent=1))


if __name__ == "__main__":
    main()
