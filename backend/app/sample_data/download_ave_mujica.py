"""Download all 5 Ave Mujica Live2D Cubism 2.1 models from Bestdori and generate model.json."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import urllib.request

BASE_DIR = Path(__file__).resolve().parents[2]
STATIC_LIVE2D = BASE_DIR / "static" / "live2d"

CHARACTERS = [
    {
        "key": "oblivionis",
        "name": "Sakiko Togawa",
        "stage_name": "Oblivionis",
        "role": "Chủ tịch Hội đồng",
        "bundle": "341_event_297_story_01",
        "char_num": "341",
        "color": "#60a5fa",
    },
    {
        "key": "doloris",
        "name": "Uika Misumi",
        "stage_name": "Doloris",
        "role": "Phản biện Nội dung",
        "bundle": "337_event_297_story_01",
        "char_num": "337",
        "color": "#facc15",
    },
    {
        "key": "mortis",
        "name": "Mutsumi Wakaba",
        "stage_name": "Mortis",
        "role": "Phản biện Kỹ thuật",
        "bundle": "338_event_297_story_01",
        "char_num": "338",
        "color": "#4ade80",
    },
    {
        "key": "timoris",
        "name": "Umiri Yahata",
        "stage_name": "Timoris",
        "role": "Ủy viên Logic",
        "bundle": "339_event_297_story_01",
        "char_num": "339",
        "color": "#c084fc",
    },
    {
        "key": "amoris",
        "name": "Nyamu Yutenji",
        "stage_name": "Amoris",
        "role": "Giám khảo Doanh nghiệp",
        "bundle": "340_event_297_story_01",
        "char_num": "340",
        "color": "#f472b6",
    },
]

MOTION_GROUPS = {
    "idle": ["idle01.mtn"],
    "maskon_idle": ["maskon_idle01.mtn"],
    "smile": ["smile01.mtn", "smile02.mtn"],
    "maskon_smile": ["maskon_smile01.mtn"],
    "serious": ["serious01.mtn"],
    "maskon_serious": ["maskon_serious01.mtn"],
    "angry": ["angry01.mtn"],
    "maskon_angry": ["maskon_angry01.mtn"],
    "sad": ["sad01.mtn"],
    "surprised": ["surprised01.mtn"],
    "bow": ["bow.mtn"],
    "maskoff": ["maskoff.mtn"],
}

EXP_FILES = [
    "default.exp.json",
    "smile01.exp.json",
    "serious01.exp.json",
    "angry01.exp.json",
    "sad01.exp.json",
    "surprised01.exp.json",
    "thinking01.exp.json",
]


def _fetch_json(url: str) -> list[str]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            dest.write_bytes(resp.read())
        return True
    except Exception:
        return False


def download_character(cfg: dict) -> dict:
    key = cfg["key"]
    bundle = cfg["bundle"]
    char_num = cfg["char_num"]
    char_dir = STATIC_LIVE2D / key
    motions_dir = char_dir / "motions"
    exp_dir = char_dir / "expressions"
    char_dir.mkdir(parents=True, exist_ok=True)
    motions_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    bundle_files = _fetch_json(f"https://bestdori.com/api/explorer/jp/assets/live2d/chara/{bundle}.json")
    general_files = _fetch_json(f"https://bestdori.com/api/explorer/jp/assets/live2d/chara/{char_num}_general.json")

    bundle_set = set(bundle_files)
    general_set = set(general_files)

    moc_file = next((f for f in bundle_files if f.endswith(".moc")), None)
    physics_file = next((f for f in bundle_files if f.endswith(".physics.json")), None)
    textures = sorted(f for f in bundle_files if f.startswith("texture_") and f.endswith(".png"))

    tasks: list[tuple[str, Path]] = []
    if moc_file:
        tasks.append((f"https://bestdori.com/assets/jp/live2d/chara/{bundle}_rip/{moc_file}", char_dir / moc_file))
    if physics_file:
        tasks.append((f"https://bestdori.com/assets/jp/live2d/chara/{bundle}_rip/{physics_file}", char_dir / physics_file))
    for tex in textures:
        tasks.append((f"https://bestdori.com/assets/jp/live2d/chara/{bundle}_rip/{tex}", char_dir / tex))

    wanted_motions = {m for lst in MOTION_GROUPS.values() for m in lst}
    for m in wanted_motions:
        if m in bundle_set:
            tasks.append((f"https://bestdori.com/assets/jp/live2d/chara/{bundle}_rip/{m}", motions_dir / m))
        elif m in general_set:
            tasks.append((f"https://bestdori.com/assets/jp/live2d/chara/{char_num}_general_rip/{m}", motions_dir / m))

    for exp in EXP_FILES:
        if exp in general_set:
            tasks.append((f"https://bestdori.com/assets/jp/live2d/chara/{char_num}_general_rip/{exp}", exp_dir / exp))

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_download_file, url, dest) for url, dest in tasks]
        for f in as_completed(futs):
            f.result()

    # Build Cubism 2 model.json referencing only files that exist on disk
    motions_json = {}
    available_motions = []
    for group_name, files in MOTION_GROUPS.items():
        entries = [{"file": f"motions/{fn}"} for fn in files if (motions_dir / fn).exists()]
        if entries:
            motions_json[group_name] = entries
            available_motions.append(group_name)

    exp_json = [
        {"name": fn.replace(".exp.json", ""), "file": f"expressions/{fn}"}
        for fn in EXP_FILES
        if (exp_dir / fn).exists()
    ]

    model_json = {
        "version": "Sample 1.0.0",
        "model": moc_file,
        "textures": [t for t in textures if (char_dir / t).exists()],
        "motions": motions_json,
        "expressions": exp_json,
    }
    if physics_file and (char_dir / physics_file).exists():
        model_json["physics"] = physics_file

    (char_dir / "model.json").write_text(json.dumps(model_json, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "key": key,
        "name": cfg["name"],
        "stage_name": cfg["stage_name"],
        "role": cfg["role"],
        "color": cfg["color"],
        "model_url": f"/static/live2d/{key}/model.json",
        "available_motions": available_motions,
        "has_mask_motions": any(m.startswith("maskon_") for m in available_motions),
    }


def download_all() -> list[dict]:
    STATIC_LIVE2D.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cfg in CHARACTERS:
        print(f"Downloading {cfg['stage_name']} ({cfg['bundle']})...")
        info = download_character(cfg)
        manifest.append(info)
        print(f"  -> OK: {len(info['available_motions'])} motion groups")

    (STATIC_LIVE2D / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    download_all()
