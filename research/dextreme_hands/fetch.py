import os, json, urllib.request, urllib.parse, xml.etree.ElementTree as ET, concurrent.futures, pathlib


def fetch(pair):
    url, p = pair
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    assert p.stat().st_size > 256, (url, p.stat().st_size)


for hand in ["sharpa", "wuji"]:
    c = json.load(open(f"src/action_bench/assets/{hand}/retarget.json"))
    u = c["urdf"]
    url = (
        u["repository"].replace("github.com", "raw.githubusercontent.com")[:-4]
        + "/"
        + u["revision"]
        + "/"
        + u["path"]
    )
    root = pathlib.Path(os.environ["HAND_WORK"])
    p = root / (hand + ".urdf")
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    e = ET.parse(p)
    d = root / hand
    d.mkdir(exist_ok=True)
    files = {x.get("filename") for x in e.findall(".//mesh")}
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                fetch,
                [
                    (
                        urllib.parse.urljoin(
                            url, f.replace("package://right_sharpa_wave/", "")
                        ),
                        d / pathlib.Path(f).name,
                    )
                    for f in files
                ],
            )
        )
    print(hand, len(files))
